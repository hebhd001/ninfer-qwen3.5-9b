// Integer-activation route for the Qwen3.5 attention input projection, on sm_86.
//
// The groupwise-int artifact binds this projection as two parents over one input:
//
//   27B: query_key  Q4_G64_FP16 [7168, 5120] -> rows [0, 6144) -> q, rows [6144, 7168) -> k
//        gate_value Q5_G64_FP16 [7168, 5120] -> rows [0, 6144) -> gate, rows [6144, 7168) -> v
//   9B:  query_key  Q4_G64_FP16 [5120, 4096] -> rows [0, 4096) -> q, rows [4096, 5120) -> k
//        gate_value Q5_G64_FP16 [5120, 4096] -> rows [0, 4096) -> gate, rows [4096, 5120) -> v
//
// Four destinations, one activation: the quantiser runs once and all four launches read it.

#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"

#include "core/device_launch.h"
#include "core/qtype.h"
#include "core/weight_view.h"
#include "ops/common/rowsplit_a8_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

namespace a8 = rowsplit_a8;

// One m-tile per warp stages 64 rows, which all query/KV row counts divide, and leaves the
// register budget for the widest token tile.
using Rows = a8::ContiguousRows<1>;

template <class Codec, std::int32_t Hidden, int NT>
void launch_range(const Weight& weight, const std::int8_t* codes, const __half* scales,
                  std::int32_t tokens, std::int32_t row_begin, std::int32_t row_count,
                  __nv_bfloat16* dst, std::int32_t dst_rows, cudaStream_t stream) {
    constexpr int BN       = a8::kWarpsN * NT * 8;
    const dim3 grid(row_count / Rows::kRowsPerBlock, a8::padded_tokens(tokens) / BN);
    a8::launch_a8_mma<Codec, Hidden, 1, NT, Rows, a8::StoreEpilogue>(
        grid, stream, static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.qhigh), static_cast<const __half*>(weight.scales),
        codes, scales, tokens, Rows{row_begin}, a8::StoreEpilogue{dst, dst_rows, 0},
        row_split_panel_shift(weight.layout));
    CUDA_CHECK(cudaGetLastError());
}

template <std::int32_t Hidden, std::int32_t QRows, std::int32_t KvRows, int NT>
void launch_all(const Tensor& x, const Weight& query_key, const Weight& gate_value,
                std::int32_t tokens, std::int8_t* codes, __half* scales, Tensor& q, Tensor& gate,
                Tensor& k, Tensor& v, cudaStream_t stream) {
    constexpr int BN = a8::kWarpsN * NT * 8;
    a8::quantize_activations<Hidden, BN><<<a8::padded_tokens(tokens), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data), tokens, codes, scales);
    CUDA_CHECK(cudaGetLastError());

    launch_range<a8::Q4Codec, Hidden, NT>(query_key, codes, scales, tokens, 0, QRows,
                                          static_cast<__nv_bfloat16*>(q.data), QRows, stream);
    launch_range<a8::Q4Codec, Hidden, NT>(query_key, codes, scales, tokens, QRows, KvRows,
                                          static_cast<__nv_bfloat16*>(k.data), KvRows, stream);
    launch_range<a8::Q5Codec, Hidden, NT>(gate_value, codes, scales, tokens, 0, QRows,
                                          static_cast<__nv_bfloat16*>(gate.data), QRows, stream);
    launch_range<a8::Q5Codec, Hidden, NT>(gate_value, codes, scales, tokens, QRows, KvRows,
                                          static_cast<__nv_bfloat16*>(v.data), KvRows, stream);
}

template <std::int32_t Hidden, std::int32_t QRows, std::int32_t KvRows>
void launch_profile(const Tensor& x, const Weight& query_key, const Weight& gate_value, Tensor& q,
                    Tensor& gate, Tensor& k, Tensor& v, std::int8_t* codes, __half* scales,
                    cudaStream_t stream) {
    switch (a8::token_tile(a8::padded_tokens(x.ne[1]), 512)) {
    case 512:
        launch_all<Hidden, QRows, KvRows, 16>(x, query_key, gate_value, x.ne[1], codes, scales, q,
                                               gate, k, v, stream);
        return;
    case 256:
        launch_all<Hidden, QRows, KvRows, 8>(x, query_key, gate_value, x.ne[1], codes, scales, q,
                                             gate, k, v, stream);
        return;
    default:
        launch_all<Hidden, QRows, KvRows, 4>(x, query_key, gate_value, x.ne[1], codes, scales, q,
                                             gate, k, v, stream);
        return;
    }
}

bool parent_profile(const Weight& w, QType qtype) {
    if (w.qtype != qtype || !is_row_split(w.layout) || w.group != a8::kGroup ||
        w.qdata == nullptr || w.scales == nullptr) {
        return false;
    }
    if (qtype == QType::Q5_G64_FP16 && w.qhigh == nullptr) { return false; }
    const bool profile27 = w.n == 7168 && w.k == 5120;
    const bool profile9  = w.n == 5120 && w.k == 4096;
    return profile27 || profile9;
}

} // namespace

bool q4_q5_attn_input_a8_supported(const Weight& query_key, const Weight& gate_value,
                                   std::int32_t tokens) {
    return a8::tokens_supported(tokens) && parent_profile(query_key, QType::Q4_G64_FP16) &&
           parent_profile(gate_value, QType::Q5_G64_FP16) && query_key.n == gate_value.n &&
           query_key.k == gate_value.k;
}

std::size_t q4_q5_attn_input_a8_workspace_capacity_bytes_for(std::int32_t input_rows,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("q4_q5 attn_input a8 workspace: invalid token interval");
    }
    if (input_rows != 5120 && input_rows != 4096) {
        throw std::invalid_argument("q4_q5 attn_input a8 workspace: unregistered hidden size");
    }
    return a8::padded_activation_workspace_bytes(input_rows, max_tokens);
}

std::size_t q4_q5_attn_input_a8_workspace_capacity_bytes(std::int32_t min_tokens,
                                                         std::int32_t max_tokens) {
    return q4_q5_attn_input_a8_workspace_capacity_bytes_for(5120, min_tokens, max_tokens);
}

void q4_q5_attn_input_a8_launch(const Tensor& x, const Weight& query_key, const Weight& gate_value,
                                Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                                WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (!q4_q5_attn_input_a8_supported(query_key, gate_value, tokens)) {
        throw std::invalid_argument("q4_q5 attn_input a8: unsupported profile");
    }

    const std::int32_t hidden  = query_key.k;
    const std::int32_t columns = a8::padded_tokens(tokens);
    auto scope                 = workspace.scope();
    const DeviceSpan codes     = workspace.alloc_bytes(static_cast<std::size_t>(columns) * hidden);
    const DeviceSpan scales    = workspace.alloc_bytes(
        static_cast<std::size_t>(columns) * (hidden / a8::kGroup) * sizeof(__half));

    auto* code_data  = reinterpret_cast<std::int8_t*>(codes.data);
    auto* scale_data = reinterpret_cast<__half*>(scales.data);

    if (hidden == 4096) {
        launch_profile<4096, 4096, 1024>(x, query_key, gate_value, q, gate, k, v, code_data,
                                         scale_data, stream);
    } else {
        launch_profile<5120, 6144, 1024>(x, query_key, gate_value, q, gate, k, v, code_data,
                                         scale_data, stream);
    }
}

} // namespace ninfer::ops::detail
