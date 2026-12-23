// Integer-activation route for the Qwen3.5 GDN input projection, on sm_86.
//
// The groupwise-int artifact binds this projection as two parents over one input:
//
//   27B: query_key Q4_G64_FP16 [4096, 5120]  -> qkv rows [0, 4096)
//        value_z   Q5_G64_FP16 [12288, 5120] -> rows [0, 6144)     -> qkv rows [4096, 10240)
//                                              rows [6144, 12288) -> z rows [0, 6144)
//   9B:  query_key Q4_G64_FP16 [4096, 4096]  -> qkv rows [0, 4096)
//        value_z   Q5_G64_FP16 [8192, 4096]  -> rows [0, 4096)     -> qkv rows [4096, 8192)
//                                              rows [4096, 8192)  -> z rows [0, 4096)
//
// Both read the same x, so the activation quantisation happens once and all three launches share
// it. The three launches differ only in which weight they read and where their rows land, which is
// what rowsplit_a8::StoreEpilogue carries.

#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"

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

// One m-tile per warp over a 4x4 warp grid stages 64 rows, which every row count here divides, and
// leaves the register budget for the widest token tile.
using Rows = a8::ContiguousRows<1>;

template <class Codec, std::int32_t Hidden, int NT>
void launch_range(const Weight& weight, const std::int8_t* codes, const __half* scales,
                  std::int32_t tokens, std::int32_t row_begin, std::int32_t row_count,
                  a8::StoreEpilogue epilogue, cudaStream_t stream) {
    constexpr int BN       = a8::kWarpsN * NT * 8;
    const dim3 grid(row_count / Rows::kRowsPerBlock, a8::padded_tokens(tokens) / BN);
    a8::launch_a8_mma<Codec, Hidden, 1, NT, Rows, a8::StoreEpilogue>(
        grid, stream, static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.qhigh), static_cast<const __half*>(weight.scales),
        codes, scales, tokens, Rows{row_begin}, epilogue, row_split_panel_shift(weight.layout));
    CUDA_CHECK(cudaGetLastError());
}

// The quantiser writes its activations in the tile's fragment order, so the tile width is chosen
// once and every launch of this call uses it.
template <std::int32_t Hidden, std::int32_t QkRows, std::int32_t ValueRows, std::int32_t ZRows,
          int NT>
void launch_all(const Tensor& x, const Weight& qk, const Weight& value_z, std::int32_t tokens,
                std::int8_t* codes, __half* scales, __nv_bfloat16* qkv, __nv_bfloat16* z,
                cudaStream_t stream) {
    constexpr int BN               = a8::kWarpsN * NT * 8;
    constexpr std::int32_t QkvRows = QkRows + ValueRows;
    a8::quantize_activations<Hidden, BN><<<a8::padded_tokens(tokens), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data), tokens, codes, scales);
    CUDA_CHECK(cudaGetLastError());

    launch_range<a8::Q4Codec, Hidden, NT>(qk, codes, scales, tokens, 0, QkRows,
                                          a8::StoreEpilogue{qkv, QkvRows, 0}, stream);
    launch_range<a8::Q5Codec, Hidden, NT>(value_z, codes, scales, tokens, 0, ValueRows,
                                          a8::StoreEpilogue{qkv, QkvRows, QkRows}, stream);
    launch_range<a8::Q5Codec, Hidden, NT>(value_z, codes, scales, tokens, ValueRows, ZRows,
                                          a8::StoreEpilogue{z, ZRows, 0}, stream);
}

template <std::int32_t Hidden, std::int32_t QkRows, std::int32_t ValueRows, std::int32_t ZRows>
void launch_profile(const Tensor& x, const Weight& qk, const Weight& value_z, std::int8_t* codes,
                    __half* scales, __nv_bfloat16* qkv, __nv_bfloat16* z, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    switch (a8::token_tile(a8::padded_tokens(tokens), 512)) {
    case 512:
        launch_all<Hidden, QkRows, ValueRows, ZRows, 16>(x, qk, value_z, tokens, codes, scales, qkv,
                                                         z, stream);
        return;
    case 256:
        launch_all<Hidden, QkRows, ValueRows, ZRows, 8>(x, qk, value_z, tokens, codes, scales, qkv,
                                                        z, stream);
        return;
    default:
        launch_all<Hidden, QkRows, ValueRows, ZRows, 4>(x, qk, value_z, tokens, codes, scales, qkv,
                                                        z, stream);
        return;
    }
}

bool gdn_profiles(const Weight& qk, const Weight& value_z) {
    if (qk.qtype != QType::Q4_G64_FP16 || !is_row_split(qk.layout) || qk.qdata == nullptr ||
        qk.scales == nullptr || qk.group != a8::kGroup) {
        return false;
    }
    if (value_z.qtype != QType::Q5_G64_FP16 || !is_row_split(value_z.layout) ||
        value_z.qdata == nullptr || value_z.qhigh == nullptr || value_z.scales == nullptr ||
        value_z.group != a8::kGroup) {
        return false;
    }
    const bool profile27 = qk.k == 5120 && qk.n == 4096 && value_z.n == 12288;
    const bool profile9  = qk.k == 4096 && qk.n == 4096 && value_z.n == 8192;
    return profile27 || profile9;
}

} // namespace

bool q4_q5_gdn_input_a8_supported(const Weight& qk, const Weight& value_z, std::int32_t tokens) {
    return a8::tokens_supported(tokens) && gdn_profiles(qk, value_z);
}

std::size_t q4_q5_gdn_input_a8_workspace_capacity_bytes_for(std::int32_t input_rows,
                                                             std::int32_t min_tokens,
                                                             std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("q4_q5 gdn_input a8 workspace: invalid token interval");
    }
    if (input_rows != 5120 && input_rows != 4096) {
        throw std::invalid_argument("q4_q5 gdn_input a8 workspace: unregistered hidden size");
    }
    return a8::padded_activation_workspace_bytes(input_rows, max_tokens);
}

std::size_t q4_q5_gdn_input_a8_workspace_capacity_bytes(std::int32_t min_tokens,
                                                        std::int32_t max_tokens) {
    return q4_q5_gdn_input_a8_workspace_capacity_bytes_for(5120, min_tokens, max_tokens);
}

void q4_q5_gdn_input_a8_launch(const Tensor& x, const Weight& qk, const Weight& value_z, Tensor& qkv,
                               Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (!q4_q5_gdn_input_a8_supported(qk, value_z, tokens)) {
        throw std::invalid_argument("q4_q5 gdn_input a8: unsupported profile");
    }

    const std::int32_t hidden  = qk.k;
    const std::int32_t columns = a8::padded_tokens(tokens);
    auto scope                 = workspace.scope();
    const DeviceSpan codes     = workspace.alloc_bytes(static_cast<std::size_t>(columns) * hidden);
    const DeviceSpan scales    = workspace.alloc_bytes(static_cast<std::size_t>(columns) *
                                                       (hidden / a8::kGroup) * sizeof(__half));

    auto* code_data  = reinterpret_cast<std::int8_t*>(codes.data);
    auto* scale_data = reinterpret_cast<__half*>(scales.data);
    auto* qkv_data   = static_cast<__nv_bfloat16*>(qkv.data);
    auto* z_data     = static_cast<__nv_bfloat16*>(z.data);

    if (hidden == 4096) {
        launch_profile<4096, 4096, 4096, 4096>(x, qk, value_z, code_data, scale_data, qkv_data,
                                               z_data, stream);
    } else {
        launch_profile<5120, 4096, 6144, 6144>(x, qk, value_z, code_data, scale_data, qkv_data,
                                               z_data, stream);
    }
}

} // namespace ninfer::ops::detail
