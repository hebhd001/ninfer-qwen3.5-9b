#include "ops/linear/q5/q5_shapes.h"
#include "ops/linear/q5/q5_ksplit_launch.cuh"

namespace ninfer::ops::detail {
namespace {

void general_bf16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    select_q5_general_launch(w.n, w.k, x.ne[1], DType::BF16)(x, w, out, stream);
}

// Qwen3.5-9B Q5 weights at K=4096: gdn/value,z [8192,4096], attention gate,value [5120,4096]
// and the attention/GDN output projections [4096,4096]. The K-split ladder of
// n5120_k17408.cu covers the verify widths; the runtime-shape MMA tiles carry the rest.
template <int InputRows>
Q5Launch select_q5_k_paced(std::int32_t tokens) {
    if (tokens <= 1) return general_bf16;
    switch (tokens) {
    case 2: return launch_q5_ksplit<InputRows, 2, 2>;
    case 3: return launch_q5_ksplit<InputRows, 3, 2>;
    case 4: return launch_q5_ksplit<InputRows, 4, 2>;
    case 5: return launch_q5_ksplit<InputRows, 5, 2>;
    case 6: return launch_q5_ksplit<InputRows, 6, 2>;
    case 7: return launch_q5_ksplit<InputRows, 7, 2>;
    case 8: return launch_q5_ksplit<InputRows, 8, 2>;
    default: break;
    }
    if (tokens <= 16) return launch_q5_mma_r64_c16;
    if (tokens <= 96) return launch_q5_mma_r64_c32_s3;
    if (tokens <= 128) return launch_q5_mma_r32_c128;
    return launch_q5_mma_r64_c128;
}

} // namespace

Q5Launch select_q5_k4096(std::int32_t tokens) { return select_q5_k_paced<4096>(tokens); }

// Qwen3.5-9B MLP down [4096,12288].
Q5Launch select_q5_n4096_k12288(std::int32_t tokens) {
    return select_q5_k_paced<12288>(tokens);
}

} // namespace ninfer::ops::detail
