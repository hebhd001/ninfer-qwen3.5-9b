#include "ops/linear/q6/q6_shapes.h"

namespace ninfer::ops::detail {

// Qwen3.5-9B vocabulary head [248320,4096], a ~790 MB Q6 matrix that every decode round reads
// once for the MTP draft and once for the verify pass. The rowsplit GEMV (t1/t2) and the small-T
// MMA (c8/c16/c32) carry the widths a speculative round reaches; the older simt_r8 tiles it
// replaces ran at about a fifth of their bandwidth. The r64 MMA ladder takes the wider prompt
// views past 32 columns.
Q6Launch select_q6_n248320_k4096(std::int32_t tokens) {
    if (tokens <= 1) return launch_q6_a16_rowsplit_gemv_t1;
    if (tokens <= 2) return launch_q6_a16_rowsplit_gemv_t2;
    if (tokens <= 8) return launch_q6_a16_small_t_c8;
    if (tokens <= 16) return launch_q6_a16_small_t_c16;
    if (tokens <= 32) return launch_q6_a16_small_t_c32;
    if (tokens <= 40) return launch_q6_a16_mma_r64_t40_k128;
    if (tokens <= 48) return launch_q6_a16_mma_r64_t48_k128;
    if (tokens <= 56) return launch_q6_a16_mma_r64_t56_k128;
    if (tokens <= 64) return launch_q6_a16_mma_r64_t64_k128;
    if (tokens <= 72) return launch_q6_a16_mma_r64_t72_k128;
    if (tokens <= 80) return launch_q6_a16_mma_r64_t80;
    if (tokens <= 96) return launch_q6_a16_mma_r64_t96;
    if (tokens <= 112) return launch_q6_a16_mma_r64_t112;
    return launch_q6_a16_mma_r64_t128;
}

} // namespace ninfer::ops::detail
