#include "ops/linear/q4/q4_shapes.h"
#include "ops/linear/q4/q4_ksplit_launch.cuh"
#include "ops/linear/q4/q4_mma_launch.cuh"

namespace ninfer::ops::detail {
namespace {

using MmaR16C32 = Q4RowSplitMmaGemmSchedule<16, 32, 64, 16, 8, 2, 2, Q4FragmentPipeline::Serial,
                                             Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR32C32 = Q4RowSplitMmaGemmSchedule<32, 32, 64, 16, 16, 3, 2, Q4FragmentPipeline::Serial,
                                            Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR32C32Wide = Q4RowSplitMmaGemmSchedule<32, 32, 64, 16, 8, 4, 2, Q4FragmentPipeline::Serial,
                                                Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR64C64 = Q4RowSplitMmaGemmSchedule<64, 64, 64, 32, 16, 2, 2, Q4FragmentPipeline::Serial,
                                            Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;

} // namespace

// Qwen3.5-9B GDN query/key parent [4096,4096]. The ladder follows n5120_k4096.cu; the narrower
// row count leaves the same column-tile edges in place.
Q4Launch select_q4_n4096_k4096(std::int32_t tokens) {
    if (tokens == 1) return launch_q4_gemv_r4_w1_direct;
    if (tokens <= 8) return launch_q4_ksplit<4096, 4096, 8>;
    if (tokens <= 24) return launch_q4_ksplit<4096, 4096, 24>;
    if (tokens <= 32) return launch_q4_mma<MmaR32C32Wide>;
    if (tokens <= 64) return launch_q4_mma<MmaR32C32>;
    if (tokens <= 80) return launch_q4_mma_r64_c80;
    if (tokens <= 96) return launch_q4_mma_r64_c96;
    if (tokens <= 128) return launch_q4_mma<MmaR64C64>;
    if (tokens <= 160) return launch_q4_mma_r64_c80;
    if (tokens <= 192) return launch_q4_mma_r64_c96;
    if (tokens <= 224) return launch_q4_mma_r64_c112;
    if (tokens <= 256) return launch_q4_mma_r64_c128;
    if (tokens <= 320) return launch_q4_mma_r64_c80;
    return launch_q4_mma_r64_c128;
}

// Qwen3.5-9B MLP gate/up [24576,4096]. The ladder follows n34816_k5120.cu: at this row count the
// four-row GEMV fills the device at T=1 and the K-split rungs cover the verify widths.
Q4Launch select_q4_n24576_k4096(std::int32_t tokens) {
    if (tokens == 1) return launch_q4_gemv_r4_w1_direct;
    if (tokens <= 4) return launch_q4_ksplit<24576, 4096, 4>;
    if (tokens <= 8) return launch_q4_ksplit<24576, 4096, 8>;
    if (tokens <= 24) return launch_q4_ksplit<24576, 4096, 24>;
    if (tokens <= 32) return launch_q4_mma<MmaR32C32>;
    if (tokens <= 48) return launch_q4_mma_r64_c48;
    if (tokens <= 64) return launch_q4_mma<MmaR64C64>;
    if (tokens <= 80) return launch_q4_mma_r64_c80;
    if (tokens <= 96) return launch_q4_mma_r64_c96;
    if (tokens <= 112) return launch_q4_mma_r64_c112;
    if (tokens <= 128) return launch_q4_mma_r64_c128;
    if (tokens <= 160) return launch_q4_mma_r64_c80;
    if (tokens <= 192) return launch_q4_mma_r64_c96;
    if (tokens <= 224) return launch_q4_mma_r64_c112;
    if (tokens <= 240) return launch_q4_mma_r64_c120;
    if (tokens <= 256) return launch_q4_mma_r64_c128;
    if (tokens <= 288) return launch_q4_mma_r64_c96;
    return launch_q4_mma_r64_c128;
}

// Qwen3.5-9B attention key row view [1024,4096]. The row count is too small for the four-row
// GEMV's one-warp-per-row grid at T=1 (four times fewer warps than the 4096-row parent), so the
// eight-warp-per-row runtime-K GEMV fills the device.
Q4Launch select_q4_n1024_k4096(std::int32_t tokens) {
    if (tokens <= 1) return launch_q4_a16_gemv_r1_w8_runtime;
    if (tokens <= 8) return launch_q4_ksplit<1024, 4096, 8>;
    if (tokens <= 24) return launch_q4_ksplit<1024, 4096, 24>;
    if (tokens <= 32) return launch_q4_ksplit<1024, 4096, 32>;
    if (tokens <= 192) return launch_q4_mma<MmaR16C32>;
    if (tokens <= 320) return launch_q4_mma<MmaR32C32>;
    if (tokens <= 448) return launch_q4_mma_r64_c80;
    if (tokens <= 768) return launch_q4_mma<MmaR64C64>;
    return launch_q4_mma_r64_c128;
}

} // namespace ninfer::ops::detail
