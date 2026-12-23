#pragma once

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

// The head dimension of every causal attention geometry.
inline constexpr int kCausalHeadDim = 256;

// A causal attention geometry fixes the query heads per KV head (GroupSize) and the small-T split
// scale at compile time. How many KV heads a call attends with is a run-time count: the model's,
// or a tensor-parallel rank's run of them, at most ModelKVHeads. Every kernel takes it from its
// launch grid, which spans the call's KV heads (small-T partials, packed-GQA prompts) or query
// heads (reductions, prompts, merges). ModelQHeads names the model geometry whose device-profile
// routes a call takes.
template <int GroupSizeValue, int ModelKVHeadsValue, int SmallTSplitScaleValue>
struct CausalAttentionGeometry {
    static_assert(GroupSizeValue > 0 && ModelKVHeadsValue > 0 && SmallTSplitScaleValue > 0);

    static constexpr int GroupSize           = GroupSizeValue;
    static constexpr int ModelKVHeads        = ModelKVHeadsValue;
    static constexpr int ModelQHeads         = GroupSize * ModelKVHeads;
    static constexpr int SmallTSplitScale    = SmallTSplitScaleValue;
    static constexpr int SmallTMaximumSplits = 85 * SmallTSplitScale;
};

using CausalD256H24Kv4 = CausalAttentionGeometry<6, 4, 1>;
using CausalD256H16Kv2 = CausalAttentionGeometry<8, 2, 2>;
// The Qwen3.5-9B dense geometry: 16 query heads over 4 KV heads (GQA group of four). Its small-T
// split scale matches the other 16-head geometry so the q_heads-keyed split capacity bounds stay
// valid; only the GQA group and the KV-head count differ.
using CausalD256H16Kv4 = CausalAttentionGeometry<4, 4, 2>;

// Whether `query_heads` over `kv_heads` is one of those geometries or a run of its KV heads.
[[nodiscard]] constexpr bool causal_attention_geometry_supported(std::int32_t query_heads,
                                                                 std::int32_t kv_heads) {
    if (kv_heads <= 0 || query_heads % kv_heads != 0) { return false; }
    const std::int32_t group = query_heads / kv_heads;
    return (group == CausalD256H24Kv4::GroupSize && kv_heads <= CausalD256H24Kv4::ModelKVHeads) ||
           (group == CausalD256H16Kv2::GroupSize && kv_heads <= CausalD256H16Kv2::ModelKVHeads) ||
           (group == CausalD256H16Kv4::GroupSize && kv_heads <= CausalD256H16Kv4::ModelKVHeads);
}

// Calls `f.template operator()<Geometry>()` with the geometry of `query_heads` over `kv_heads`.
// Throws for any other pair.
template <typename F>
decltype(auto) with_causal_geometry(std::int32_t query_heads, std::int32_t kv_heads, F&& f) {
    if (!causal_attention_geometry_supported(query_heads, kv_heads)) {
        throw std::invalid_argument("causal attention: unsupported head geometry");
    }
    const std::int32_t group = query_heads / kv_heads;
    if (group == CausalD256H24Kv4::GroupSize) {
        return f.template operator()<CausalD256H24Kv4>();
    }
    if (group == CausalD256H16Kv2::GroupSize) {
        return f.template operator()<CausalD256H16Kv2>();
    }
    return f.template operator()<CausalD256H16Kv4>();
}

// The same for a call named by its query and KV heads. `query_heads` alone does not identify the
// geometry: 8 or 16 query heads can be a run of the 16-head/2-KV-head model or of the 9B's
// 16-head/4-KV-head one, so the KV-head count is required.
template <typename F>
decltype(auto) with_causal_query_geometry(std::int32_t query_heads, std::int32_t kv_heads, F&& f) {
    return with_causal_geometry(query_heads, kv_heads, static_cast<F&&>(f));
}

// The query heads of the model whose geometry a call with `query_heads` takes: a tensor-parallel
// share takes its model's measured routes, chunks and tiles. Only the group-of-six geometry has 24
// query heads; every other supported count belongs to a 16-head model.
[[nodiscard]] inline std::int32_t causal_attention_model_query_heads(std::int32_t query_heads) {
    return query_heads % CausalD256H24Kv4::GroupSize == 0 ? 24 : 16;
}

} // namespace ninfer::ops
