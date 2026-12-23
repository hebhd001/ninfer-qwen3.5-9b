#pragma once

// ninfer::ops::detail - contiguous row-range views over a RowSplit Q4/Q5/Q6/Q8 parent. The code,
// high-bit and scale planes of a RowSplit parent are row-major per plane, so a contiguous row
// range is itself a valid RowSplit weight: its plane pointers advance by the range's first row and
// its leading row extent shrinks to the range. The fused wrappers project the parent's parts
// through ops::linear with these views.

#include "core/qtype.h"
#include "core/weight.h"
#include "core/weight_view.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

inline Weight row_split_row_view(const Weight& parent, std::int32_t row_begin, std::int32_t rows) {
    if (!is_row_split(parent.layout) || parent.ndim != 2 || parent.qdata == nullptr ||
        parent.scales == nullptr || row_begin < 0 || rows <= 0 || row_begin + rows > parent.n) {
        throw std::invalid_argument("row_split_row_view: invalid parent or row range");
    }
    if (parent.layout != QuantLayout::RowSplit) {
        // The panel layout permutes a parent's rows; only the complete parent addresses it.
        throw std::invalid_argument("row_split_row_view: panel layout is not sliceable");
    }
    const std::int64_t padded_k = parent.padded_shape[1];
    std::int64_t group          = 0;
    std::int64_t code_bytes     = 0;
    std::int64_t high_bytes     = 0;
    switch (parent.qtype) {
    case QType::Q4_G64_FP16:
        group      = 64;
        code_bytes = 32;
        break;
    case QType::Q5_G64_FP16:
        group      = 64;
        code_bytes = 32;
        high_bytes = 8;
        break;
    case QType::Q6_G64_FP16:
        group      = 64;
        code_bytes = 32;
        high_bytes = 16;
        break;
    case QType::Q8_G32_FP16:
        group      = 32;
        code_bytes = 32;
        break;
    default:
        throw std::invalid_argument("row_split_row_view: unsupported qtype");
    }
    if (padded_k <= 0 || padded_k % group != 0) {
        throw std::invalid_argument("row_split_row_view: padded K is not a multiple of the group");
    }
    const std::int64_t groups           = padded_k / group;
    const std::int64_t code_row_bytes   = groups * code_bytes;
    const std::int64_t high_row_bytes   = groups * high_bytes;
    const std::int64_t scale_row_bytes  = groups * 2;
    if (high_bytes != 0 && (parent.qhigh == nullptr || parent.high_plane_bytes == 0)) {
        throw std::invalid_argument("row_split_row_view: missing high plane");
    }
    Weight view                = parent;
    view.n                     = rows;
    view.shape[0]              = rows;
    view.padded_shape[0]       = rows;
    view.qdata                 = static_cast<const std::uint8_t*>(parent.qdata) +
                                 static_cast<std::int64_t>(row_begin) * code_row_bytes;
    if (high_row_bytes != 0) {
        view.qhigh = static_cast<const std::uint8_t*>(parent.qhigh) +
                     static_cast<std::int64_t>(row_begin) * high_row_bytes;
    }
    view.scales = static_cast<const std::uint8_t*>(parent.scales) +
                  static_cast<std::int64_t>(row_begin) * scale_row_bytes;
    view.scale_ne[1] = rows;
    view.scale_nb[2] = view.scale_nb[3] = view.scale_nb[1] * rows;
    return view;
}

} // namespace ninfer::ops::detail
