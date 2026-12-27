#pragma once

#include "LAInfoI.h"

#include <cstdint>

namespace FractalShark::LA {

// One directory entry covers 4096 consecutive logical rows. An indexed page
// addresses a partition-local dictionary, never another logical occurrence.
// A dense page directly names its first physical row instead. For a completely
// dense table both pointers are null and the old identity map is used.
template <class I> struct RowDirectory {
    static constexpr uint64_t PageSize = 4096;
    static constexpr uint64_t PartitionSize = uint64_t{1} << 32;
    static constexpr uint32_t PageWords = 4;
    static constexpr uint32_t RecordWords = 1 + sizeof(I) / sizeof(uint32_t);
    static constexpr uint64_t Dense = UINT64_MAX;

    const uint32_t *Records{};
    const uint32_t *Pages{};

    struct Location {
        uint64_t Physical;
        const uint32_t *Link;

        CUDA_CRAP I
        Next(I denseNext) const
        {
            if (!Link)
                return denseNext;
            if constexpr (sizeof(I) == 8)
                return Link[0] | (uint64_t{Link[1]} << 32);
            else
                return Link[0];
        }
    };

    CUDA_CRAP static uint64_t
    Load(const uint32_t *words)
    {
        return words[0] | (uint64_t{words[1]} << 32);
    }

    CUDA_CRAP Location
    Locate(uint64_t logical) const
    {
        if (!Pages)
            return {logical, nullptr};
        const auto *page = Pages + logical / PageSize * PageWords;
        const auto slot = logical % PageSize;
        const auto base = Load(page);
        const auto offset = Load(page + 2);
        if (offset == Dense)
            return {base + slot, nullptr};
        const auto *record = Records + offset + slot * RecordWords;
        return {base + record[0], record + 1};
    }
};

} // namespace FractalShark::LA
