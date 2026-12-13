#pragma once
#include "LAstep.h"

namespace FractalShark::LAv3 {
inline constexpr unsigned ReentryDepth = 3;

// Fresh descent begins after AT. Reentry starts with an already rebased
// live displacement. The separate scalar components must survive rejection
// unchanged, even if packing them into a shared HDR exponent loses bits.
template <bool Reentry, class TableType, class I, class Complex, class Scalar>
CUDA_CRAP bool
Traverse(const TableType &table,
         I limit,
         const Complex &dc,
         const Scalar &resetSquared,
         I &count,
         I &cursor,
         Complex &delta)
{
    const auto &ref = table.source;
    if (!ref.IsValid() || count >= limit)
        return false;
    const I top = ref.GetLAStageCount();
    bool searching = Reentry;
    I slot = 0;
    for (I level = top; level > 0; --level) {
        if (searching && top - level >= ReentryDepth)
            return false;
        const I stage = level - 1;
        const I size = ref.getMacroItCount(stage);
        if (!size || ref.IsLAStageInvalid(stage, dc))
            continue;
        while (count < limit && slot < size) {
            const auto &row = table.Row(stage, slot);
            const auto &info = row.GetLAi();
            const I length = info.StepLength;
            const bool fits = length != 0 && length <= limit - count;
            const bool usable = fits && !FractalShark::LA::IsThresholdExceeded(dc, row.LAThresholdC);
            if (searching) {
                // At reference zero the prepared input is delta squared.
                // The loose squared-norm screen never authorizes a jump.
                if (!usable)
                    break;
                auto bound = row.LAThreshold * Scalar{2};
                HdrReduce(bound);
                if (!HdrCompareToBothPositiveReducedLT(resetSquared, bound))
                    break;
            }
            if (usable) {
                const auto step = row.Prepare(delta);
                if (!step.unusable) {
                    searching = false;
                    count += length;
                    delta = row.Evaluate(step.newDzDeep, dc);
                    ++slot;
                    const auto value = table.Row(stage, slot).getRef() + delta;
                    auto norm = value.chebychevNorm();
                    auto deltaNorm = delta.chebychevNorm();
                    HdrReduce(norm);
                    HdrReduce(deltaNorm);
                    if (slot == size || HdrCompareToBothPositiveReducedLT(norm, deltaNorm)) {
                        delta = value;
                        slot = 0;
                    }
                    if (count == limit)
                        return true;
                    continue;
                }
            }
            // A failed speculative preparation returns to scalar work.
            // Once committed, fallback indices address the next finer
            // stage, or the uncompressed orbit at the bottom level.
            if (searching)
                return false;
            slot = info.NextStageLAIndex;
            break;
        }
    }
    if (searching)
        return false;
    cursor = slot;
    return true;
}
} // namespace FractalShark::LAv3
