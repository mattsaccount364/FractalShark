#pragma once
#include "LAstep.h"

namespace FractalShark::LAv3 {

// AT has already initialized the pixel. A rejection descends to the
// corresponding child. At Stage 0 that child is the scalar orbit cursor.
// Only resets within LA may restart the current stage at its origin.
template <class TableType, class I, class Complex>
CUDA_CRAP void
Traverse(const TableType &table, I limit, const Complex &dc, I &count, I &cursor, Complex &delta)
{
    cursor = 0;
    auto &ref = table.source;
    if (!ref.IsValid() || count >= limit)
        return;

    I slot = 0;
    for (I level = ref.GetLAStageCount(); level > 0; --level) {
        const I stage = level - 1;
        const I size = ref.getMacroItCount(stage);
        if (!size || ref.IsLAStageInvalid(stage, dc))
            continue;
        while (count < limit && slot < size) {
            const auto &row = table.Row(stage, slot);
            const auto &info = row.GetLAi();
            const I length = info.StepLength;
            // Subtraction keeps the fuel check valid near the counter maximum.
            if (!length || length > limit - count ||
                FractalShark::LA::IsThresholdExceeded(dc, row.LAThresholdC)) {
                slot = info.NextStageLAIndex;
                break;
            }
            const auto step = row.Prepare(delta);
            if (step.unusable) {
                slot = info.NextStageLAIndex;
                break;
            }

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
                return;
        }
    }
    cursor = slot;
}

} // namespace FractalShark::LAv3
