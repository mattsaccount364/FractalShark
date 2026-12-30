#pragma once

#include "RefOrbit/RefOrbitBlockPredictor.h"

namespace FractalShark {

// Binary search is only needed on a random logical jump in an orbit with
// sharing. Sequential reads cross boundaries by advancing a single span.
struct RefOrbitSpanCursor {
    uint64_t Logical{UINT64_MAX}, Physical{}, Next{}, End{};

    CUDA_CRAP void
    Seek(const RefOrbitBlockView &view, uint64_t index)
    {
        Logical = index;
        if (!view.SpanCount) {
            Physical = index;
            End = view.Count;
            return;
        }
        uint64_t low = 1, high = view.SpanCount;
        while (low < high && index) {
            const auto mid = low + (high - low) / 2;
            if (view.Spans[2 * mid] <= index)
                low = mid + 1;
            else
                high = mid;
        }
        Next = low;
        Physical = view.Spans[2 * low - 1] + (index - view.Spans[2 * low - 2]);
        End = Next == view.SpanCount ? view.Count : view.Spans[2 * Next];
    }

    CUDA_CRAP bool
    Advance(const RefOrbitBlockView &view)
    {
        if (++Logical != End) {
            ++Physical;
            return true;
        }
        // There is no span following the last logical sample. Keep
        // exhausted cursors at the sentinel without touching the map.
        if (Logical == view.Count)
            return false;
        Physical = view.Spans[2 * Next + 1];
        ++Next;
        End = Next == view.SpanCount ? view.Count : view.Spans[2 * Next];
        return false;
    }
};

// Corrections are modular differences of the native word encodings, never
// floating-point subtractions. The forward byte stream and reverse literal
// stream share one aligned block. An optional bitmap skips zero deltas.
template <class F> struct RefOrbitBlockCursor {
    RefOrbitSpanCursor Where{};
    RefOrbitBlockPredictor<F> Current{};
    uint64_t Block{}, Literals{}, CorrectionMask{};
    uint32_t Byte{};
    bool Raw{}, Half{};

    CUDA_CRAP uint8_t
    ReadByte(const RefOrbitBlockView &view)
    {
        return reinterpret_cast<const uint8_t *>(view.Words + Block)[Byte++];
    }

    template <class Path>
    CUDA_CRAP static RefOrbitStorageMode
    Method(const RefOrbitBlockView &view)
    {
        if constexpr (std::is_same_v<Path, RefOrbitPackedAccess>)
            return view.Settings.Method;
        else
            return Path::Method;
    }

    template <class Path>
    CUDA_CRAP void
    Step(const RefOrbitBlockView &view, uint32_t offset)
    {
        const auto method = Method<Path>(view);
        Current.Predict(view.C, method);
        if (RefOrbitHasCorrectionMask(method) &&
            !RefOrbitNeedsCorrection(
                view, Block + RefOrbitWordFormat<F>::PairWords, offset, CorrectionMask))
            return;
        uint32_t code = ReadByte(view);
        int32_t dx, dy;
        if (code == RefOrbitWideCorrection) {
            code = ReadByte(view);
            code |= static_cast<uint32_t>(ReadByte(view)) << 8;
            if (code == RefOrbitLiteralCorrection) {
                Literals -= RefOrbitWordFormat<F>::PairWords;
                Current.Correct(RefOrbitWordFormat<F>::FromPair(view.Words + Literals, 0),
                                RefOrbitWordFormat<F>::FromPair(view.Words + Literals, 1),
                                method);
                return;
            }
            dx = static_cast<int8_t>(code & 255);
            dy = static_cast<int8_t>(code >> 8);
        } else {
            dx = static_cast<int32_t>((code & 15) ^ 8) - 8;
            dy = static_cast<int32_t>((code >> 4) ^ 8) - 8;
        }
        Current.Correct(
            RefOrbitWordFormat<F>::Decode(RefOrbitWordBits(Current.X) +
                                          static_cast<typename RefOrbitWordFormat<F>::Word>(dx)),
            RefOrbitWordFormat<F>::Decode(RefOrbitWordBits(Current.Y) +
                                          static_cast<typename RefOrbitWordFormat<F>::Word>(dy)),
            method);
    }

    template <class Path>
    CUDA_CRAP void
    Restart(const RefOrbitBlockView &view, uint32_t offset)
    {
        // The format admits only 32, 64 and 128 samples per block.
        const auto shift = view.Settings.BlockSize == 64 ? 6 : view.Settings.BlockSize == 32 ? 5 : 7;
        const auto block = Where.Physical >> shift;
        const uint64_t start = view.Offsets[block];
        Block = start & RefOrbitBlockOffsetMask;
        Raw = (start & RefOrbitLiteralBlock) != 0;
        Half = (start & RefOrbitHalfBlock) != 0;
        if (Raw)
            return;
        Literals = view.Offsets[block + 1] & RefOrbitBlockOffsetMask;
        const auto method = Method<Path>(view);
        Byte = RefOrbitWordFormat<F>::PairWords * 8 +
               RefOrbitMaskWords(method, view.Settings.BlockSize) * 8;
        Current.Start(RefOrbitWordFormat<F>::FromPair(view.Words + Block, 0),
                      RefOrbitWordFormat<F>::FromPair(view.Words + Block, 1),
                      method);
        for (uint32_t j = 1; j <= offset; ++j)
            Step<Path>(view, j);
    }

    // A valid index is required by rendering. Checked callers also get a
    // harmless empty result for an exhausted or absent reference.
    CUDA_CRAP RefOrbitDecodedSample<F>
    Read(const RefOrbitBlockView &view, uint64_t index)
    {
        return ReadAs<RefOrbitPackedAccess>(view, index);
    }

    // A linear reader maps logical indices directly to physical indices.
    // Specialization also removes unused predictor state from each pixel.
    template <class Path>
    CUDA_CRAP RefOrbitDecodedSample<F>
    ReadAs(const RefOrbitBlockView &view, uint64_t index)
    {
        if (index >= view.Count)
            return {};
        if (index != Where.Logical) {
            const bool sequential = Where.Logical != UINT64_MAX && index == Where.Logical + 1;
            bool contiguous = sequential;
            if constexpr (Path::Linear) {
                Where.Logical = index;
                Where.Physical = index;
            } else if (sequential) {
                contiguous = Where.Advance(view);
            } else {
                Where.Seek(view, index);
            }
            const uint32_t offset =
                static_cast<uint32_t>(Where.Physical & (view.Settings.BlockSize - 1));
            if (!contiguous || !offset)
                Restart<Path>(view, offset);
            else if (!Raw)
                Step<Path>(view, offset);
        }
        if (Raw) {
            const auto offset = Where.Physical & (view.Settings.BlockSize - 1);
            const auto *words =
                view.Words + Block + (RefOrbitWordFormat<F>::PairWords + view.Extended) * offset;
            const uint64_t exponents = view.Extended ? words[RefOrbitWordFormat<F>::PairWords] : 0;
            return {RefOrbitWordFormat<F>::FromPair(words, 0),
                    RefOrbitWordFormat<F>::FromPair(words, 1),
                    static_cast<int32_t>(exponents),
                    static_cast<int32_t>(exponents >> 32)};
        }
        RefOrbitDecodedSample<F> result{Current.X, Current.Y};
        if (view.Extended) {
            result.X = UnfoldRefOrbitComponent(Current.X, result.Ex, Half);
            result.Y = UnfoldRefOrbitComponent(Current.Y, result.Ey, Half);
        }
        return result;
    }
};

// Host readers also serve the unsealed builder, whose pending samples
// have a common representation. Device code only instantiates its own width.
struct RefOrbitHostBlockCursor {
    RefOrbitBlockCursor<float> Single{};
    RefOrbitBlockCursor<double> Double{};

    RefOrbitSampleWords
    Read(const RefOrbitBlockView &view, uint64_t index)
    {
        if (view.Single) {
            const auto sample = Single.Read(view, index);
            return {ExpandRefOrbitFloat(sample.X), ExpandRefOrbitFloat(sample.Y), sample.Ex, sample.Ey};
        }
        const auto sample = Double.Read(view, index);
        return {sample.X, sample.Y, sample.Ex, sample.Ey};
    }
};

} // namespace FractalShark
