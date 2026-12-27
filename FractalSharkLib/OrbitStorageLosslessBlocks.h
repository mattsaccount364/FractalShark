#pragma once

#include "OrbitStorageLosslessFixedBitmap.h"
#include "OrbitStorageLosslessFma.h"
#include "OrbitStorageLosslessFmaBitmap.h"

namespace FractalShark::OrbitStorage::Blocks {

template <class F> struct State {
    F X{}, Y{};
    int64_t Qx{}, Qy{};

    CUDA_CRAP void
    Start(F x, F y, Mode method)
    {
        X = x;
        Y = y;
        if (method == Mode::LosslessFixedBitmap) {
            Qx = Quantize(x);
            Qy = Quantize(y);
        }
    }

    CUDA_CRAP void
    Predict(const Center &c, Mode method)
    {
        if (method == Mode::LosslessFixedBitmap) {
            PredictFixed(X, Y, Qx, Qy, c);
        } else {
            PredictFma(X, Y, c);
        }
    }

    CUDA_CRAP void
    Correct(F x, F y, Mode method)
    {
        if (method == Mode::LosslessFixedBitmap) {
            Qx = Adjust(Qx, X, x);
            Qy = Adjust(Qy, Y, y);
        }
        X = x;
        Y = y;
    }
};

// Binary search is only needed on a random logical jump in an orbit with
// sharing. Sequential reads cross boundaries by advancing a single span.
struct Position {
    uint64_t Logical{UINT64_MAX}, Physical{}, Next{}, End{};

    CUDA_CRAP void
    Seek(const View &view, uint64_t index)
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
    Advance(const View &view)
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
template <class F> struct BlockCursor {
    Position Where{};
    State<F> Current{};
    uint64_t Block{}, Literals{}, CorrectionMask{};
    uint32_t Byte{};
    bool Raw{}, Half{};

    CUDA_CRAP uint8_t
    ReadByte(const View &view)
    {
        return reinterpret_cast<const uint8_t *>(view.Words + Block)[Byte++];
    }

    template <class Path>
    CUDA_CRAP static Mode
    Method(const View &view)
    {
        if constexpr (std::is_same_v<Path, Access::Packed>)
            return view.Settings.Method;
        else
            return Path::Method;
    }

    template <class Path>
    CUDA_CRAP void
    Step(const View &view, uint32_t offset)
    {
        const auto method = Method<Path>(view);
        Current.Predict(view.C, method);
        if (HasMask(method) &&
            !NeedsCorrection(view, Block + Format<F>::PairWords, offset, CorrectionMask))
            return;
        uint32_t code = ReadByte(view);
        int32_t dx, dy;
        if (code == Widen) {
            code = ReadByte(view);
            code |= static_cast<uint32_t>(ReadByte(view)) << 8;
            if (code == Literal) {
                Literals -= Format<F>::PairWords;
                Current.Correct(Format<F>::FromPair(view.Words + Literals, 0),
                                Format<F>::FromPair(view.Words + Literals, 1),
                                method);
                return;
            }
            dx = static_cast<int8_t>(code & 255);
            dy = static_cast<int8_t>(code >> 8);
        } else {
            dx = static_cast<int32_t>((code & 15) ^ 8) - 8;
            dy = static_cast<int32_t>((code >> 4) ^ 8) - 8;
        }
        Current.Correct(Format<F>::Decode(Bits(Current.X) + static_cast<typename Format<F>::Word>(dx)),
                        Format<F>::Decode(Bits(Current.Y) + static_cast<typename Format<F>::Word>(dy)),
                        method);
    }

    template <class Path>
    CUDA_CRAP void
    Restart(const View &view, uint32_t offset)
    {
        // The format admits only 32, 64 and 128 samples per block.
        const auto shift = view.Settings.BlockSize == 64 ? 6 : view.Settings.BlockSize == 32 ? 5 : 7;
        const auto block = Where.Physical >> shift;
        const uint64_t start = view.Offsets[block];
        Block = start & OffsetMask;
        Raw = (start & LiteralBlock) != 0;
        Half = (start & HalfBlock) != 0;
        if (Raw)
            return;
        Literals = view.Offsets[block + 1] & OffsetMask;
        const auto method = Method<Path>(view);
        Byte = Format<F>::PairWords * 8 + MaskWords(method, view.Settings.BlockSize) * 8;
        Current.Start(Format<F>::FromPair(view.Words + Block, 0),
                      Format<F>::FromPair(view.Words + Block, 1),
                      method);
        for (uint32_t j = 1; j <= offset; ++j)
            Step<Path>(view, j);
    }

    // A valid index is required by rendering. Checked callers also get a
    // harmless empty result for an exhausted or absent reference.
    CUDA_CRAP Decoded<F>
    Read(const View &view, uint64_t index)
    {
        return ReadAs<Access::Packed>(view, index);
    }

    // A linear reader maps logical indices directly to physical indices.
    // Specialization also removes unused predictor state from each pixel.
    template <class Path>
    CUDA_CRAP Decoded<F>
    ReadAs(const View &view, uint64_t index)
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
            const auto *words = view.Words + Block + (Format<F>::PairWords + view.Extended) * offset;
            const uint64_t exponents = view.Extended ? words[Format<F>::PairWords] : 0;
            return {Format<F>::FromPair(words, 0),
                    Format<F>::FromPair(words, 1),
                    static_cast<int32_t>(exponents),
                    static_cast<int32_t>(exponents >> 32)};
        }
        Decoded<F> result{Current.X, Current.Y};
        if (view.Extended) {
            result.X = Unfold(Current.X, result.Ex, Half);
            result.Y = Unfold(Current.Y, result.Ey, Half);
        }
        return result;
    }
};

// Host readers also serve the unsealed builder, whose pending samples
// have a common representation. Device code only instantiates its own width.
struct Cursor {
    BlockCursor<float> Single{};
    BlockCursor<double> Double{};

    Sample
    Read(const View &view, uint64_t index)
    {
        if (view.Single) {
            const auto sample = Single.Read(view, index);
            return {ExpandSingle(sample.X), ExpandSingle(sample.Y), sample.Ex, sample.Ey};
        }
        const auto sample = Double.Read(view, index);
        return {sample.X, sample.Y, sample.Ex, sample.Ey};
    }
};

} // namespace FractalShark::OrbitStorage::Blocks
