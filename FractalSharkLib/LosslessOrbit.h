#pragma once

#include "HDRFloat.h"
#include "dblflt.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace FractalShark::Lossless {

// All three predictors encode the very same published words. Predictor state
// is local to a physical block. Only the CPU writer needs a high precision c.
enum class Predictor : uint8_t { Fma, Wide, Fixed, FmaBitmap };

// The two masked formats use the same mask and corrections for both predictors.
// FMA keeps the published precision. Only the fixed predictor has guard bits.
CUDA_CRAP inline constexpr bool
HasMask(Predictor method)
{
    return method == Predictor::Fixed || method == Predictor::FmaBitmap;
}
enum class Dictionary : uint8_t { Automatic, Packed, Direct };

// Packed serves all encodings on both processors. For unshared CUDA
// references the launch can eliminate span tracking and specialize the
// predictor. Direct addresses the uploaded dictionary of typed samples.
enum class Access { Packed, LinearFma, LinearFixed, Direct, LinearFmaBitmap };

struct Options {
    Predictor Method{Predictor::Fma};
    Dictionary Upload{Dictionary::Automatic};
    uint32_t BlockSize{64};
    bool operator==(const Options &) const = default;
};

struct Center {
    double X{}, Y{};
    int64_t FixedX{}, FixedY{};
    float SingleX{}, SingleY{};
};

// The three streams can grow independently. Offsets are measured in 64-bit
// words, with one past-the-end offset following the last block. A span is a
// pair of logical and physical starts. No span ever references another span.
struct View {
    const uint64_t *Words{};
    const uint64_t *Offsets{};
    const uint64_t *Spans{};
    uint64_t Count{}, PhysicalCount{}, SpanCount{};
    Center C{};
    Options Settings{};
    bool Extended{}, Single{};

    uint64_t
    Blocks() const
    {
        return (PhysicalCount + Settings.BlockSize - 1) / Settings.BlockSize;
    }
    uint64_t
    WordCount() const
    {
        return Offsets[Blocks()];
    }
    uint64_t
    Bytes() const
    {
        return (WordCount() + Blocks() + 1 + 2 * SpanCount) * sizeof(uint64_t);
    }

    // A direct upload can skip block replay without ever expanding the
    // logical orbit. Prefer it only when the dictionary occupies at most
    // one eighth of the corresponding uncompressed device sample array.
    bool
    PrefersDirect() const
    {
        constexpr uint64_t minSharing = 8;
        return SpanCount &&
               (Settings.Upload == Dictionary::Direct ||
                (Settings.Upload == Dictionary::Automatic && PhysicalCount <= Count / minSharing));
    }
    uint64_t
    PreferredUploadBytes(size_t entryBytes) const
    {
        return PrefersDirect() ? PhysicalCount * entryBytes + 2 * SpanCount * sizeof(uint64_t) : Bytes();
    }
};

constexpr uint64_t LiteralBlock = uint64_t{1} << 63;
// Different producers normalize HDR mantissas to [1,2) or [1/2,1).
// A block records which convention to restore. Mixed blocks use literal storage.
constexpr uint64_t HalfBlock = uint64_t{1} << 62;
constexpr uint64_t OffsetMask = HalfBlock - 1;
constexpr uint64_t Sign = uint64_t{1} << 63;
constexpr uint64_t Fraction = (uint64_t{1} << 52) - 1;
constexpr uint64_t One = uint64_t{1023} << 52;
constexpr uint8_t Widen = 0x88;      // (-8,-8)
constexpr uint16_t Literal = 0x8080; // (-128,-128)
constexpr unsigned FractionBits = 61;
constexpr double Scale = 0x1p61;

CUDA_CRAP inline uint64_t
Bits(double x)
{
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(x));
#else
    return std::bit_cast<uint64_t>(x);
#endif
}

CUDA_CRAP inline double
Number(uint64_t bits)
{
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<int64_t>(bits));
#else
    return std::bit_cast<double>(bits);
#endif
}

CUDA_CRAP inline uint32_t
Bits(float x)
{
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    return std::bit_cast<uint32_t>(x);
#endif
}

CUDA_CRAP inline float
SingleNumber(uint32_t bits)
{
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

template <class F> struct Format {
    using Word = std::conditional_t<std::is_same_v<F, float>, uint32_t, uint64_t>;
    static constexpr unsigned Width = sizeof(Word) * 8;
    static constexpr int FractionWidth = Width == 32 ? 23 : 52;
    static constexpr int Bias = Width == 32 ? 127 : 1023;
    static constexpr Word SignBit = Word{1} << (Width - 1);
    static constexpr Word FractionMask = (Word{1} << FractionWidth) - 1;
    static constexpr unsigned PairWords = sizeof(F) / 4;

    CUDA_CRAP static F
    Decode(Word bits)
    {
        if constexpr (Width == 32)
            return SingleNumber(bits);
        else
            return Number(bits);
    }

    CUDA_CRAP static F
    FromPair(const uint64_t *words, unsigned component)
    {
        if constexpr (Width == 32)
            return SingleNumber(static_cast<uint32_t>(words[0] >> (component * 32)));
        else
            return Number(words[component]);
    }

    static void
    StorePair(uint64_t *words, F x, F y)
    {
        if constexpr (Width == 32)
            words[0] = Bits(x) | (uint64_t{Bits(y)} << 32);
        else {
            words[0] = Bits(x);
            words[1] = Bits(y);
        }
    }
};

// Only the host builder uses common binary64 scratch for both input widths.
// Widen finite binary32 values exactly. Transport NaN payloads explicitly so
// loading a signaling NaN never silently sets its quiet bit.
inline double
ExpandSingle(float value)
{
    const auto bits = Bits(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return Number((uint64_t{bits >> 31} << 63) | 0x7ff0000000000000ull | (bits & 0x7fffffu));
    return static_cast<double>(value);
}

inline float
RestoreSingle(double value)
{
    const auto bits = Bits(value);
    if ((bits & ~Sign) > 0x7ff0000000000000ull)
        return SingleNumber(static_cast<uint32_t>(bits >> 63) << 31 | 0x7f800000u |
                            static_cast<uint32_t>(bits & 0x7fffffu));
    return static_cast<float>(value);
}

template <class T>
inline constexpr bool SingleSource = std::is_same_v<T, float> || std::is_same_v<T, HDRFloat<float>>;

template <class F> struct Decoded {
    F X{}, Y{};
    int32_t Ex{}, Ey{};
};

// Both published HDR exponents participate in prefix comparison, even for
// zeros and for numerically equal samples with different normalizations.
struct Sample {
    double X{}, Y{};
    int32_t Ex{}, Ey{};

    bool
    operator==(const Sample &other) const
    {
        return Bits(X) == Bits(other.X) && Bits(Y) == Bits(other.Y) && Ex == other.Ex && Ey == other.Ey;
    }

    static Sample
    Capture(float x, float y)
    {
        return {ExpandSingle(x), ExpandSingle(y), 0, 0};
    }
    template <HDROrder Order>
    static Sample
    Capture(const HDRFloat<float> &x, const HDRFloat<float, Order> &y)
    {
        return {ExpandSingle(x.getMantissa()), ExpandSingle(y.getMantissa()), x.getExp(), y.getExp()};
    }
    static Sample
    Capture(double x, double y)
    {
        return {x, y, 0, 0};
    }
    template <HDROrder Order>
    static Sample
    Capture(const HDRFloat<double> &x, const HDRFloat<double, Order> &y)
    {
        return {x.getMantissa(), y.getMantissa(), x.getExp(), y.getExp()};
    }
};

// Match the CPU's MattDblflt(double) split and TwoSum. Explicit PTX
// round-to-nearest operations keep subnormal tails even with fast math.
CUDA_CRAP inline void
Split(double value, CudaDblflt<MattDblflt> &result)
{
#if defined(__CUDA_ARCH__)
    float a, b, head, tail, t1, t2;
    double wide;
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(a) : "d"(value));
    asm("cvt.f64.f32 %0, %1;" : "=d"(wide) : "f"(a));
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(b) : "d"(__dsub_rn(value, wide)));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(head) : "f"(a), "f"(b));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(t1) : "f"(head), "f"(a));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(t2) : "f"(head), "f"(t1));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(t1) : "f"(b), "f"(t1));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(t2) : "f"(a), "f"(t2));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(tail) : "f"(t1), "f"(t2));
    result.d.head = head;
    result.d.tail = tail;
#else
    result = CudaDblflt<MattDblflt>{value};
#endif
}

template <class T>
CUDA_CRAP inline void
Publish(double mantissa, int32_t exponent, T &result)
{
    if constexpr (std::is_same_v<T, double>) {
        result = mantissa;
    } else if constexpr (std::is_same_v<T, HDRFloat<double>> ||
                         std::is_same_v<T, HDRFloat<double, HDROrder::Right>>) {
        result.setMantissa(mantissa);
        result.setExp(exponent);
    } else if constexpr (std::is_same_v<T, CudaDblflt<MattDblflt>>) {
        Split(mantissa, result);
    } else {
        static_assert(std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>>> ||
                      std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>, HDROrder::Right>>);
        CudaDblflt<MattDblflt> pair;
        Split(mantissa, pair);
        result.setMantissa(pair);
        result.setExp(exponent);
    }
}

template <class T>
CUDA_CRAP inline void
Publish(float mantissa, int32_t exponent, T &result)
{
    if constexpr (std::is_same_v<T, float>)
        result = mantissa;
    else {
        static_assert(std::is_same_v<T, HDRFloat<float>> ||
                      std::is_same_v<T, HDRFloat<float, HDROrder::Right>>);
        result.setMantissa(mantissa);
        result.setExp(exponent);
    }
}

template <class F>
CUDA_CRAP inline F
Unfold(F value, int32_t &exponent, bool half)
{
    const auto bits = Bits(value);
    if (!(bits & ~Format<F>::SignBit)) {
        exponent = GenericHdrBase<F>::MIN_BIG_EXPONENT();
        return value;
    }
    const int bias = Format<F>::Bias - static_cast<int>(half);
    exponent = static_cast<int32_t>((bits & ~Format<F>::SignBit) >> Format<F>::FractionWidth) - bias;
    return Format<F>::Decode((bits & (Format<F>::SignBit | Format<F>::FractionMask)) |
                             (static_cast<typename Format<F>::Word>(bias) << Format<F>::FractionWidth));
}

CUDA_CRAP inline double
Unfold(double value, int32_t &exponent)
{
    return Unfold(value, exponent, false);
}

// Do not let the CUDA compilation unit's fast-math setting flush a
// subnormal input or result of a predictor operation.
CUDA_CRAP inline float
MultiplyAdd(float x, float y, float z)
{
#if defined(__CUDA_ARCH__)
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(x), "f"(y), "f"(z));
    return result;
#else
    return std::fma(x, y, z);
#endif
}

CUDA_CRAP inline float
Twice(float x)
{
#if defined(__CUDA_ARCH__)
    float result;
    asm("add.rn.f32 %0, %1, %1;" : "=f"(result) : "f"(x));
    return result;
#else
    return x + x;
#endif
}

CUDA_CRAP inline double
MultiplyAdd(double x, double y, double z)
{
#if defined(__CUDA_ARCH__)
    return __fma_rn(x, y, z);
#else
    return std::fma(x, y, z);
#endif
}

// Round a signed 128-bit product by adding half a quantum and taking
// the arithmetic quotient. Only the low 64 result bits are needed.
// The unsigned shifts also define carry and wrap at negative products.
template <unsigned Shift>
CUDA_CRAP inline uint64_t
Product(int64_t a, int64_t b)
{
#if defined(__CUDA_ARCH__)
    const uint64_t hi = static_cast<uint64_t>(__mul64hi(a, b));
    const uint64_t lo = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
#elif defined(_MSC_VER)
    int64_t high;
    const uint64_t lo = static_cast<uint64_t>(_mul128(a, b, &high));
    const uint64_t hi = static_cast<uint64_t>(high);
#else
    const auto value = static_cast<__int128>(a) * b;
    const uint64_t hi = static_cast<uint64_t>(value >> 64);
    const uint64_t lo = static_cast<uint64_t>(value);
#endif
    return ((hi << (64 - Shift)) | (lo >> Shift)) + ((lo >> (Shift - 1)) & 1);
}

template <class F>
CUDA_CRAP inline int64_t
Quantize(F value)
{
    // Keep the fixed predictor in its bounded orbit domain. A larger
    // escape value retains its corrected double words, but resets the
    // predictor coordinate rather than risking an out-of-range cast.
    if ((Bits(value) & ~Format<F>::SignBit) > Bits(F{2}))
        return 0;
#if defined(__CUDA_ARCH__)
    if constexpr (std::is_same_v<F, float>)
        return __float2ll_rn(value * static_cast<F>(Scale));
    else
        return __double2ll_rn(value * Scale);
#else
    return static_cast<int64_t>(std::nearbyint(value * static_cast<F>(Scale)));
#endif
}

// A corrected coordinate locates the true state within a rounding interval.
// Keep an already correct estimate. Otherwise approach the interval from
// the prediction side, staying two grid units inside its boundary. The
// spacing on the lower side of an exact power of two is half the upper one.
// This affects only future prediction. The returned words are always exact.
template <class F>
CUDA_CRAP inline int64_t
Adjust(int64_t state, F prediction, F actual)
{
    if (Bits(prediction) == Bits(actual))
        return state;
    const auto magnitude = Bits(actual) & ~Format<F>::SignBit;
    if (magnitude > Bits(F{2}))
        return 0;
    const auto center = Quantize(actual);
    int shift = static_cast<int>(magnitude >> Format<F>::FractionWidth) - Format<F>::Bias +
                static_cast<int>(FractionBits) - Format<F>::FractionWidth - 1;
    if (!(magnitude & Format<F>::FractionMask) && (Bits(prediction) & ~Format<F>::SignBit) < magnitude)
        --shift;
    if (shift <= 1)
        return center;
    const int64_t offset = (int64_t{1} << shift) - 2;
    return prediction > actual ? center + offset : center - offset;
}

template <class F> struct State {
    F X{}, Y{};
    int64_t Qx{}, Qy{};

    CUDA_CRAP void
    Start(F x, F y, Predictor method)
    {
        X = x;
        Y = y;
        if (method == Predictor::Fixed) {
            Qx = Quantize(x);
            Qy = Quantize(y);
        }
    }

    CUDA_CRAP void
    Predict(const Center &c, Predictor method)
    {
        if (method == Predictor::Fixed) {
            const uint64_t x = static_cast<uint64_t>(Qx), y = static_cast<uint64_t>(Qy);
            Qx = static_cast<int64_t>(
                Product<FractionBits>(static_cast<int64_t>(x + y), static_cast<int64_t>(x - y)) +
                static_cast<uint64_t>(c.FixedX));
            Qy = static_cast<int64_t>(
                Product<FractionBits - 1>(static_cast<int64_t>(x), static_cast<int64_t>(y)) +
                static_cast<uint64_t>(c.FixedY));
            // Convert directly to the publication width to avoid double rounding.
            X = static_cast<F>(Qx) * static_cast<F>(1.0 / Scale);
            Y = static_cast<F>(Qy) * static_cast<F>(1.0 / Scale);
        } else if constexpr (std::is_same_v<F, float>) {
            const auto twiceX = Twice(X);
            X = MultiplyAdd(X, X, MultiplyAdd(-Y, Y, c.SingleX));
            Y = MultiplyAdd(twiceX, Y, c.SingleY);
        } else {
            const auto oldX = X;
            X = MultiplyAdd(X, X, MultiplyAdd(-Y, Y, c.X));
            Y = MultiplyAdd(oldX + oldX, Y, c.Y);
        }
    }

    CUDA_CRAP void
    Correct(F x, F y, Predictor method)
    {
        if (method == Predictor::Fixed) {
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

    template <Access Path>
    CUDA_CRAP static Predictor
    Method(const View &view)
    {
        if constexpr (Path == Access::LinearFma)
            return Predictor::Fma;
        if constexpr (Path == Access::LinearFixed)
            return Predictor::Fixed;
        if constexpr (Path == Access::LinearFmaBitmap)
            return Predictor::FmaBitmap;
        return view.Settings.Method;
    }

    template <Access Path>
    CUDA_CRAP void
    Step(const View &view, uint32_t offset)
    {
        const auto method = Method<Path>(view);
        Current.Predict(view.C, method);
        if (HasMask(method)) {
            // Bit zero describes the first transition *after* the anchor.
            // Restart replays from that transition even on a random jump.
            const auto bit = offset - 1;
            if (!(bit % 64))
                CorrectionMask = view.Words[Block + Format<F>::PairWords + bit / 64];
            const bool corrected = (CorrectionMask & 1) != 0;
            CorrectionMask >>= 1;
            if (!corrected)
                return;
        }
        uint32_t code = method == Predictor::Wide ? Widen : ReadByte(view);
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

    template <Access Path>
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
        Byte =
            Format<F>::PairWords * 8 + (HasMask(method) ? ((view.Settings.BlockSize + 63) / 64) * 8 : 0);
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
    template <Access Path>
    CUDA_CRAP Decoded<F>
    ReadAs(const View &view, uint64_t index)
    {
        if (index >= view.Count)
            return {};
        if (index != Where.Logical) {
            const bool sequential = Where.Logical != UINT64_MAX && index == Where.Logical + 1;
            bool contiguous = sequential;
            if constexpr (Path == Access::LinearFma || Path == Access::LinearFixed ||
                          Path == Access::LinearFmaBitmap) {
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

} // namespace FractalShark::Lossless
