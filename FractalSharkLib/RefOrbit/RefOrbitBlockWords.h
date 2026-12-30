#pragma once

#include "HDRFloat.h"
#include "RefOrbit/RefOrbitStorage.h"
#include "dblflt.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace FractalShark {

// Addressing is independent of prediction. The CPU binds the selected
// method and handles spans. CUDA specializes the common span-free layout,
// using one general kernel for shared blocks to limit binary size. Direct
// dictionaries hold already converted samples and need no predictor.

struct RefOrbitDirectAccess {};
struct RefOrbitPackedAccess {
    static constexpr bool Linear = false;
};
enum class RefOrbitBlockAddress { Linear, Shared };
template <RefOrbitStorageMode M, RefOrbitBlockAddress Mapping> struct RefOrbitPredictiveAccess {
    static_assert(IsPackedRefOrbit(M));
    static constexpr RefOrbitStorageMode Method = M;
    static constexpr bool Linear = Mapping == RefOrbitBlockAddress::Linear;
};

struct RefOrbitPredictorCenter {
    double X{}, Y{};
    int64_t FixedX{}, FixedY{};
    float SingleX{}, SingleY{};
};

// The three streams can grow independently. Offsets are measured in 64-bit
// words, with one past-the-end offset following the last block. A span is a
// pair of logical and physical starts. No span ever references another span.
struct RefOrbitBlockView {
    const uint64_t *Words{};
    const uint64_t *Offsets{};
    const uint64_t *Spans{};
    uint64_t Count{}, PhysicalCount{}, SpanCount{};
    RefOrbitPredictorCenter C{};
    RefOrbitStorageOptions Settings{};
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
        return SpanCount && (Settings.Upload == RefOrbitDictionaryPolicy::Direct ||
                             (Settings.Upload == RefOrbitDictionaryPolicy::Automatic &&
                              PhysicalCount <= Count / minSharing));
    }
    uint64_t
    PreferredUploadBytes(size_t entryBytes) const
    {
        return PrefersDirect() ? PhysicalCount * entryBytes + 2 * SpanCount * sizeof(uint64_t) : Bytes();
    }
};

constexpr uint64_t RefOrbitLiteralBlock = uint64_t{1} << 63;
// Different producers normalize HDR mantissas to [1,2) or [1/2,1).
// A block records which convention to restore. Mixed blocks use literal storage.
constexpr uint64_t RefOrbitHalfBlock = uint64_t{1} << 62;
constexpr uint64_t RefOrbitBlockOffsetMask = RefOrbitHalfBlock - 1;
constexpr uint64_t RefOrbitSignBit = uint64_t{1} << 63;
constexpr uint64_t RefOrbitFractionMask = (uint64_t{1} << 52) - 1;
constexpr uint64_t RefOrbitUnitBits = uint64_t{1023} << 52;
constexpr uint8_t RefOrbitWideCorrection = 0x88;       // (-8,-8)
constexpr uint16_t RefOrbitLiteralCorrection = 0x8080; // (-128,-128)
constexpr unsigned RefOrbitFixedFractionBits = 61;
constexpr double RefOrbitFixedScale = 0x1p61;

CUDA_CRAP inline uint64_t
RefOrbitWordBits(double x)
{
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(x));
#else
    return std::bit_cast<uint64_t>(x);
#endif
}

CUDA_CRAP inline double
RefOrbitDoubleFromBits(uint64_t bits)
{
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<int64_t>(bits));
#else
    return std::bit_cast<double>(bits);
#endif
}

CUDA_CRAP inline uint32_t
RefOrbitWordBits(float x)
{
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    return std::bit_cast<uint32_t>(x);
#endif
}

CUDA_CRAP inline float
RefOrbitFloatFromBits(uint32_t bits)
{
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

template <class F> struct RefOrbitWordFormat {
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
            return RefOrbitFloatFromBits(bits);
        else
            return RefOrbitDoubleFromBits(bits);
    }

    CUDA_CRAP static F
    FromPair(const uint64_t *words, unsigned component)
    {
        if constexpr (Width == 32)
            return RefOrbitFloatFromBits(static_cast<uint32_t>(words[0] >> (component * 32)));
        else
            return RefOrbitDoubleFromBits(words[component]);
    }

    static void
    StorePair(uint64_t *words, F x, F y)
    {
        if constexpr (Width == 32)
            words[0] = RefOrbitWordBits(x) | (uint64_t{RefOrbitWordBits(y)} << 32);
        else {
            words[0] = RefOrbitWordBits(x);
            words[1] = RefOrbitWordBits(y);
        }
    }
};

// Only the host builder uses common binary64 scratch for both input widths.
// RefOrbitWideCorrection finite binary32 values exactly. Transport NaN payloads explicitly so
// loading a signaling NaN never silently sets its quiet bit.
inline double
ExpandRefOrbitFloat(float value)
{
    const auto bits = RefOrbitWordBits(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return RefOrbitDoubleFromBits((uint64_t{bits >> 31} << 63) | 0x7ff0000000000000ull |
                                      (bits & 0x7fffffu));
    return static_cast<double>(value);
}

inline float
RestoreRefOrbitFloat(double value)
{
    const auto bits = RefOrbitWordBits(value);
    if ((bits & ~RefOrbitSignBit) > 0x7ff0000000000000ull)
        return RefOrbitFloatFromBits(static_cast<uint32_t>(bits >> 63) << 31 | 0x7f800000u |
                                     static_cast<uint32_t>(bits & 0x7fffffu));
    return static_cast<float>(value);
}

template <class T>
inline constexpr bool RefOrbitUsesFloat = std::is_same_v<T, float> || std::is_same_v<T, HDRFloat<float>>;

template <class F> struct RefOrbitDecodedSample {
    F X{}, Y{};
    int32_t Ex{}, Ey{};
};

// Both published HDR exponents participate in prefix comparison, even for
// zeros and for numerically equal samples with different normalizations.
struct RefOrbitSampleWords {
    double X{}, Y{};
    int32_t Ex{}, Ey{};

    // Keep the physical words unmodified for equality, hashing and coding.
    // The arithmetic views preserve also the raw exponent of a signed zero.
    CUDA_CRAP HDRFloat<double>
    Real() const
    {
        return {Ex, X};
    }
    CUDA_CRAP HDRFloat<double>
    Imag() const
    {
        return {Ey, Y};
    }

    bool
    operator==(const RefOrbitSampleWords &other) const
    {
        return RefOrbitWordBits(X) == RefOrbitWordBits(other.X) &&
               RefOrbitWordBits(Y) == RefOrbitWordBits(other.Y) && Ex == other.Ex && Ey == other.Ey;
    }

    static RefOrbitSampleWords
    Capture(float x, float y)
    {
        return {ExpandRefOrbitFloat(x), ExpandRefOrbitFloat(y), 0, 0};
    }
    template <HDROrder Order>
    static RefOrbitSampleWords
    Capture(const HDRFloat<float> &x, const HDRFloat<float, Order> &y)
    {
        return {ExpandRefOrbitFloat(x.getMantissa()),
                ExpandRefOrbitFloat(y.getMantissa()),
                x.getExp(),
                y.getExp()};
    }
    static RefOrbitSampleWords
    Capture(double x, double y)
    {
        return {x, y, 0, 0};
    }
    template <HDROrder Order>
    static RefOrbitSampleWords
    Capture(const HDRFloat<double> &x, const HDRFloat<double, Order> &y)
    {
        return {x.getMantissa(), y.getMantissa(), x.getExp(), y.getExp()};
    }
};

// Match the CPU's MattDblflt(double) split and TwoSum. Explicit PTX
// round-to-nearest operations keep subnormal tails even with fast math.
CUDA_CRAP inline void
SplitRefOrbitMantissa(double value, CudaDblflt<MattDblflt> &result)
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
PublishRefOrbitComponent(double mantissa, int32_t exponent, T &result)
{
    if constexpr (std::is_same_v<T, double>) {
        result = mantissa;
    } else if constexpr (std::is_same_v<T, HDRFloat<double>> ||
                         std::is_same_v<T, HDRFloat<double, HDROrder::Right>>) {
        result.setMantissa(mantissa);
        result.setExp(exponent);
    } else if constexpr (std::is_same_v<T, CudaDblflt<MattDblflt>>) {
        SplitRefOrbitMantissa(mantissa, result);
    } else {
        static_assert(std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>>> ||
                      std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>, HDROrder::Right>>);
        CudaDblflt<MattDblflt> pair;
        SplitRefOrbitMantissa(mantissa, pair);
        result.setMantissa(pair);
        result.setExp(exponent);
    }
}

template <class T>
CUDA_CRAP inline void
PublishRefOrbitComponent(float mantissa, int32_t exponent, T &result)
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
UnfoldRefOrbitComponent(F value, int32_t &exponent, bool half)
{
    const auto bits = RefOrbitWordBits(value);
    if (!(bits & ~RefOrbitWordFormat<F>::SignBit)) {
        exponent = GenericHdrBase<F>::MIN_BIG_EXPONENT();
        return value;
    }
    const int bias = RefOrbitWordFormat<F>::Bias - static_cast<int>(half);
    exponent = static_cast<int32_t>((bits & ~RefOrbitWordFormat<F>::SignBit) >>
                                    RefOrbitWordFormat<F>::FractionWidth) -
               bias;
    return RefOrbitWordFormat<F>::Decode(
        (bits & (RefOrbitWordFormat<F>::SignBit | RefOrbitWordFormat<F>::FractionMask)) |
        (static_cast<typename RefOrbitWordFormat<F>::Word>(bias)
         << RefOrbitWordFormat<F>::FractionWidth));
}

CUDA_CRAP inline double
UnfoldRefOrbitComponent(double value, int32_t &exponent)
{
    return UnfoldRefOrbitComponent(value, exponent, false);
}

} // namespace FractalShark
