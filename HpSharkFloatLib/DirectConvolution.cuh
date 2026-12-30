#pragma once

// Cooperative integer convolution. The caller supplies ordinary
// normalized HpSharkFloat operands. Widely separated terms keep their own exponents.
// Every product column contributes to the carry before normalization.
#include "DirectConvolutionSession.h"
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace HpShark::DirectConvolution {
enum class Alignment { Common, Separate };
enum class Component : int { Real, Imag, SlopeReal, SlopeImag };

// Each warp owns one product column. A wider block lets the two
// normalization blocks finish a mid-sized active window in one tile.
constexpr int CaptureThreads = 2 * Threads;
constexpr int WordBits = 32;
constexpr int Stride = MaxActive + AlignmentWords;
constexpr unsigned AllLanes = 0xffffffffu;
constexpr int MaxColumns = ColumnCount(MaxActive);
// Three terms per stream. A contracted gap keeps a full checkpoint
// plus two guard words between the end of one term and the next.
constexpr int MaxPairs = (3 * MaxColumns + 2 * (MaxActive + 2)) / 2;
constexpr int ZeroExponent = -100'000'000;

// A column contains at most 2 * Stride products, possibly doubled.
// Its signed value fits in 96 bits. Storing the
// sign in the top word makes a floor division by 2^64 a signed load.
struct Column {
    uint32_t Low;
    uint32_t Middle;
    int32_t High;
};

__device__ inline Column
Plus(Column a, Column b)
{
    asm("add.cc.u32 %0,%0,%3;\n\t"
        "addc.cc.u32 %1,%1,%4;\n\t"
        "addc.u32 %2,%2,%5;"
        : "+r"(a.Low), "+r"(a.Middle), "+r"(a.High)
        : "r"(b.Low), "r"(b.Middle), "r"(b.High));
    return a;
}

__device__ inline Column
Minus(Column a, Column b)
{
    asm("sub.cc.u32 %0,%0,%3;\n\t"
        "subc.cc.u32 %1,%1,%4;\n\t"
        "subc.u32 %2,%2,%5;"
        : "+r"(a.Low), "+r"(a.Middle), "+r"(a.High)
        : "r"(b.Low), "r"(b.Middle), "r"(b.High));
    return a;
}

__device__ inline void
Accumulate(Column &sum, uint32_t x, uint32_t y)
{
    asm("mad.lo.cc.u32 %0,%3,%4,%0;\n\t"
        "madc.hi.cc.u32 %1,%3,%4,%1;\n\t"
        "addc.u32 %2,%2,0;"
        : "+r"(sum.Low), "+r"(sum.Middle), "+r"(sum.High)
        : "r"(x), "r"(y));
}

// Reduce unsigned products before attaching their signs. Every lane
// participates, including lanes with no products in a short column.
template <bool compact>
__device__ inline Column
SumWarp(Column value)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Turing has synchronized shuffles but no redux.sync. Each round
    // joins two disjoint groups with one full 96-bit addition per lane.
    for (int bit = 1; bit < Warp; bit *= 2) {
        const Column peer{__shfl_xor_sync(AllLanes, value.Low, bit),
                          __shfl_xor_sync(AllLanes, value.Middle, bit),
                          __shfl_xor_sync(AllLanes, value.High, bit)};
        value = Plus(value, peer);
    }
    return value;
#else
    if constexpr (!compact) {
        // A sum of 32 16-bit fields fits in one register. The top limb
        // never overflows under the signed column bound above.
        const uint32_t low = __reduce_add_sync(AllLanes, value.Low & 65535u);
        const uint32_t mid = __reduce_add_sync(AllLanes, value.Low >> 16) + (low >> 16);
        const uint32_t hi = __reduce_add_sync(AllLanes, value.Middle & 65535u) + (mid >> 16);
        const uint32_t top = __reduce_add_sync(AllLanes, value.Middle >> 16) + (hi >> 16);
        const int32_t carry = __reduce_add_sync(AllLanes, value.High) + int32_t(top >> 16);
        return {(low & 65535u) | (mid << 16), (hi & 65535u) | (top << 16), carry};
    } else {
        // Split the unsigned accumulator at bits 24 and 48. Even including the
        // previous carry, 32 low or middle fields sum to at most 2^29 - 1.
        // A stream has at most Stride products before signs and doubling, so
        // its high sum (including carries) is below Stride * 2^16.
        constexpr int fieldBits = 24;
        constexpr uint32_t fieldMask = (1u << fieldBits) - 1;
        static_assert(Warp == 32 && Stride < (1 << 13));
        const uint32_t low = __reduce_add_sync(AllLanes, value.Low & fieldMask);
        const uint32_t middle =
            __reduce_add_sync(AllLanes, __funnelshift_r(value.Low, value.Middle, fieldBits) & fieldMask);
        const uint32_t high =
            __reduce_add_sync(AllLanes, __funnelshift_r(value.Middle, uint32_t(value.High), 16));
        const uint32_t mid = middle + (low >> fieldBits);
        const uint32_t top = high + (mid >> fieldBits);
        // The low three bytes of each carried field are final. Join bytes
        // [low0, low1, low2, mid0] and [mid1, mid2, top0, top1].
        return {__byte_perm(low, mid, 0x4210), __byte_perm(mid, top, 0x5421), int32_t(top >> 16)};
    }
#endif
}

// Render keeps the alignment of each column bank so a stopping probe
// can finish the preceding step. Only Newton captures operand digits here.
// Only global allocations own arrays. The kernel has no local digit arrays.
struct Snapshot {
    uint32_t X[Stride];
    uint32_t Y[Stride];
    uint32_t Dx[Stride];
    uint32_t Dy[Stride];
    Alignment Mode;
    int XWord, YWord, DxWord, DyWord;
    int StateExponent;
    int SlopeExponent;
    bool XNegative;
    bool YNegative;
    bool DxNegative;
    bool DyNegative;
};

struct Workspace {
    Snapshot Even;
    Snapshot Odd;
    // Newton needs four simultaneous streams. The shared-input render kernels
    // use the same allocation as two alternating pairs of real/imaginary streams.
    Column Columns[4 * MaxColumns];
    // Separate exponents need independent terms. Staged Newton also
    // uses the two slope slots for the contributions involving Y.
    Column Second[4 * MaxColumns];
    uint64_t Extended[4 * MaxPairs];
};

// These fields are warp-uniform and invariant for an entire render launch.
// Pass them by value so multiple sessions never share a mutable CUDA symbol.
// The actual addend digits have lane-dependent addresses and stay in the endpoint.
struct ConstantWindow {
    int Base;
    bool Zero;
    bool Negative;

    template <class P>
    __host__ __device__ static ConstantWindow
    From(const HpSharkFloat<P> &value, int active)
    {
        return {value.Exponent + (int(P::GlobalNumUint32) - active) * WordBits,
                value.Digits[P::GlobalNumUint32 - 1] == 0,
                value.GetNegative()};
    }

    __device__ int
    Shift(int origin) const
    {
        return Zero ? 0 : Base - origin;
    }
};

template <class P>
__device__ inline int
Common(const HpSharkFloat<P> &x, const HpSharkFloat<P> &y, int ignored)
{
    constexpr int last = P::GlobalNumUint32 - 1;
    const bool xZero = x.Digits[last] == 0;
    const bool yZero = y.Digits[last] == 0;
    const int exponent = xZero ? (yZero ? -WordBits * (last + 1) : y.Exponent)
                               : (yZero ? x.Exponent : min(x.Exponent, y.Exponent));
    return exponent + ignored * WordBits;
}

// The word at signed index i of the shifted active window. Truncate
// the *inputs* at the same point as the NTT. Shifts never reintroduce
// excluded suffixes, including when computing a full-width checkpoint.
template <class P>
__device__ inline uint32_t
Aligned(const HpSharkFloat<P> &v, int i, int active, int shift)
{
    const uint32_t *src = v.Digits + P::GlobalNumUint32 - active;
    const int j = i - (shift >> 5);
    const unsigned s = unsigned(shift) & 31u;
    const uint32_t a = unsigned(j) < unsigned(active) ? src[j] : 0u;
    if constexpr (P::EnableFeatureFinder) {
        // Each Newton operand pair has at least one word-aligned input
        // in common-origin mode. The entire warp can skip its second load.
        if (s == 0)
            return a;
    }
    const uint32_t b = unsigned(j - 1) < unsigned(active) ? src[j - 1] : 0u;
    return __funnelshift_l(b, a, s);
}

template <class P>
__device__ inline int
Displacement(const HpSharkFloat<P> &v, int origin, int active)
{
    return v.Digits[P::GlobalNumUint32 - 1] == 0
               ? 0
               : v.Exponent + (int(P::GlobalNumUint32) - active) * WordBits - origin;
}

__device__ inline bool
FitsShift(int shift, int active, int length)
{
    // Of the four words above the product, allow one for a partially
    // aligned constant. The top three absorb carry and sign extension.
    const int available = 2 * length + 1 - active;
    return shift >= 0 && shift <= available * WordBits;
}

template <class P>
__device__ inline bool
FitsConstant(const HpSharkFloat<P> &v, int origin, int active, int length)
{
    return FitsShift(Displacement(v, origin, active), active, length);
}

template <class P>
__device__ inline int
ActiveBase(const HpSharkFloat<P> &value, int active)
{
    return value.Exponent + (int(P::GlobalNumUint32) - active) * WordBits;
}

struct InputShifts {
    int X, Y, Dx, Dy;
    Alignment Mode;
};

// Derive the same alignment in every Newton producer from the immutable old state.
// Only the leader writes the metadata used after the product barrier. In
// separate mode LayoutOf restores the whole-word part of each displacement.
template <class P>
__device__ inline InputShifts
PlanInputs(const Endpoint<P> &state, Snapshot &slot, int active)
{
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    const int length = active + AlignmentWords;
    InputShifts shifts{};
    const int ignored = int(P::GlobalNumUint32) - active;
    const int z = Common(state.ZReal, state.ZImag, ignored);
    const int xShift = Displacement(state.ZReal, z, active);
    const int yShift = Displacement(state.ZImag, z, active);
    bool fits = max(xShift, yShift) <= AlignmentWords * WordBits &&
                FitsConstant(state.CReal, 2 * z, active, length) &&
                FitsConstant(state.CImag, 2 * z, active, length);
    const int d = Common(state.DzdcReal, state.DzdcImag, ignored);
    const int dxShift = Displacement(state.DzdcReal, d, active);
    const int dyShift = Displacement(state.DzdcImag, d, active);
    fits = fits && max(dxShift, dyShift) <= AlignmentWords * WordBits &&
           FitsConstant(state.One, z + d, active, length);
    const int dx = ActiveBase(state.DzdcReal, active);
    const int dy = ActiveBase(state.DzdcImag, active);
    shifts.Dx = fits ? dxShift : dx & 31;
    shifts.Dy = fits ? dyShift : dy & 31;
    if (leader) {
        slot.SlopeExponent = d;
        slot.DxWord = dx >> 5;
        slot.DyWord = dy >> 5;
        slot.DxNegative = state.DzdcReal.GetNegative();
        slot.DyNegative = state.DzdcImag.GetNegative();
    }
    const int x = ActiveBase(state.ZReal, active);
    const int y = ActiveBase(state.ZImag, active);
    shifts.X = fits ? xShift : x & 31;
    shifts.Y = fits ? yShift : y & 31;
    shifts.Mode = fits ? Alignment::Common : Alignment::Separate;
    if (leader) {
        slot.Mode = shifts.Mode;
        slot.StateExponent = z;
        slot.XWord = x >> 5;
        slot.YWord = y >> 5;
        slot.XNegative = state.ZReal.GetNegative();
        slot.YNegative = state.ZImag.GetNegative();
    }
    return shifts;
}

// The default Newton kernel publishes all four operands in one snapshot
// before the warps start reading products from different components.
template <class P>
__device__ inline void
Capture(const Endpoint<P> &state, Snapshot &slot, int active)
{
    const int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= active + AlignmentWords)
        return;
    const auto shifts = PlanInputs<P>(state, slot, active);
    slot.X[t] = Aligned(state.ZReal, t, active, shifts.X);
    slot.Y[t] = Aligned(state.ZImag, t, active, shifts.Y);
    slot.Dx[t] = Aligned(state.DzdcReal, t, active, shifts.Dx);
    slot.Dy[t] = Aligned(state.DzdcImag, t, active, shifts.Dy);
}

struct InputPair {
    const uint32_t *X;
    const uint32_t *Y;
    bool XNegative;
    bool YNegative;
    Alignment Mode;
};

// Reuse the carry scratch until the grid publishes the product columns.
// The caller must synchronize the block before reading either span.
template <bool capture = false, class P>
__device__ inline InputPair
StagePair(const HpSharkFloat<P> &x,
          const HpSharkFloat<P> &y,
          int xShift,
          int yShift,
          int active,
          Alignment mode,
          uint64_t *shared)
{
    constexpr int lanes = capture ? CaptureThreads : Threads;
    const int length = active + AlignmentWords;
    auto *xs = reinterpret_cast<uint32_t *>(shared);
    auto *ys = xs + length;
    for (int i = threadIdx.x; i < length; i += lanes) {
        xs[i] = Aligned(x, i, active, xShift);
        ys[i] = Aligned(y, i, active, yShift);
    }
    return {xs, ys, x.GetNegative(), y.GetNegative(), mode};
}

// Each block derives its own alignment from the same immutable old Z. No
// block reads another block's capture before the column barrier. The two
// contiguous spans occupy 8 * (active + AlignmentWords) bytes, less than
// the carry scratch reused after that barrier. Both increasing i and
// decreasing j visit consecutive 32-bit banks within each warp.
template <bool capture, class P>
__device__ inline InputPair
StageInputs(const Endpoint<P> &state,
            Snapshot &slot,
            int active,
            uint64_t *shared,
            ConstantWindow real,
            ConstantWindow imag,
            int &origin)
{
    const int length = active + AlignmentWords;
    const int z = Common(state.ZReal, state.ZImag, int(P::GlobalNumUint32) - active);
    origin = 2 * z;
    const int xShift = Displacement(state.ZReal, z, active);
    const int yShift = Displacement(state.ZImag, z, active);
    const bool fits = max(xShift, yShift) <= AlignmentWords * WordBits &&
                      FitsShift(real.Shift(2 * z), active, length) &&
                      FitsShift(imag.Shift(2 * z), active, length);
    const int x = ActiveBase(state.ZReal, active);
    const int y = ActiveBase(state.ZImag, active);
    const auto mode = fits ? Alignment::Common : Alignment::Separate;
    const auto inputs = StagePair<capture>(
        state.ZReal, state.ZImag, fits ? xShift : x & 31, fits ? yShift : y & 31, active, mode, shared);
    if ((!capture || !fits) && blockIdx.x == 0 && threadIdx.x == 0) {
        // A capture never revisits an older bank. Keep the common
        // origin in each block and only save a separate word layout.
        // Ordinary render probes can still repair the preceding step.
        slot.Mode = mode;
        slot.StateExponent = z;
        slot.XWord = x >> 5;
        slot.YWord = y >> 5;
    }
    return inputs;
}

// A render warp forms both outputs from the same four limbs. Newton
// assigns separate warps to the components of the orbit and derivative.
template <ReferenceConsumer consumer, Component C, Alignment Mode, bool capture = false, class Inputs>
__device__ inline void
Convolve(const Inputs &s, Column *dest, Column *second, int column, int length)
{
    static_assert(consumer == ReferenceConsumer::FeatureFinder || C == Component::Real);
    const int lane = threadIdx.x % Warp;
    const int first = max(column - length + 1, 0);
    const int last = min(column, length - 1);
    Column a{};
    Column b{};
    Column cross{};
    constexpr bool square = C == Component::Real;
    const int end = square ? min(last, (column - 1) >> 1) : last;
    for (int i = first + lane; i <= end; i += Warp) {
        const int j = column - i;
        if constexpr (square) {
            const auto xi = s.X[i];
            const auto xj = s.X[j];
            const auto yi = s.Y[i];
            const auto yj = s.Y[j];
            Accumulate(a, xi, xj);
            Accumulate(b, yi, yj);
            if constexpr (consumer == ReferenceConsumer::Render) {
                // Enumerate both orders of xy while i < j. Each source
                // limb feeds two multiplies without another shared load.
                Accumulate(cross, xi, yj);
                Accumulate(cross, xj, yi);
            }
        } else if constexpr (C == Component::Imag) {
            Accumulate(a, s.X[i], s.Y[j]);
        } else if constexpr (C == Component::SlopeReal) {
            Accumulate(a, s.X[i], s.Dx[j]);
            Accumulate(b, s.Y[i], s.Dy[j]);
        } else {
            Accumulate(a, s.X[i], s.Dy[j]);
            Accumulate(b, s.Y[i], s.Dx[j]);
        }
    }
    // Cross products use both off-diagonal orders but never more
    // than length unsigned products before doubling. The same 24-bit
    // fields therefore suffice for all three capture reductions.
    constexpr bool compact = consumer == ReferenceConsumer::FeatureFinder || capture;
    a = SumWarp<compact>(a);
    if constexpr (C != Component::Imag)
        b = SumWarp<compact>(b);
    if constexpr (consumer == ReferenceConsumer::Render)
        cross = SumWarp<compact>(cross);
    if (lane == 0) {
        if constexpr (square) {
            a = Plus(a, a);
            b = Plus(b, b);
            const int i = column >> 1;
            if (!(column & 1) && i < length) {
                const auto x = s.X[i];
                const auto y = s.Y[i];
                Accumulate(a, x, x);
                Accumulate(b, y, y);
                if constexpr (consumer == ReferenceConsumer::Render)
                    Accumulate(cross, x, y);
            }
            if constexpr (consumer == ReferenceConsumer::Render) {
                const auto xy = s.XNegative != s.YNegative ? Minus({}, cross) : cross;
                dest[MaxColumns + column] = Plus(xy, xy);
            }
            if constexpr (Mode == Alignment::Separate) {
                dest[column] = a;
                second[column] = Minus({}, b);
            } else {
                dest[column] = Minus(a, b);
            }
        } else if constexpr (C == Component::Imag) {
            const auto xy = s.XNegative != s.YNegative ? Minus({}, a) : a;
            dest[column] = Plus(xy, xy);
        } else {
            const bool negA =
                C == Component::SlopeReal ? s.XNegative != s.DxNegative : s.XNegative != s.DyNegative;
            const bool negB =
                C == Component::SlopeReal ? s.YNegative == s.DyNegative : s.YNegative != s.DxNegative;
            Column sum = negA ? Minus({}, a) : a;
            if constexpr (Mode == Alignment::Separate) {
                const Column twice = Plus(b, b);
                second[column] = negB ? Minus({}, twice) : twice;
            } else {
                sum = negB ? Minus(sum, b) : Plus(sum, b);
            }
            dest[column] = Plus(sum, sum);
        }
    }
}

// Each pair is represented by low + 2^64 * high, high signed.
// Once the previous pair's high is included, the sole remaining
// dependency is in {-1,0,1}. Scan the exact three-entry transfer maps
// in increasing significance; two bits store each biased output.
constexpr uint32_t Identity = (1u << 2) | (2u << 4);

__device__ inline int
Apply(uint32_t transfer, int input)
{
    return int((transfer >> (2 * (input + 1))) & 3u) - 1;
}

__device__ inline uint32_t
Compose(uint32_t next, uint32_t prev)
{
    const uint32_t a = (next >> (2 * (prev & 3u))) & 3u;
    const uint32_t b = (next >> (2 * ((prev >> 2) & 3u))) & 3u;
    const uint32_t c = (next >> (2 * ((prev >> 4) & 3u))) & 3u;
    return a | (b << 2) | (c << 4);
}

template <bool skipConstant>
__device__ inline uint32_t
Prefix(uint32_t map, int count)
{
    const int lane = threadIdx.x % Warp;
    if constexpr (skipConstant) {
        // If all participating transfers ignore their inputs, each prefix
        // is its final map. In a scan of warp summaries only count lanes vote.
        const bool constant = (map & 15u) == (map >> 2);
        if (__all_sync(AllLanes, lane >= count || constant))
            return map;
    }
    for (int offset = 1; offset < count; offset *= 2) {
        const auto before = __shfl_up_sync(AllLanes, map, offset);
        if (lane >= offset)
            map = Compose(map, before);
    }
    return map;
}

__device__ inline uint32_t
Map(uint64_t value, int carry)
{
    const unsigned center = unsigned(carry + 1);
    return 21u * center - unsigned(value == 0) + (unsigned(value == UINT64_MAX) << 4);
}

struct Width {
    int First;
    int Last;
    int LastNotOnes;
};

// A warp reduces all its local extrema before touching shared memory.
// Padding the signed stream by four columns leaves room for the terminal
// sign even for doubled sums of two products and one aligned constant.
__device__ inline void
Summarize(Width &width, Width local)
{
    int first = local.First;
    int last = local.Last;
    int other = local.LastNotOnes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Use the same groups as SumWarp on pre-Ampere devices.
    for (int bit = 1; bit < Warp; bit *= 2) {
        first = min(first, __shfl_xor_sync(AllLanes, first, bit));
        last = max(last, __shfl_xor_sync(AllLanes, last, bit));
        other = max(other, __shfl_xor_sync(AllLanes, other, bit));
    }
#else
    first = __reduce_min_sync(AllLanes, first);
    last = __reduce_max_sync(AllLanes, last);
    other = __reduce_max_sync(AllLanes, other);
#endif
    if (threadIdx.x % Warp == 0) {
        atomicMin(&width.First, first);
        atomicMax(&width.Last, last);
        atomicMax(&width.LastNotOnes, other);
    }
}

struct Magnitude {
    const uint64_t *Words;
    int First;
    int Size;
    bool Negative;

    __device__ uint64_t
    Load(int i) const
    {
        if (i < First || i >= Size)
            return 0;
        const uint64_t value = Words[i];
        return !Negative ? value : (i == First ? 0ull - value : ~value);
    }

    // Low 32 bits starting at bit offset, with zero extension on both sides.
    __device__ uint32_t
    At(int offset) const
    {
        const int i = offset >> 6;
        const unsigned shift = unsigned(offset) & 63u;
        const uint64_t v = Load(i) >> shift;
        return uint32_t(shift <= 32 ? v : v | (Load(i + 1) << (64 - shift)));
    }
};

// Convolution origins and the constant can be very far apart. Overlaps
// are unchanged. Between disjoint runs retain at least a whole checkpoint
// and two guard words, then restore the removed exponent at publication.
// A nonzero upper group dominates all lower terms even after borrowing.
// If the upper group cancels, the surviving lower group has not moved.
struct WordLayout {
    int First;
    int Second;
    int Constant;
    int Count;
    int Bottom;
    int Middle;
    int Top;
    int LowerGap;
    int UpperGap;

    __device__ int
    Expand(int bits) const
    {
        // A negative low group can pull an exact power of two down
        // one bit. Equality here is therefore essential.
        const int lower = bits >= WordBits * Middle ? LowerGap : 0;
        const int upper = bits >= WordBits * Top ? UpperGap : 0;
        return WordBits * (Bottom + lower + upper);
    }
};

__device__ inline WordLayout
LayoutOf(Component component, const Snapshot &s, int c, int width, int storage)
{
    const int a = component == Component::Real        ? s.XWord + s.XWord
                  : component == Component::Imag      ? s.XWord + s.YWord
                  : component == Component::SlopeReal ? s.XWord + s.DxWord
                                                      : s.XWord + s.DyWord;
    const int b = component == Component::Real        ? s.YWord + s.YWord
                  : component == Component::Imag      ? a
                  : component == Component::SlopeReal ? s.YWord + s.DyWord
                                                      : s.YWord + s.DxWord;
    if (component == Component::SlopeImag)
        c = a;
    const int low = min(a, min(b, c));
    const int high = max(a, max(b, c));
    const int middle = max(min(a, b), min(max(a, b), c));
    const int span = width + storage + 2;
    const int gap1 = max(0, middle - low - span);
    const int gap2 = max(0, high - middle - span);
    const int mid = middle - low - gap1;
    const int top = high - low - gap1 - gap2;
    const auto position = [&](int i) { return i == low ? 0 : i == middle ? mid : top; };
    return {position(a), position(b), position(c), (width + top + 1) / 2, low, mid, top, gap1, gap2};
}

__device__ inline Column
LoadWord(const Column *source, int index, int width)
{
    return source && unsigned(index) < unsigned(width) ? source[index] : Column{};
}

template <class P, Alignment Mode, bool splitSlope, bool capture = false>
__device__ inline void
Finish(Component component,
       const Snapshot &s,
       int stream,
       Workspace &work,
       int active,
       int required,
       int origin,
       const HpSharkFloat<P> *constant,
       ConstantWindow addend,
       HpSharkFloat<P> &output,
       uint64_t *shared)
{
    constexpr int lanes = capture ? CaptureThreads : Threads;
    constexpr int warps = lanes / Warp;
    static_assert(warps <= Warp && !(warps & (warps - 1)));
    const auto *columns = work.Columns + stream * MaxColumns;
    const int t = threadIdx.x;
    const int warp = t / Warp;
    const int lane = t % Warp;
    const int productPairs = active + AlignmentWords + 2;
    int pairs = productPairs;
    WordLayout layout{};
    int shift = 0;
    uint64_t *digits = shared;
    if constexpr (Mode == Alignment::Separate) {
        const int base = addend.Base;
        layout = LayoutOf(component, s, base >> 5, 2 * productPairs, int(P::GlobalNumUint32));
        pairs = layout.Count;
        digits = work.Extended + int(component) * MaxPairs;
        shift = (base & 31) + WordBits * layout.Constant;
    } else {
        shift = addend.Shift(origin);
    }
    // Warp exchange always uses the same block-owned shared slots,
    // even when the exact digits need a longer global stream.
    auto *highs = reinterpret_cast<int64_t *>(shared + productPairs);
    auto *maps = reinterpret_cast<uint32_t *>(highs + warps);
    static_assert(!splitSlope || P::EnableFeatureFinder);
    // The capture producer and derivative kernel both consume the exact
    // normalized result. Carry tile summaries in registers on these paths.
    // Regular render publication retains its original shared-memory scan.
    constexpr bool registers = P::EnableFeatureFinder || capture;
    __shared__ Width width;
    __shared__ int64_t renderHigh;
    __shared__ int renderBit;
    if (t == 0) {
        width = {pairs, 0, 0};
        if constexpr (!registers) {
            renderHigh = 0;
            renderBit = 0;
        }
    }
    if constexpr (!registers)
        __syncthreads();
    Width local{pairs, 0, 0};
    int64_t incomingHigh = 0;
    int incomingBit = 0;
    for (int start = 0; start < pairs; start += lanes) {
        const int i = start + t;
        Column even{};
        Column odd{};
        if constexpr (Mode == Alignment::Separate) {
            const Column *other =
                component == Component::Imag ? nullptr : work.Second + stream * MaxColumns;
            const auto term = [&](int word) {
                return Plus(LoadWord(columns, word - layout.First, 2 * productPairs),
                            LoadWord(other, word - layout.Second, 2 * productPairs));
            };
            even = term(2 * i);
            odd = term(2 * i + 1);
        } else if (i < productPairs) {
            even = columns[2 * i];
            odd = columns[2 * i + 1];
            if constexpr (splitSlope) {
                // Staged Newton produces the two signed terms of each
                // derivative independently, even at a common origin.
                if (component == Component::SlopeReal || component == Component::SlopeImag) {
                    const auto *other = work.Second + stream * MaxColumns;
                    even = Plus(even, other[2 * i]);
                    odd = Plus(odd, other[2 * i + 1]);
                }
            }
        }
        if (i < pairs && constant) {
            const Column c{Aligned(*constant, 2 * i, active, shift),
                           Aligned(*constant, 2 * i + 1, active, shift),
                           0};
            even = addend.Negative ? Minus(even, c) : Plus(even, c);
        }
        const uint64_t middle = uint64_t(even.Middle) + odd.Low;
        const uint64_t low = (middle << 32) | even.Low;
        const int64_t high =
            int64_t(odd.High) * (int64_t(1) << 32) + odd.Middle + even.High + int64_t(middle >> 32);
        int64_t previous = __shfl_up_sync(AllLanes, high, 1);
        if (lane == Warp - 1)
            highs[warp] = high;
        // Publish the high words. Each warp has finished reading the
        // previous tile's maps before any thread can overwrite them.
        __syncthreads();
        if (lane == 0)
            previous = warp ? highs[warp - 1] : (registers ? incomingHigh : renderHigh);
        const int bit = registers ? incomingBit : renderBit;
        if constexpr (registers) {
            if (t == 0)
                incomingHigh = highs[warps - 1];
        }
        const uint64_t adjusted = low + uint64_t(previous);
        const int carry = int(adjusted < low) - int(previous < 0);
        const uint32_t prefix = Prefix<registers>(Map(adjusted, carry), Warp);
        const uint32_t earlier = __shfl_up_sync(AllLanes, prefix, 1);
        if (lane == Warp - 1)
            maps[warp] = prefix;
        // Publish the warp transfers and finish all reads of highs.
        __syncthreads();
        int before;
        if constexpr (registers) {
            // Every warp scans the same eight transfers, avoiding a shared
            // writeback and a separate barrier for the next tile's carry.
            const uint32_t map = Prefix<registers>(lane < warps ? maps[lane] : Identity, warps);
            const uint32_t prior = __shfl_sync(AllLanes, map, (warp + warps - 1) % warps);
            const uint32_t total = __shfl_sync(AllLanes, map, warps - 1);
            before = warp ? Apply(prior, bit) : bit;
            incomingBit = Apply(total, bit);
        } else {
            // Warp zero computes the block prefix once for all render warps.
            if (warp == 0) {
                const uint32_t map = Prefix<registers>(lane < warps ? maps[lane] : Identity, warps);
                if (lane < warps)
                    maps[lane] = map;
            }
            __syncthreads();
            before = warp ? Apply(maps[warp - 1], bit) : bit;
        }
        const int extra = lane ? Apply(earlier, before) : before;
        const uint64_t digit = adjusted + uint64_t(extra);
        if (i < pairs)
            digits[i] = digit;
        if constexpr (registers) {
            // Each lane visits increasing indices. Padded lanes leave
            // their extrema unchanged, including on the final short tile.
            if (i < pairs && digit) {
                local.First = min(local.First, i);
                local.Last = i + 1;
            }
            if (i < pairs && digit != UINT64_MAX)
                local.LastNotOnes = i + 1;
        } else {
            Summarize(width,
                      {i < pairs && digit ? i : pairs,
                       i < pairs && digit ? i + 1 : 0,
                       i < pairs && ~digit ? i + 1 : 0});
            if (t == lanes - 1) {
                renderHigh = high;
                renderBit = Apply(prefix, before);
            }
            __syncthreads(); // Publish the carry and extrema before another tile or normalization.
        }
    }
    if constexpr (registers) {
        Summarize(width, local);
        __syncthreads(); // Publish all digits and the final extrema to normalization.
    }

    const bool negative = (digits[pairs - 1] >> 63) != 0;
    const int height = negative ? max(width.First + 1, width.LastNotOnes) : width.Last;
    const Magnitude mag{digits, width.First, height, negative};
    const int bits = height == 0 ? 0 : 64 * height - __clzll(mag.Load(height - 1));
    constexpr int storage = P::GlobalNumUint32;
    const int offset = bits - storage * WordBits;
    if (t == 0) {
        if constexpr (Mode == Alignment::Separate)
            origin = layout.Expand(bits);
        output.Exponent = height ? origin + offset : ZeroExponent;
        output.SetNegative(negative);
    }
    for (int i = storage - required + t; i < storage; i += lanes)
        output.Digits[i] = mag.At(offset + i * WordBits);

    if constexpr (!capture && !P::EnableFeatureFinder && HpSharkReferenceResults<P>::PublishesBinary64) {
        // A partial step normally omits storage-required low digits.
        // Complete just the ambiguous components from the same immutable
        // signed magnitude. The next probe then sees the same suffix as a
        // full checkpoint, without reading stale digits or adding a barrier.
        // Warp one writes a region disjoint from the active stores above.
        if (warp == 1 && required < storage &&
            HpSharkReferenceResults<P>::NeedsPublicationTail(mag.At(bits - 2 * WordBits))) {
            for (int i = lane; i < storage - required; i += Warp)
                output.Digits[i] = mag.At(offset + i * WordBits);
        }
    }
}

// Each warp owns one column in both streams, including the padding.
// The imaginary stream immediately follows the real stream in each bank.
template <Alignment Mode, bool capture>
__device__ inline void
FormColumns(Workspace &work, const InputPair &s, int active, int firstStream)
{
    const int length = active + AlignmentWords;
    constexpr int lanes = capture ? CaptureThreads : Threads;
    const int span = ColumnCount(active);
    const int rank = (blockIdx.x * blockDim.x + threadIdx.x) / Warp;
    auto *target = work.Columns + firstStream * MaxColumns;
    auto *second = work.Second + firstStream * MaxColumns;
    for (int i = rank; i < span; i += (lanes / Warp) * int(gridDim.x))
        Convolve<ReferenceConsumer::Render, Component::Real, Mode, capture>(
            s, target, second, RenderColumn(i, span), length);
}

// Every input used below is immutable after the product barrier. Only one
// block writes each component, including the final full-width checkpoint.
template <class P, Alignment Mode, bool splitSlope>
__device__ inline void
FinishComponents(
    Endpoint<P> &state, Workspace &work, const Snapshot &s, int active, int required, uint64_t *shared)
{
    if (blockIdx.x < FeatureFinderComponents) {
        const auto component = Component(blockIdx.x);
        auto *output = blockIdx.x == 0 ? &state.ZReal : &state.ZImag;
        const auto *constant = blockIdx.x == 0 ? &state.CReal : &state.CImag;
        int origin = 2 * s.StateExponent;
        if (blockIdx.x >= 2) {
            output = blockIdx.x == 2 ? &state.DzdcReal : &state.DzdcImag;
            constant = blockIdx.x == 2 ? &state.One : nullptr;
            origin = s.StateExponent + s.SlopeExponent;
        }
        Finish<P, Mode, splitSlope>(
            component,
            s,
            int(blockIdx.x),
            work,
            active,
            required,
            origin,
            constant,
            constant ? ConstantWindow::From(*constant, active) : ConstantWindow{},
            *output,
            shared);
    }
}

// The default Newton kernel assigns one warp to each of the four
// components of a column. Only Newton uses striped column ownership.
template <class P, Alignment Mode>
__device__ inline void
Step(cooperative_groups::grid_group &grid,
     Endpoint<P> &state,
     Workspace &work,
     Snapshot &s,
     int active,
     int required,
     uint64_t *shared)
{
    const int length = active + AlignmentWords;
    const int warp = threadIdx.x / Warp;
    const int channel = warp % FeatureFinderComponents;
    const auto stripe = Stripe<FeatureFinderComponents>(blockIdx.x, gridDim.x, warp);
    auto *target = work.Columns + channel * MaxColumns;
    auto *second = work.Second + channel * MaxColumns;
    for (int column = stripe.First; column < ColumnCount(active); column += stripe.Step) {
        if (channel == 0)
            Convolve<ReferenceConsumer::FeatureFinder, Component::Real, Mode>(
                s, target, second, column, length);
        else if (channel == 1)
            Convolve<ReferenceConsumer::FeatureFinder, Component::Imag, Mode>(
                s, target, second, column, length);
        else if (channel == 2)
            Convolve<ReferenceConsumer::FeatureFinder, Component::SlopeReal, Mode>(
                s, target, second, column, length);
        else
            Convolve<ReferenceConsumer::FeatureFinder, Component::SlopeImag, Mode>(
                s, target, second, column, length);
    }
    grid.sync();
    FinishComponents<P, Mode, false>(state, work, s, active, required, shared);
    grid.sync();
}

// A separated step still consumes one cooperative convolution and one
// carry stage. It always computes every column. No transform tables or
// second launch are involved, even for arbitrarily distant constants.
template <class P>
__device__ __noinline__ void
SeparateStep(cooperative_groups::grid_group &grid,
             Endpoint<P> &state,
             Workspace &work,
             Snapshot &s,
             int active,
             int required,
             uint64_t *shared)
{
    Step<P, Alignment::Separate>(grid, state, work, s, active, required, shared);
}

template <class P>
__device__ inline void
CompleteStep(cooperative_groups::grid_group &grid,
             Endpoint<P> &state,
             Workspace &work,
             Snapshot &s,
             int active,
             int required,
             uint64_t *shared)
{
    if (s.Mode == Alignment::Separate)
        SeparateStep<P>(grid, state, work, s, active, required, shared);
    else
        Step<P, Alignment::Common>(grid, state, work, s, active, required, shared);
}

// Reserve exchange slots for each warp in addition to the digit pairs.
__host__ inline size_t
SharedBytes(int active, int warps)
{
    return (active + AlignmentWords + 2 + warps) * sizeof(uint64_t) + warps * sizeof(uint32_t);
}

} // namespace HpShark::DirectConvolution
