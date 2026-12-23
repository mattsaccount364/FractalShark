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
    // A sum of 32 16-bit fields fits in one register. The top limb
    // never overflows under the signed column bound above.
    const uint32_t low = __reduce_add_sync(AllLanes, value.Low & 65535u);
    const uint32_t mid = __reduce_add_sync(AllLanes, value.Low >> 16) + (low >> 16);
    const uint32_t hi = __reduce_add_sync(AllLanes, value.Middle & 65535u) + (mid >> 16);
    const uint32_t top = __reduce_add_sync(AllLanes, value.Middle >> 16) + (hi >> 16);
    const int32_t carry = __reduce_add_sync(AllLanes, value.High) + int32_t(top >> 16);
    return {(low & 65535u) | (mid << 16), (hi & 65535u) | (top << 16), carry};
#endif
}

// Two snapshots retain the input to the last step for exact republication
// if the next periodicity probe terminates in the middle of a chunk.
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
    // Only a step with separate exponents uses these global slots.
    // Keep its worst-case temporary storage out of the occupancy budget.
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

// Legacy and Newton capture each active operand globally. In separate mode
// only the residual shift is applied. LayoutOf uses the saved word index.
template <class P, class State>
__device__ inline void
Capture(State &state, Snapshot &slot, int active)
{
    const int t = blockDim.x * blockIdx.x + threadIdx.x;
    const int length = active + AlignmentWords;
    if (t >= length)
        return;
    const int ignored = int(P::GlobalNumUint32) - active;
    const int z = Common(state.ZReal, state.ZImag, ignored);
    const int xShift = Displacement(state.ZReal, z, active);
    const int yShift = Displacement(state.ZImag, z, active);
    bool fits = max(xShift, yShift) <= AlignmentWords * WordBits &&
                FitsConstant(state.CReal, 2 * z, active, length) &&
                FitsConstant(state.CImag, 2 * z, active, length);
    if constexpr (P::EnableNewtonRaphson) {
        const int d = Common(state.DzdcReal, state.DzdcImag, ignored);
        const int dxShift = Displacement(state.DzdcReal, d, active);
        const int dyShift = Displacement(state.DzdcImag, d, active);
        fits = fits && max(dxShift, dyShift) <= AlignmentWords * WordBits &&
               FitsConstant(state.One, z + d, active, length);
        const int dx = ActiveBase(state.DzdcReal, active);
        const int dy = ActiveBase(state.DzdcImag, active);
        slot.Dx[t] = Aligned(state.DzdcReal, t, active, fits ? dxShift : dx & 31);
        slot.Dy[t] = Aligned(state.DzdcImag, t, active, fits ? dyShift : dy & 31);
        if (t == 0) {
            slot.SlopeExponent = d;
            slot.DxWord = dx >> 5;
            slot.DyWord = dy >> 5;
            slot.DxNegative = state.DzdcReal.GetNegative();
            slot.DyNegative = state.DzdcImag.GetNegative();
        }
    }
    const int x = ActiveBase(state.ZReal, active);
    const int y = ActiveBase(state.ZImag, active);
    slot.X[t] = Aligned(state.ZReal, t, active, fits ? xShift : x & 31);
    slot.Y[t] = Aligned(state.ZImag, t, active, fits ? yShift : y & 31);
    if (t == 0) {
        slot.Mode = fits ? Alignment::Common : Alignment::Separate;
        slot.StateExponent = z;
        slot.XWord = x >> 5;
        slot.YWord = y >> 5;
        slot.XNegative = state.ZReal.GetNegative();
        slot.YNegative = state.ZImag.GetNegative();
    }
}

struct RenderInputs {
    const uint32_t *X;
    const uint32_t *Y;
    bool XNegative;
    bool YNegative;
    Alignment Mode;
};

// Each block derives its own alignment from the same immutable old Z. No
// block reads another block's capture before the column barrier. The two
// contiguous spans occupy 8 * (active + AlignmentWords) bytes, less than
// the carry scratch reused after that barrier. Both increasing i and
// decreasing j visit consecutive 32-bit banks within each warp.
template <class P>
__device__ inline RenderInputs
StageInputs(const Endpoint<P> &state,
            Snapshot &slot,
            int active,
            uint64_t *shared,
            ConstantWindow real,
            ConstantWindow imag)
{
    const int length = active + AlignmentWords;
    const int z = Common(state.ZReal, state.ZImag, int(P::GlobalNumUint32) - active);
    const int xShift = Displacement(state.ZReal, z, active);
    const int yShift = Displacement(state.ZImag, z, active);
    const bool fits = max(xShift, yShift) <= AlignmentWords * WordBits &&
                      FitsShift(real.Shift(2 * z), active, length) &&
                      FitsShift(imag.Shift(2 * z), active, length);
    const int x = ActiveBase(state.ZReal, active);
    const int y = ActiveBase(state.ZImag, active);
    const auto mode = fits ? Alignment::Common : Alignment::Separate;
    auto *xs = reinterpret_cast<uint32_t *>(shared);
    auto *ys = xs + length;
    for (int i = threadIdx.x; i < length; i += Threads) {
        xs[i] = Aligned(state.ZReal, i, active, fits ? xShift : x & 31);
        ys[i] = Aligned(state.ZImag, i, active, fits ? yShift : y & 31);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Only the origin and layout survive the convolution. The saved
        // columns already include the signs of the component products.
        slot.Mode = mode;
        slot.StateExponent = z;
        slot.XWord = x >> 5;
        slot.YWord = y >> 5;
    }
    return {xs, ys, state.ZReal.GetNegative(), state.ZImag.GetNegative(), mode};
}

// One warp owns a column, with no atomics on the product stream. A paired
// render warp also owns the corresponding imaginary column.
template <Component C, Alignment Mode, bool paired, class Inputs>
__device__ inline void
Convolve(const Inputs &s, Column *dest, Column *second, int column, int length)
{
    static_assert(!paired || C == Component::Real);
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
            if constexpr (paired) {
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
    a = SumWarp(a);
    if constexpr (C != Component::Imag)
        b = SumWarp(b);
    if constexpr (paired)
        cross = SumWarp(cross);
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
                if constexpr (paired)
                    Accumulate(cross, x, y);
            }
            if constexpr (paired) {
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

__device__ inline uint32_t
Prefix(uint32_t map, int count)
{
    for (int offset = 1; offset < count; offset *= 2) {
        const auto before = __shfl_up_sync(AllLanes, map, offset);
        if (threadIdx.x % Warp >= offset)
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
Summarize(Width &width, int index, uint64_t value, int count)
{
    int first = index < count && value ? index : count;
    int last = index < count && value ? index + 1 : 0;
    int other = index < count && ~value ? index + 1 : 0;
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

template <class P, Alignment Mode>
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
    auto *maps = reinterpret_cast<uint32_t *>(highs + Warps);
    __shared__ Width width;
    __shared__ int64_t incomingHigh;
    __shared__ int incomingBit;
    if (t == 0) {
        width = {pairs, 0, 0};
        incomingHigh = 0;
        incomingBit = 0;
    }
    __syncthreads();
    for (int start = 0; start < pairs; start += Threads) {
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
        __syncthreads();
        if (lane == 0)
            previous = warp ? highs[warp - 1] : incomingHigh;
        const int bit = incomingBit;
        const uint64_t adjusted = low + uint64_t(previous);
        const int carry = int(adjusted < low) - int(previous < 0);
        const uint32_t prefix = Prefix(Map(adjusted, carry), Warp);
        const uint32_t earlier = __shfl_up_sync(AllLanes, prefix, 1);
        if (lane == Warp - 1)
            maps[warp] = prefix;
        __syncthreads();
        if (warp == 0) {
            const uint32_t map = Prefix(lane < Warps ? maps[lane] : Identity, Warps);
            if (lane < Warps)
                maps[lane] = map;
        }
        __syncthreads();
        const int before = warp ? Apply(maps[warp - 1], bit) : bit;
        const int extra = lane ? Apply(earlier, before) : before;
        const uint64_t digit = adjusted + uint64_t(extra);
        if (i < pairs)
            digits[i] = digit;
        Summarize(width, i, digit, pairs);
        if (t == Threads - 1) {
            incomingHigh = high;
            incomingBit = Apply(prefix, before);
        }
        __syncthreads();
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
    for (int i = storage - required + t; i < storage; i += Threads)
        output.Digits[i] = mag.At(offset + i * WordBits);

    if constexpr (!P::EnableNewtonRaphson && HpSharkReferenceResults<P>::PublishesBinary64) {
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

// One warp per column for paired rendering, two for independent real and
// imaginary products, four for Newton. Every layout writes the padding too.
template <int channels, Alignment Mode, class Inputs>
__device__ inline void
FormColumns(Workspace &work, const Inputs &s, int active, int firstStream)
{
    const int length = active + AlignmentWords;
    const int span = 2 * length + 4;
    const int rank = (blockIdx.x * blockDim.x + threadIdx.x) / Warp;
    for (int i = rank; i < span * channels; i += Warps * int(gridDim.x)) {
        const int channel = i % channels;
        const int index = i / channels;
        // Alternate between the low and high ends of the padded stream.
        const int column = index & 1 ? (span - 1 - index / 2) : index / 2;
        auto *target = work.Columns + (firstStream + channel) * MaxColumns;
        auto *second = work.Second + (firstStream + channel) * MaxColumns;
        if (channel == 0)
            Convolve<Component::Real, Mode, channels == 1>(s, target, second, column, length);
        else if (channel == 1)
            Convolve<Component::Imag, Mode, false>(s, target, second, column, length);
        else if constexpr (channels == 4) {
            if (channel == 2)
                Convolve<Component::SlopeReal, Mode, false>(s, target, second, column, length);
            else
                Convolve<Component::SlopeImag, Mode, false>(s, target, second, column, length);
        }
    }
}

// The legacy and Newton loops capture globally before entering this step.
template <class P, Alignment Mode, class State>
__device__ inline void
Step(cooperative_groups::grid_group &grid,
     State &state,
     Workspace &work,
     Snapshot &s,
     int active,
     int required,
     uint64_t *shared)
{
    constexpr int channels = P::EnableNewtonRaphson ? 4 : 2;
    FormColumns<channels, Mode>(work, s, active, 0);
    grid.sync();
    if (blockIdx.x < channels) {
        const auto component = Component(blockIdx.x);
        auto *output = blockIdx.x == 0 ? &state.ZReal : &state.ZImag;
        const auto *constant = blockIdx.x == 0 ? &state.CReal : &state.CImag;
        int origin = 2 * s.StateExponent;
        if constexpr (P::EnableNewtonRaphson) {
            if (blockIdx.x >= 2) {
                output = blockIdx.x == 2 ? &state.DzdcReal : &state.DzdcImag;
                constant = blockIdx.x == 2 ? &state.One : nullptr;
                origin = s.StateExponent + s.SlopeExponent;
            }
        }
        Finish<P, Mode>(component,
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
    grid.sync();
}

// A separated step still consumes one cooperative convolution and one
// carry stage. It always computes every column. No transform tables or
// second launch are involved, even for arbitrarily distant constants.
template <class P, class State>
__device__ __noinline__ void
SeparateStep(cooperative_groups::grid_group &grid,
             State &state,
             Workspace &work,
             Snapshot &s,
             int active,
             int required,
             uint64_t *shared)
{
    Step<P, Alignment::Separate>(grid, state, work, s, active, required, shared);
}

template <class P, class State>
__device__ inline void
CompleteStep(cooperative_groups::grid_group &grid,
             State &state,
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
SharedBytes(int active)
{
    return (active + AlignmentWords + 2 + Warps) * sizeof(uint64_t) + Warps * sizeof(uint32_t);
}

} // namespace HpShark::DirectConvolution
