#include "RefOrbitInterpolationProducts.h"

#include "RefOrbitArithmetic_cu.h"
#include "RefOrbitDevice.h"

#include <algorithm>
#include <bit>
#include <cooperative_groups.h>
#include <cstring>
#include <vector>

namespace HpShark::NTT {
namespace {

// B16 always fits the existing root/scale table. Use B20 only when
// both padded magnitudes fit a transform exactly half as long and at
// most 2^19 digits. Even the conservative centered-lift bound of the
// fused product then applies. See ReturnMapProducts.allowed/full_product.
constexpr unsigned BaseBits = 16;
constexpr unsigned WideBits = 20;
constexpr unsigned MaxStages = 25;
constexpr unsigned MaxWideStages = 19;

template <unsigned bits>
__host__ __device__ constexpr unsigned
Digits(unsigned limbs)
{
    return (64u * limbs + bits - 1) / bits;
}

// At most N * 20/64 output limbs in either plane. Every transform
// has at least 2^11 entries, so the division is exact.
constexpr unsigned
ProductSlots(unsigned capacity)
{
    return 2u * (capacity / 64) * WideBits;
}

constexpr unsigned LocalStages = 10;
constexpr unsigned Tile = 1u << LocalStages;
constexpr unsigned Lanes = Tile / 2;
// Keep at least one warp's worth of adjacent columns in the strip.
constexpr unsigned StripStages = LocalStages - 5;
constexpr unsigned MinInputLimbs = Tile * BaseBits / 64;
static_assert(GMP_NUMB_BITS == 64 && GMP_NAIL_BITS == 0);
static_assert(sizeof(mp_limb_t) == sizeof(uint64_t));

// Precompute the powers of one primitive root in Montgomery form.
// Each shorter transform uses a power-of-two stride into this table.
// The inverse uses the negated index. No root table is copied from the CPU.
__global__ void
InterpolationRoots(uint64_t *powers, unsigned stages)
{
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t power = MontgomeryR;
    uint64_t base = 7 * MontgomeryR; // Field.generator in the Goldilocks proof
    for (uint64_t exponent = uint64_t(k) * (PHI >> stages); exponent; exponent >>= 1) {
        if (exponent & 1)
            power = MontgomeryProduct(power, base);
        base = MontgomeryProduct(base, base);
    }
    powers[k] = power;
}

template <unsigned bits>
__device__ __forceinline__ uint64_t
LoadDigit(const uint64_t *data, unsigned size, unsigned index, uint64_t scale)
{
    const unsigned limb = index * bits / 64;
    if (limb >= size)
        return 0;
    const unsigned shift = index * bits % 64;
    auto digit = data[limb] >> shift;
    if constexpr (bits == WideBits) {
        // The next limb belongs to the same operand only before the
        // final partial digit. Never pull padding from the other input.
        if (shift > 64 - bits && limb + 1 < size)
            digit |= data[limb + 1] << (64 - shift);
    }
    digit &= (1u << bits) - 1;
    // scale = s R^2. One Montgomery operation gives s R times the
    // ordinary digit. The same normalization as the fused orbit kernels
    // cancels the unscaled inverse after the pointwise multiplication.
    return MontgomeryProduct(digit, scale);
}

__device__ __forceinline__ void
ForwardPair(uint64_t &x, uint64_t &y, uint64_t w)
{
    const auto difference = SubP(x, y);
    x = AddP(x, y);
    y = MontgomeryProduct(difference, w);
}

__device__ __forceinline__ void
InversePair(uint64_t &x, uint64_t &y, uint64_t w)
{
    const auto other = MontgomeryProduct(y, w);
    y = SubP(x, other);
    x = AddP(x, other);
}

__device__ __forceinline__ unsigned
PhysicalOffset(unsigned local, unsigned columnBits, unsigned rowShift)
{
    return ((local >> columnBits) << rowShift) + (local & ((1u << columnBits) - 1));
}

// A tile selects 2^rounds rows and a contiguous slice of each row.
// Reinflate only the row stride when addressing global memory or the
// twiddle table. Every butterfly in this strip stays in the block.
// Forward DIF visits spans top, ..., top-rounds+1. Inverse DIT visits
// the same spans in reverse. Matching permutations cancel at the center.
template <bool inverse, unsigned packBits>
__global__ void
InterpolationStrip(uint64_t *work,
                   const uint64_t *powers,
                   unsigned capacity,
                   unsigned top,
                   unsigned rounds,
                   const uint64_t *input,
                   unsigned leftSize,
                   unsigned rightSize,
                   uint64_t scale)
{
    extern __shared__ uint64_t tile[];
    const auto block = cooperative_groups::this_thread_block();
    const unsigned lane = block.thread_rank();
    const unsigned columnBits = LocalStages - rounds;
    const unsigned rowShift = top - rounds;
    const unsigned tileBits = top - LocalStages;
    const unsigned column = (blockIdx.x & ((1u << tileBits) - 1)) << columnBits;
    const unsigned start = ((blockIdx.x >> tileBits) << top) + column;
    const unsigned a = start + PhysicalOffset(lane, columnBits, rowShift);
    const unsigned b = start + PhysicalOffset(lane + Lanes, columnBits, rowShift);
    work += blockIdx.y * capacity;
    if constexpr (packBits != 0) {
        const auto *digits = blockIdx.y ? input + leftSize : input;
        const unsigned size = blockIdx.y ? rightSize : leftSize;
        tile[lane] = LoadDigit<packBits>(digits, size, a, scale);
        tile[lane + Lanes] = LoadDigit<packBits>(digits, size, b, scale);
    } else {
        tile[lane] = work[a];
        tile[lane + Lanes] = work[b];
    }
    block.sync();
    for (unsigned step = 0; step < rounds; ++step) {
        const unsigned depth = inverse ? rounds - 1 - step : step;
        const unsigned half = Lanes >> depth;
        const unsigned pos = lane & (half - 1);
        const unsigned index = 2 * lane - pos;
        const unsigned phase =
            (column + PhysicalOffset(pos, columnBits, rowShift)) * (capacity >> (top - depth));
        if constexpr (inverse)
            InversePair(tile[index], tile[index + half], powers[(0u - phase) & (capacity - 1)]);
        else
            ForwardPair(tile[index], tile[index + half], powers[phase]);
        block.sync();
    }
    work[a] = tile[lane];
    work[b] = tile[lane + Lanes];
}

// Local DIF of both inputs, multiply in their common bit-reversed
// order, then local DIT. The full spectrum never goes back to memory.
__global__ void
InterpolationCenter(uint64_t *work, const uint64_t *powers, unsigned capacity)
{
    extern __shared__ uint64_t tile[];
    const auto block = cooperative_groups::this_thread_block();
    constexpr unsigned warpLanes = 32;
    const auto warp = cooperative_groups::tiled_partition<warpLanes>(block);
    const unsigned lane = block.thread_rank();
    auto *other = tile + Tile;
    work += blockIdx.x * Tile;
    tile[lane] = work[lane];
    tile[lane + Lanes] = work[lane + Lanes];
    other[lane] = work[capacity + lane];
    other[lane + Lanes] = work[capacity + lane + Lanes];
    block.sync();
#pragma unroll
    for (unsigned stage = LocalStages; stage > 1; --stage) {
        const unsigned half = 1u << (stage - 1);
        const unsigned pos = lane & (half - 1);
        const unsigned index = 2 * lane - pos;
        const auto w = powers[pos * (capacity >> stage)];
        ForwardPair(tile[index], tile[index + half], w);
        ForwardPair(other[index], other[index + half], w);
        // Each warp owns a 64-word interval at half widths 32..1.
        // Only the stages with wider pairs cross that boundary.
        // See ReturnMapProducts.pair_unique and warp_pair.
        if (half <= warpLanes)
            warp.sync();
        else
            block.sync();
    }
    // One lane owns both words of the unit-twiddle butterflies.
    // Fuse the last DIF, pointwise product and first DIT in registers.
    const unsigned i = 2 * lane;
    const auto x = MontgomeryProduct(AddP(tile[i], tile[i + 1]), AddP(other[i], other[i + 1]));
    const auto y = MontgomeryProduct(SubP(tile[i], tile[i + 1]), SubP(other[i], other[i + 1]));
    tile[i] = AddP(x, y);
    tile[i + 1] = SubP(x, y);
    warp.sync();
#pragma unroll
    for (unsigned stage = 2; stage <= LocalStages; ++stage) {
        const unsigned half = 1u << (stage - 1);
        const unsigned pos = lane & (half - 1);
        const unsigned index = 2 * lane - pos;
        const auto w = powers[(0u - pos * (capacity >> stage)) & (capacity - 1)];
        InversePair(tile[index], tile[index + half], w);
        // The next inverse stage has twice the present half width.
        if (half < warpLanes)
            warp.sync();
        else
            block.sync();
    }
    work[lane] = tile[lane];
    work[lane + Lanes] = tile[lane + Lanes];
}

// Each group is independent. Keep the low word and outgoing carry
// in separate planes for the shifted addition in the next kernel.
template <unsigned bits>
__global__ void
SplitInterpolationProduct(const uint64_t *coeff, uint64_t *output, unsigned limbs)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= limbs)
        return;
    // Group the coefficients whose lowest bit belongs to this limb.
    // B16 always starts at bit zero. B20 starts at 0, 4, 8, 12 or 16
    // and has three coefficients except in the aligned case. Splitting
    // a group needs at most 60 bits per addition (digit_carry20).
    constexpr uint64_t mask = (1u << bits) - 1;
    const unsigned first = Digits<bits>(i);
    const unsigned offset = first * bits - 64u * i;
    coeff += first;
    const auto a = coeff[0];
    const auto b = coeff[1] + (a >> bits);
    const auto c = coeff[2] + (b >> bits);
    const auto bottom = (a & mask) | ((b & mask) << bits);
    if (offset == 0) {
        const auto d = coeff[3] + (c >> bits);
        output[i] = bottom | ((c & mask) << (2 * bits)) | (d << (3 * bits));
        output[limbs + i] = d >> (64 - 3 * bits);
    } else {
        output[i] = (bottom | (c << (2 * bits))) << offset;
        output[limbs + i] = c >> (64 - 2 * bits - offset);
    }
}

__device__ __forceinline__ uint64_t
InterpolationColumn(const uint64_t *low, const uint64_t *high, unsigned limbs, unsigned i)
{
    // Include the overflow sentinel and let inactive lanes finish
    // every collective without accessing padding.
    return (i < limbs ? low[i] : 0) + (i && i <= limbs ? high[i - 1] : 0);
}

// An all-ones preliminary sum transmits the incoming carry unchanged.
// Mark every lane whose predecessor decides the carry independently,
// including a synthetic zero carry at the origin. Each output uses the
// nearest mark to its left, inclusive (ReturnMapProducts.ballot_owner).
__global__ void
FinalizeInterpolationProduct(
    const uint64_t *low, const uint64_t *high, uint64_t *out, unsigned limbs, unsigned cut)
{
    constexpr unsigned warpLanes = 32;
    constexpr auto propagate = ~uint64_t{0};
    const auto warp =
        cooperative_groups::tiled_partition<warpLanes>(cooperative_groups::this_thread_block());
    const unsigned lane = warp.thread_rank();
    const unsigned bit = 1u << lane;
    const unsigned before = bit - 1;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto previous = i ? InterpolationColumn(low, high, limbs, i - 1) : 0;
    const unsigned marks = warp.ballot(i <= limbs && previous != propagate);
    if (!marks)
        return;
    const unsigned generated = warp.ballot(i && i <= limbs && previous < low[i - 1]);
    const auto sum = InterpolationColumn(low, high, limbs, i);
    const auto owners = marks & (before | bit);
    if (owners && i >= cut && i <= limbs)
        out[i - cut] = sum + ((generated >> (warpLanes - 1 - __clz(owners))) & 1u);

    // Only the warp containing the start of a run may carry it into
    // subsequent intervals. Write 32 words per round, through the first
    // decisive word. Later warps skip that prefix, even across blocks.
    // All lookups read immutable inputs (ReturnMapProducts.ballot_tail).
    if (!warp.shfl(unsigned(i < limbs && sum == propagate), warpLanes - 1))
        return;
    const auto carry = (generated >> (warpLanes - 1 - __clz(marks))) & 1u;
    for (;;) {
        i += warpLanes;
        const auto value = InterpolationColumn(low, high, limbs, i);
        const unsigned ends = warp.ballot(i >= limbs || value != propagate);
        if (!(ends & before) && i >= cut && i <= limbs)
            out[i - cut] = value + carry;
        if (ends)
            return;
    }
}

} // namespace

class InterpolationProducts::Storage {
public:
    explicit Storage(unsigned capacity) : m_Capacity(capacity), m_Output(ProductSlots(capacity) / 2 + 1)
    {
        // Two transform buffers, one root table, and a staging area
        // shared between the inputs and the two packed output streams.
        const size_t bytes = (size_t(capacity) * 3 + ProductSlots(capacity)) * sizeof(uint64_t);
        uint64_t *buffer{};
        const auto status = cudaMalloc(&buffer, bytes);
        if (status == cudaErrorMemoryAllocation) {
            // The recurrence already owns the essential allocations.
            // This extra workspace is optional. Keep using MPIR under pressure.
            const auto pending = cudaGetLastError();
            if (pending != cudaErrorMemoryAllocation)
                RefOrbitArithmetic::CheckCuda(pending, "cudaMalloc(interpolation workspace)");
            return;
        }
        RefOrbitArithmetic::CheckCuda(status, "cudaMalloc(interpolation workspace)");
        m_Buffer.reset(buffer);
        RefOrbitArithmetic::CheckCuda(cudaStreamCreateWithFlags(&m_Stream, cudaStreamNonBlocking),
                                      "cudaStreamCreateWithFlags(interpolation)");
    }

    ~Storage()
    {
        if (m_Stream) {
            const auto result = cudaStreamDestroy(m_Stream);
            if (result != cudaSuccess)
                LogCudaError("cudaStreamDestroy(interpolation)",
                             static_cast<uint32_t>(result),
                             __FILE__,
                             __LINE__);
        }
    }

    unsigned
    Capacity() const
    {
        return m_Capacity;
    }
    bool
    Available() const
    {
        return m_Buffer != nullptr;
    }

    template <unsigned bits>
    const mp_limb_t *
    Convolve(mp_srcptr left, unsigned u, mp_srcptr right, unsigned v, unsigned stages, unsigned cut)
    {
        const unsigned limbs = u + v;
        const unsigned length = 1u << stages;
        auto *work = m_Buffer.get();
        auto *powers = work + 2 * m_Capacity;
        auto *staging = powers + m_Capacity;
        if (!m_Ready) {
            InterpolationRoots<<<m_Capacity / Lanes, Lanes, 0, m_Stream>>>(powers,
                                                                           std::countr_zero(m_Capacity));
            RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "InterpolationRoots");
            m_Ready = true;
        }
        RefOrbitArithmetic::CheckCuda(
            cudaMemcpyAsync(staging, left, u * sizeof(mp_limb_t), cudaMemcpyHostToDevice, m_Stream),
            "copy first interpolation factor");
        RefOrbitArithmetic::CheckCuda(
            cudaMemcpyAsync(staging + u, right, v * sizeof(mp_limb_t), cudaMemcpyHostToDevice, m_Stream),
            "copy second interpolation factor");

        // Keep complete strips at the outside. The innermost strip may
        // contain fewer stages. Every kernel boundary is a stream dependency.
        const dim3 grid(length / Tile, 2);
        constexpr unsigned bytes = Tile * sizeof(uint64_t);
        for (unsigned top = stages; top > LocalStages;) {
            const unsigned rounds = std::min(StripStages, top - LocalStages);
            if (top == stages) {
                InterpolationStrip<false, bits><<<grid, Lanes, bytes, m_Stream>>>(
                    work, powers, m_Capacity, top, rounds, staging, u, v, ReferenceInputScaleR2(stages));
            } else {
                InterpolationStrip<false, 0><<<grid, Lanes, bytes, m_Stream>>>(
                    work, powers, m_Capacity, top, rounds, nullptr, 0, 0, 0);
            }
            RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "InterpolationStrip(forward)");
            top -= rounds;
        }
        InterpolationCenter<<<length / Tile, Lanes, 2 * bytes, m_Stream>>>(work, powers, m_Capacity);
        RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "InterpolationCenter");
        for (unsigned bottom = LocalStages; bottom < stages;) {
            const unsigned rounds = (stages - bottom - 1) % StripStages + 1;
            InterpolationStrip<true, 0><<<length / Tile, Lanes, bytes, m_Stream>>>(
                work, powers, m_Capacity, bottom + rounds, rounds, nullptr, 0, 0, 0);
            RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "InterpolationStrip(inverse)");
            bottom += rounds;
        }
        SplitInterpolationProduct<bits>
            <<<(limbs + Lanes - 1) / Lanes, Lanes, 0, m_Stream>>>(work, staging, limbs);
        RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "SplitInterpolationProduct");
        // The transform is dead. Reuse its first plane for the complete
        // retained suffix. Carries from discarded low words still count.
        FinalizeInterpolationProduct<<<(limbs + Lanes) / Lanes, Lanes, 0, m_Stream>>>(
            staging, staging + limbs, work, limbs, cut);
        RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "FinalizeInterpolationProduct");
        auto *digits = m_Output.data();
        RefOrbitArithmetic::CheckCuda(
            cudaMemcpyAsync(
                digits, work, (limbs - cut + 1) * sizeof(mp_limb_t), cudaMemcpyDeviceToHost, m_Stream),
            "copy interpolation product");
        RefOrbitArithmetic::CheckCuda(cudaStreamSynchronize(m_Stream),
                                      "cudaStreamSynchronize(interpolation)");
        if (digits[limbs - cut])
            throw FractalShark::FractalSharkSeriousException("Interpolation product overflow");
        return digits;
    }

private:
    unsigned m_Capacity;
    std::vector<mp_limb_t> m_Output;
    CudaDevicePtr<uint64_t> m_Buffer;
    cudaStream_t m_Stream{};
    bool m_Ready{};
};

InterpolationProducts::InterpolationProducts() = default;
InterpolationProducts::~InterpolationProducts() = default;

void
InterpolationProducts::Multiply(mpf_ptr out, mpf_srcptr left, mpf_srcptr right)
{
    // Mirror mpf_mul. It clips both operands *before* multiplying, even
    // if the source holds only one spare limb. Trim the exact product
    // only after determining whether its top limb is zero.
    const auto precision = static_cast<unsigned>(out->_mp_prec);
    const auto leftSize = static_cast<unsigned>(std::abs(left->_mp_size));
    const auto rightSize = static_cast<unsigned>(std::abs(right->_mp_size));
    const auto u = std::min(leftSize, precision);
    const auto v = std::min(rightSize, precision);
    constexpr unsigned maxProductLimbs = (1u << MaxStages) / (64 / BaseBits);
    if (std::min(u, v) < MinInputLimbs || uint64_t(u) + v > maxProductLimbs ||
        (m_Storage && !m_Storage->Available())) {
        mpf_mul(out, left, right);
        return;
    }
    const unsigned baseStages = std::bit_width(Digits<BaseBits>(u + v) - 1);
    const bool wide = baseStages - 1 <= MaxWideStages &&
                      Digits<WideBits>(u) + Digits<WideBits>(v) <= (1u << (baseStages - 1));
    const unsigned stages = baseStages - unsigned(wide);
    if (!m_Storage || m_Storage->Capacity() < (1u << stages)) {
        m_Storage.reset();
        m_Storage = std::make_unique<Storage>(1u << stages);
        if (!m_Storage->Available()) {
            mpf_mul(out, left, right);
            return;
        }
    }
    const auto *a = left->_mp_d + (leftSize - u);
    const auto *b = right->_mp_d + (rightSize - v);
    // MPIR retains precision+1 limbs after discarding at most one
    // leading zero. Include both possible windows on the device.
    const auto cut = u + v - std::min(u + v, precision + 2);
    const auto *digits = wide ? m_Storage->Convolve<WideBits>(a, u, b, v, stages, cut)
                              : m_Storage->Convolve<BaseBits>(a, u, b, v, stages, cut);
    const unsigned adjustment = digits[u + v - 1 - cut] == 0;
    const unsigned size = u + v - adjustment;
    const auto retained = std::min(size, precision + 1);
    const auto exponent = left->_mp_exp + right->_mp_exp - adjustment;
    const bool negative = (left->_mp_size < 0) != (right->_mp_size < 0);
    std::memcpy(out->_mp_d, digits + (size - retained - cut), retained * sizeof(mp_limb_t));
    out->_mp_exp = exponent;
    out->_mp_size = negative ? -static_cast<int>(retained) : static_cast<int>(retained);
    ++m_DeviceProducts;
}

} // namespace HpShark::NTT
