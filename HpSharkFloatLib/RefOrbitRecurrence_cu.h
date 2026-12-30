#pragma once

#include "HpSharkFloat.h"
#include <cmath>
#include <cuda_runtime.h>

// Both arithmetic engines must observe the same normalized endpoint. Keep the
// probe, sample rounding and second derivative independent of how Z was formed.
namespace HpShark::RefOrbitArithmetic {

// One warp reads a variable number of stripes while Z is still immutable.
// Both engines finish staging before overwriting the normalized endpoint.
// The active prefix is contiguous at the high end of the storage bucket.
template <class P>
__device__ inline void
CaptureLeading(const HpSharkFloat<P> &value, uint32_t *tag, uint32_t *digits, uint32_t words)
{
    constexpr int storage = P::GlobalNumUint32;
    const uint32_t lane = threadIdx.x;
    for (uint32_t i = lane; i < words; i += 32)
        digits[i] = value.Digits[storage - words + i];
    if (lane == 0) {
        const int exponent = value.Exponent + storage * 32;
        *tag = value.Digits[storage - 1] == 0 ? CaptureWindow::ZeroTag
                                              : 2u * uint32_t(exponent) + uint32_t(value.GetNegative());
    }
}

template <class P>
__device__ inline bool
EndCapture(const HpSharkFloat<P> &value)
{
    // Zero is an ordinary input for both products. Speculate through
    // the escape tail until the host has a conclusive bailout row.
    constexpr int storage = P::GlobalNumUint32;
    const int exponent = value.Exponent + storage * 32;
    return value.Digits[storage - 1] != 0 &&
           (exponent < CaptureWindow::MinimumExponent || exponent > CaptureWindow::LastInputExponent);
}

template <class P>
__device__ inline bool
EndCapture(const HpSharkReferenceResults<P> &state)
{
    return EndCapture(state.ZReal) || EndCapture(state.ZImag);
}

template <class P>
__device__ inline void
CaptureLeadingPair(const HpSharkReferenceResults<P> &state, CaptureWindow window, size_t index)
{
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        auto *row = window.Row(index);
        CaptureLeading(state.ZReal, row, row + 2, window.Words);
        CaptureLeading(state.ZImag, row + 1, row + 2 + window.Words, window.Words);
        if (window.AnchorWords) {
            // Choose the smallest max norm to within one binade. Only
            // lane zero touches the index and score. Both products have
            // a grid barrier before changing Z. Start each launch from
            // its own first row, including after a restore or short batch.
            int save = 0;
            if (threadIdx.x == 0) {
                const int score = max(state.ZReal.Exponent, state.ZImag.Exponent);
                if (index == 0 || score < static_cast<int>(window.Data[1])) {
                    window.Data[0] = static_cast<uint32_t>(index);
                    window.Data[1] = static_cast<uint32_t>(score);
                    save = 1;
                }
            }
            if (__shfl_sync(0xffffffffu, save, 0)) {
                auto *wide = window.Data + 2;
                CaptureLeading(state.ZReal, wide, wide + 2, window.AnchorWords);
                CaptureLeading(state.ZImag, wide + 1, wide + 2 + window.AnchorWords, window.AnchorWords);
            }
        }
    }
}

#if defined(_DEBUG) || defined(__CUDACC_DEBUG__)
static __device__ SharkForceInlineReleaseOnly void
MattsCudaAssert(bool cond)
{
    if (!cond) {
        //  asm("brkpt;");
        for (;;)
            ;
    }
}
#else
static __device__ SharkForceInlineReleaseOnly void
MattsCudaAssert(bool)
{
    // no-op in release builds
}
#endif

template <class SharkFloatParams>
__device__ typename SharkFloatParams::Float
ToNormalizedHDRFloat(const HpSharkFloat<SharkFloatParams> &value)
{
    using SubType = typename SharkFloatParams::SubType;
    using Hdr = typename SharkFloatParams::Float;
    constexpr int TopIndex = SharkFloatParams::GlobalNumUint32 - 1;
    constexpr int MsbInWindow = 63;
    constexpr int32_t MantissaExponent = TopIndex * 32 + 31;

    const uint32_t high = value.Digits[TopIndex];
    if (high == 0u)
        return Hdr{};

    MattsCudaAssert((high & 0x8000'0000u) != 0u);
    const uint32_t low = TopIndex > 0 ? value.Digits[TopIndex - 1] : 0u;
    const uint64_t window = (static_cast<uint64_t>(high) << 32u) | low;
    const int32_t finalExponent = MantissaExponent + value.Exponent;

    if constexpr (std::is_same_v<SubType, FractalShark::CudaDblflt<FractalShark::dblflt>>) {
        double mantissa = static_cast<double>(window) / static_cast<double>(1ull << MsbInWindow);
        if (value.GetNegative())
            mantissa = -mantissa;
        FractalShark::HDRFloat<double> temporary(finalExponent, mantissa);
        HdrReduce(temporary);
        return Hdr{temporary};
    } else {
        SubType mantissa = SubType(window) / std::ldexp(SubType(1), MsbInWindow);
        if (value.GetNegative())
            mantissa = -mantissa;
        Hdr result(finalExponent, mantissa);
        HdrReduce(result);
        return result;
    }
}

// Use the normalized *storage* digits, never the wider unshifted carry stream.
// An even midpoint is the only case where casting the top two words can
// miss. A nonempty suffix makes it round up without a binade carry.
template <class P>
static __device__ SharkForceInlineReleaseOnly bool
HasPublicationTail(const HpSharkFloat<P> &value, uint32_t second, unsigned lane)
{
    constexpr int top = P::GlobalNumUint32 - 1;
    constexpr int warp = 32;
    constexpr unsigned all = 0xffff'ffffu;
    if (!HpSharkReferenceResults<P>::NeedsPublicationTail(second))
        return false;

    // The guard is warp uniform. Check stripes from the most significant
    // omitted word down, stopping on the first nonempty ballot. Keep this
    // cold loop rolled so its static trip count cannot inflate the register
    // allocation for every thread in the resident cooperative grid.
#pragma unroll 1
    for (int start = top - 2; start >= 0; start -= warp) {
        const int index = start - int(lane);
        if (__any_sync(all, index >= 0 && value.Digits[index] != 0u))
            return true;
    }
    return false;
}

template <class P, FractalShark::HDROrder Order>
static __device__ SharkForceInlineReleaseOnly void
RepairComponent(const HpSharkFloat<P> &value,
                FractalShark::HDRFloat<typename P::SubType, Order> &sample,
                unsigned lane)
{
    constexpr int top = P::GlobalNumUint32 - 1;
    const uint32_t second = value.Digits[top - 1];
    const bool repair = HasPublicationTail(value, second, lane);
    if (lane != 0)
        return;

    if constexpr (std::is_same_v<typename P::SubType, double>) {
        // Both signs use increasing magnitude bits. The probe already
        // normalized its provisional mantissa to [1,2).
        if (repair)
            sample = typename P::Float{
                sample.getExp(), __longlong_as_double(__double_as_longlong(sample.getMantissa()) + 1)};
    } else {
        // The paired double constructor is host-only. A device conversion
        // through FractalShark::HDRFloat would silently select the single-float overload,
        // even away from ties. Split the rounded binary64 sample explicitly
        // here, leaving the leader's probe and derivative arithmetic alone.
        const uint32_t first = value.Digits[top];
        if (first == 0u)
            return; // The provisional zero is already canonical.
        const uint64_t window = (uint64_t{first} << 32) | second;
        const double magnitude = __ull2double_rn(window | uint64_t{repair}) * 0x1p-63;
        FractalShark::HDRFloat<double> normalized{value.Exponent + top * 32 + 31,
                                                  value.GetNegative() ? -magnitude : magnitude};
        HdrReduce(normalized); // A non-midpoint can round up to the next binade.
        const double mantissa = normalized.getMantissa();
        const float head = __double2float_rn(mantissa);
        const float tail = __double2float_rn(__dsub_rn(mantissa, static_cast<double>(head)));
        sample = typename P::Float{normalized.getExp(), typename P::SubType{head, tail}};
    }
}

// Every probe writes one provisional sample. Its existing grid barrier
// publishes that store and the normalized digits. These grids are 1-D
// with whole warps. Assign the second warp so the leader can continue,
// or use the sole warp in the smallest explicit launch.
static __device__ SharkForceInlineReleaseOnly bool
OwnsPublication()
{
    constexpr unsigned warp = 32;
    const unsigned rank = threadIdx.x + blockIdx.x * blockDim.x;
    return rank / warp == unsigned(blockDim.x > warp || gridDim.x > 1);
}

template <class P>
static __device__ SharkForceInlineReleaseOnly void
RepairPublication(HpSharkReferenceResults<P> *combo, uint64_t iteration)
{
    if (iteration < HpSharkReferenceResults<P>::MaxOutputIters) {
        constexpr unsigned warp = 32;
        auto &sample = combo->OutputIters[iteration];
        RepairComponent(combo->ZReal, sample.x, threadIdx.x % warp);
        RepairComponent(combo->ZImag, sample.y, threadIdx.x % warp);
    }
}

template <class SharkFloatParams>
__device__ bool
CheckPeriodicity(HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo, uint64_t iteration)
{
    if constexpr (!SharkFloatParams::EnablePeriodicity) {
        (void)combo;
        (void)iteration;
        return false;
    } else {
        using Hdr = typename SharkFloatParams::Float;
        Hdr zx = ToNormalizedHDRFloat(combo->ZReal);
        Hdr zy = ToNormalizedHDRFloat(combo->ZImag);
        if (iteration < HpSharkReferenceResults<SharkFloatParams>::MaxOutputIters) {
            combo->OutputIters[iteration].x = zx;
            combo->OutputIters[iteration].y = zy;
        }
        HdrReduce(combo->DzdcX);
        const Hdr dxAbs = HdrAbs(combo->DzdcX);
        HdrReduce(combo->DzdcY);
        const Hdr dyAbs = HdrAbs(combo->DzdcY);
        HdrReduce(zx);
        const Hdr zxAbs = HdrAbs(zx);
        HdrReduce(zy);
        const Hdr zyAbs = HdrAbs(zy);
        const Hdr n2 = HdrMaxPositiveReduced(zxAbs, zyAbs);
        Hdr n3 = combo->RadiusY * HdrMaxPositiveReduced(dxAbs, dyAbs) * Hdr{2.0f};
        // Multiplication can leave a mantissa >= 2. The reduced comparator orders
        // exponents first, so normalize the completed threshold just as the CPU does.
        HdrReduce(n3);
        if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
            combo->PeriodicityStatus = PeriodicityResult::PeriodFound;
            ++combo->OutputIterCount;
            return true;
        }
        const Hdr dx = combo->DzdcX;
        combo->DzdcX = Hdr{2.0f} * (zx * combo->DzdcX - zy * combo->DzdcY) + Hdr{1.0f};
        combo->DzdcY = Hdr{2.0f} * (zx * combo->DzdcY + zy * dx);
        // The leader already has the HDR shadow for publication. Using it avoids
        // a full-precision norm before the grid can proceed. Match the CPU's
        // |Z+c|² > 256 publication proxy. This is not the next iterate or a pixel
        // decision. Nearby pixels can still need samples after the center stops.
        const Hdr cx = ToNormalizedHDRFloat(combo->CReal);
        const Hdr cy = ToNormalizedHDRFloat(combo->CImag);
        const Hdr tx = zx + cx;
        const Hdr ty = zy + cy;
        Hdr size = tx * tx + ty * ty;
        // The comparator orders exponents first. Even with reduced inputs,
        // the sum of squares can cross several exponent boundaries.
        HdrReduce(size);
        if (HdrCompareToBothPositiveReducedGT(size, Hdr{256.0f})) {
            combo->PeriodicityStatus = PeriodicityResult::Escaped;
            ++combo->OutputIterCount;
            return true;
        }
        (void)iteration;
        return false;
    }
}

template <class SharkFloatParams>
__device__ void
UpdateD2(HpSharkFeatureFinderResults<SharkFloatParams> *SharkRestrict combo)
{
    {
        using Hdr = typename SharkFloatParams::Float;
        const Hdr zr = ToNormalizedHDRFloat(combo->ZReal);
        const Hdr zi = ToNormalizedHDRFloat(combo->ZImag);
        const Hdr dzr = ToNormalizedHDRFloat(combo->DzdcReal);
        const Hdr dzi = ToNormalizedHDRFloat(combo->DzdcImag);
        Hdr dz2r = dzr * dzr - dzi * dzi;
        HdrReduce(dz2r);
        Hdr dz2i = Hdr{2.0f} * (dzr * dzi);
        HdrReduce(dz2i);
        Hdr zd2r = zr * combo->D2Real - zi * combo->D2Imag;
        HdrReduce(zd2r);
        Hdr zd2i = zr * combo->D2Imag + zi * combo->D2Real;
        HdrReduce(zd2i);
        Hdr sumr = dz2r + zd2r;
        HdrReduce(sumr);
        Hdr sumi = dz2i + zd2i;
        HdrReduce(sumi);
        combo->D2Real = Hdr{2.0f} * sumr;
        combo->D2Imag = Hdr{2.0f} * sumi;
    }
}

} // namespace HpShark::RefOrbitArithmetic
