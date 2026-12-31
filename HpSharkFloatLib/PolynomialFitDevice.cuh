#pragma once

#include "RefOrbitDevice.h"
#include "RefOrbitPolynomialFit.h"
#include <cuda_runtime.h>

namespace HpShark {

struct FitColumn {
    int64_t Real, Imag;
};

// A thread owns both components of one output column. The inputs
// need not have equal widths or aligned low words. Each input is
// addressed only within the interval shared by the two factors.
template <class Digit>
__device__ inline FitColumn
FitProduct(const Digit *left, RefOrbitFitGrid x, const Digit *right, RefOrbitFitGrid y, int power)
{
    const int column = power - x.Low - y.Low;
    const int first = max(0, column - (y.Count - 1));
    const int end = min(x.Count, column + 1);
    FitColumn value{};
    for (int i = first; i < end; ++i) {
        const auto u = left[i];
        const auto v = right[column - i];
        value.Real += int64_t(u.Real) * v.Real - int64_t(u.Imag) * v.Imag;
        value.Imag += int64_t(u.Real) * v.Imag + int64_t(u.Imag) * v.Real;
    }
    return value;
}

__device__ inline FitColumn
AddColumn(FitColumn x, FitColumn y)
{
    return {x.Real + y.Real, x.Imag + y.Imag};
}

// Split each signed column into two nonnegative radix-B digits and
// an arithmetic high part. The carry out of the top is discarded
// modulo B^Count. Centering that digit is unambiguous because the
// host bounded each complete component by B^Count/4. At the low end
// we lose < 1 unit from each of columns -1 and -2. The geometric
// sum of every lower column is < 2^63/(B^2*(B-1)) < 1 unit.
template <class Digit>
__device__ inline int32_t
FoldFitColumn(int64_t here, int64_t below, int64_t second, bool top)
{
    constexpr auto radix = Digit::Radix;
    constexpr auto bits = Digit::Bits;
    const int digit =
        (int(here) & (radix - 1)) + (int(below >> bits) & (radix - 1)) + int(second >> (2 * bits));
    return top ? ((digit + radix / 2) & (radix - 1)) - radix / 2 : digit;
}

template <class T>
HpShark::CudaDevicePtr<T>
UploadFit(std::span<const T> source)
{
    auto device = RefOrbitArithmetic::AllocateDevice<T>(source.size_bytes(), "cudaMalloc(fit input)");
    RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(device.get(), source.data(), source.size_bytes(), cudaMemcpyHostToDevice),
        "cudaMemcpy(fit input)");
    return device;
}

} // namespace HpShark
