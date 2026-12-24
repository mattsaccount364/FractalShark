#pragma once
#include "GPU_LAv3Reference.h"
#include "LAv3Step.h"

namespace FractalShark::LAv3 {
// The paired renderer uses raw five-word checkpoints for AT cycles
// and the separate paired scalar guard. No per-pixel policy switch.
template <>
struct RenderPolicyFor<uint32_t,
                       HDRFloat<CudaDblflt<MattDblflt>>,
                       CudaDblflt<MattDblflt>,
                       PerturbExtras::Disable> : WithPairScreen<ClassicPolicy> {
    using TransformObserver = AtCycle<uint32_t, HDRFloatComplex<CudaDblflt<MattDblflt>>>;
};
} // namespace FractalShark::LAv3

namespace FractalShark {

template <class IterType, class T, class SubType, PerturbExtras Extras, class Policy>
__global__ void
mandel_1xHDR_float_perturb_lav3(IterType *output,
                                GPUPerturbSingleResults<IterType, T, Extras> orbit,
                                GPU_LAReference<IterType, T, SubType> reference,
                                int width,
                                int height,
                                T dx,
                                T dy,
                                T centerX,
                                T centerY,
                                IterType limit)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;
    using Row = GPU_LAInfoDeep<IterType, T, SubType>;
    using Complex = typename Row::HDRFloatComplex;
    const T offsetX = dx * T(x) - centerX;
    const T offsetY = -dy * T(y) - centerY;
    const Complex dc{offsetX, offsetY};
    Complex delta{T{0}, T{0}};
    IterType count = 0;
    IterType cursor = 0;
    FractalShark::LAv3::Table<GPU_LAReference<IterType, T, SubType>> table{reference};
    // Initialization, including the optional full-period transform, runs once.
    if constexpr (Policy::DetectReset) {
        // Dispatched only on valid tables without an AT. Initialization
        // leaves both the physical count and displacement at the origin.
    } else if constexpr (requires { typename Policy::TransformObserver; }) {
        typename Policy::TransformObserver observer{};
        reference.InitializeObserved(limit, dc, count, delta, observer);
    } else if constexpr (std::is_same_v<SubType, float> || std::is_same_v<SubType, double>) {
        FractalShark::LAv3::AtCycle<IterType, Complex> cycle{};
        reference.InitializeObserved(limit, dc, count, delta, cycle);
    } else {
        reference.InitializePixel(limit, dc, count, delta);
    }
    FractalShark::LAv3::Traverse<Policy>(table, limit, dc, count, cursor, delta);
    T deltaX = delta.getRe();
    T deltaY = delta.getIm();
    FractalShark::LAv3::ScalarTail<Policy>(
        orbit, limit, offsetX, offsetY, count, cursor, deltaX, deltaY);
    output[ConvertLocToIndex(x, y, width)] = count;
}

} // namespace FractalShark
