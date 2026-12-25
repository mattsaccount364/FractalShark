// Keep the scaled paths in a separate CUDA translation unit. Their scale
// and two-word residuals depend on gradual underflow and accurate division
// and square root, even when the rest of GPU_Render uses fast math.
#include "GPU_Render.h"
#include "Perturb.cuh"
#include "ScaledKernels.cuh"

namespace FractalShark {

template <typename IterType, class T, class Working>
uint32_t
GPURenderer::RenderPerturbBLAScaled(
    RenderAlgorithm algorithm,
    const GPUPerturbResults<IterType, T, PerturbExtras::Bad> *wideOrbit,
    const GPUPerturbResults<IterType, Working, PerturbExtras::Bad> *workingOrbit,
    T cx,
    T cy,
    T dx,
    T dy,
    T centerX,
    T centerY,
    IterType maxIterations,
    int /*iterationPrecision*/)
{
    uint32_t result = cudaSuccess;

    // The scaled reader uses matching uncompressed indices on both orbits.
    if (!MemoryInitialized() || !wideOrbit || !workingOrbit ||
        wideOrbit->GetCompressedSize() != wideOrbit->GetUncompressedSize() ||
        workingOrbit->GetCompressedSize() != wideOrbit->GetUncompressedSize() ||
        workingOrbit->GetUncompressedSize() != wideOrbit->GetUncompressedSize() ||
        (maxIterations && wideOrbit->GetUncompressedSize() < 2))
        return cudaErrorInvalidValue;

    dim3 blocks(w_block, h_block, 1);
    dim3 threadsPerBlock(NB_THREADS_W, NB_THREADS_H, 1);

    GPUPerturbSingleResults<IterType, Working, PerturbExtras::Bad> cudaResults(
        workingOrbit->GetCompressedSize(),
        workingOrbit->GetUncompressedSize(),
        workingOrbit->GetPeriodMaybeZero(),
        workingOrbit->GetOrbitXLow(),
        workingOrbit->GetOrbitYLow(),
        workingOrbit->GetFullOrbit(),
        m_ComputeStream);

    result = cudaResults.CheckValid();
    if (result != 0) {
        return result;
    }

    GPUPerturbSingleResults<IterType, T, PerturbExtras::Bad> cudaResultsDouble(
        wideOrbit->GetCompressedSize(),
        wideOrbit->GetUncompressedSize(),
        wideOrbit->GetPeriodMaybeZero(),
        wideOrbit->GetOrbitXLow(),
        wideOrbit->GetOrbitYLow(),
        wideOrbit->GetFullOrbit(),
        m_ComputeStream);

    result = cudaResultsDouble.CheckValid();
    if (result != 0) {
        return result;
    }

    if constexpr (std::is_same_v<Working, CudaDblflt<dblflt>>) {
        static_assert(std::is_same_v<T, double>);
        if (algorithm.Algorithm != RenderAlgorithmEnum::Gpu2x32PerturbedScaled)
            return cudaErrorInvalidValue;
        mandel_2x_float_perturb_scaled<IterType>
            <<<blocks, threadsPerBlock, 0, m_ComputeStream>>>(static_cast<IterType *>(OutputIterMatrix),
                                                              OutputColorMatrix,
                                                              cudaResults,
                                                              cudaResultsDouble,
                                                              m_Width,
                                                              m_Height,
                                                              cx,
                                                              cy,
                                                              dx,
                                                              dy,
                                                              centerX,
                                                              centerY,
                                                              maxIterations);
    } else {
        constexpr bool hdr = std::is_same_v<T, HDRFloat<float>>;
        constexpr auto expected = hdr ? RenderAlgorithmEnum::GpuHDRx32PerturbedScaled
                                      : RenderAlgorithmEnum::Gpu1x32PerturbedScaled;
        if (algorithm.Algorithm != expected)
            return cudaErrorInvalidValue;
        mandel_1x_float_perturb_scaled<IterType, T>
            <<<blocks, threadsPerBlock, 0, m_ComputeStream>>>(static_cast<IterType *>(OutputIterMatrix),
                                                              OutputColorMatrix,
                                                              cudaResults,
                                                              cudaResultsDouble,
                                                              m_Width,
                                                              m_Height,
                                                              cx,
                                                              cy,
                                                              dx,
                                                              dy,
                                                              centerX,
                                                              centerY,
                                                              maxIterations);
    }
    return cudaGetLastError();
}

template uint32_t GPURenderer::RenderPerturbBLAScaled(
    RenderAlgorithm,
    const GPUPerturbResults<uint32_t, double, PerturbExtras::Bad> *,
    const GPUPerturbResults<uint32_t, float, PerturbExtras::Bad> *,
    double,
    double,
    double,
    double,
    double,
    double,
    uint32_t,
    int);

template uint32_t GPURenderer::RenderPerturbBLAScaled(
    RenderAlgorithm,
    const GPUPerturbResults<uint32_t, double, PerturbExtras::Bad> *,
    const GPUPerturbResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad> *,
    double,
    double,
    double,
    double,
    double,
    double,
    uint32_t,
    int);

template uint32_t GPURenderer::RenderPerturbBLAScaled(
    RenderAlgorithm,
    const GPUPerturbResults<uint32_t, HDRFloat<float>, PerturbExtras::Bad> *,
    const GPUPerturbResults<uint32_t, float, PerturbExtras::Bad> *,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    uint32_t,
    int);

template uint32_t GPURenderer::RenderPerturbBLAScaled(
    RenderAlgorithm,
    const GPUPerturbResults<uint64_t, double, PerturbExtras::Bad> *,
    const GPUPerturbResults<uint64_t, float, PerturbExtras::Bad> *,
    double,
    double,
    double,
    double,
    double,
    double,
    uint64_t,
    int);

template uint32_t GPURenderer::RenderPerturbBLAScaled(
    RenderAlgorithm,
    const GPUPerturbResults<uint64_t, double, PerturbExtras::Bad> *,
    const GPUPerturbResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad> *,
    double,
    double,
    double,
    double,
    double,
    double,
    uint64_t,
    int);

template uint32_t GPURenderer::RenderPerturbBLAScaled(
    RenderAlgorithm,
    const GPUPerturbResults<uint64_t, HDRFloat<float>, PerturbExtras::Bad> *,
    const GPUPerturbResults<uint64_t, float, PerturbExtras::Bad> *,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    HDRFloat<float>,
    uint64_t,
    int);

} // namespace FractalShark
