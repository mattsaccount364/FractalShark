#pragma once
#include "GPU_RenderOrbit.cuh"
#include "LAKernel.cuh"
#include "RefOrbitGpuBlocks.cuh"

namespace FractalShark {

template <typename IterType, class T, class SubType, LAv2Mode Mode, PerturbExtras PExtras>
uint32_t
GPURenderer::RenderPerturbLAv2(
    RenderAlgorithm algorithm, T cx, T cy, T dx, T dy, T centerX, T centerY, IterType iterations)
{
    uint32_t result = cudaSuccess;

    if (!MemoryInitialized()) {
        return cudaSuccess;
    }

    dim3 grid(w_block, h_block, 1);
    dim3 block(NB_THREADS_W, NB_THREADS_H, 1);

    auto *laReferenceCuda = m_PerturbResults.GetLaReference1<IterType, T, SubType>();
    if constexpr (Mode != LAv2Mode::PO) {
        if (!laReferenceCuda)
            return FractalSharkError::Error7;
    }

    GPU_LAReference<IterType, T, SubType> localTable{
        laReferenceCuda != nullptr ? *laReferenceCuda : GPU_LAReference<IterType, T, SubType>{}};

    // Keep storage dispatch outside the pixel loop. The readers
    // share the LA traversal and perturbation arithmetic unchanged.
    if constexpr (PExtras == PerturbExtras::Disable) {
        if (const auto *upload = m_PerturbResults.GetBlocks()) {
            upload->Dispatch<IterType, T>([&](const auto &reader) {
                mandel_1xHDR_float_perturb_lav2<IterType, T, SubType, Mode>
                    <<<grid, block, 0, m_ComputeStream>>>(static_cast<IterType *>(OutputIterMatrix),
                                                          OutputColorMatrix,
                                                          reader,
                                                          localTable,
                                                          m_Width,
                                                          m_Height,
                                                          m_Antialiasing,
                                                          cx,
                                                          cy,
                                                          dx,
                                                          dy,
                                                          centerX,
                                                          centerY,
                                                          iterations);
            });
            return cudaGetLastError();
        }
    }
    auto *cudaResults = m_PerturbResults.GetPtr1<IterType, T, PExtras>();
    if (!cudaResults)
        return FractalSharkError::Error6;

    if ((algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2) ||
        (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO)) {

        if constexpr (std::is_same_v<float, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, float, float, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(static_cast<IterType *>(OutputIterMatrix),
                                                      OutputColorMatrix,
                                                      *cudaResults,
                                                      localTable,
                                                      m_Width,
                                                      m_Height,
                                                      m_Antialiasing,
                                                      cx,
                                                      cy,
                                                      dx,
                                                      dy,
                                                      centerX,
                                                      centerY,
                                                      iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2PO)) {

        if constexpr (std::is_same_v<CudaDblflt<MattDblflt>, T>) {

            CudaDblflt<dblflt> cx2{cx};
            CudaDblflt<dblflt> cy2{cy};
            CudaDblflt<dblflt> dx2{dx};
            CudaDblflt<dblflt> dy2{dy};

            CudaDblflt<dblflt> centerX2{centerX};
            CudaDblflt<dblflt> centerY2{centerY};

            mandel_1xHDR_float_perturb_lav2<IterType, CudaDblflt<dblflt>, CudaDblflt<dblflt>, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx2,
                    cy2,
                    dx2,
                    dy2,
                    centerX2,
                    centerY2,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedLAv2PO)) {

        if constexpr (std::is_same_v<double, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, double, double, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx,
                    cy,
                    dx,
                    dy,
                    centerX,
                    centerY,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2PO)) {

        if constexpr (std::is_same_v<HDRFloat<float>, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, HDRFloat<float>, float, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx,
                    cy,
                    dx,
                    dy,
                    centerX,
                    centerY,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2PO)) {

        if constexpr (std::is_same_v<HDRFloat<double>, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, HDRFloat<double>, double, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx,
                    cy,
                    dx,
                    dy,
                    centerX,
                    centerY,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2PO)) {

        if constexpr (std::is_same_v<HDRFloat<CudaDblflt<MattDblflt>>, T>) {

            HDRFloat<CudaDblflt<dblflt>> cx2{cx};
            HDRFloat<CudaDblflt<dblflt>> cy2{cy};
            HDRFloat<CudaDblflt<dblflt>> dx2{dx};
            HDRFloat<CudaDblflt<dblflt>> dy2{dy};

            HDRFloat<CudaDblflt<dblflt>> centerX2{centerX};
            HDRFloat<CudaDblflt<dblflt>> centerY2{centerY};

            mandel_1xHDR_float_perturb_lav2<IterType,
                                            HDRFloat<CudaDblflt<dblflt>>,
                                            CudaDblflt<dblflt>,
                                            Mode><<<grid, block, 0, m_ComputeStream>>>(

                static_cast<IterType *>(OutputIterMatrix),
                OutputColorMatrix,
                *cudaResults,
                localTable,
                m_Width,
                m_Height,
                m_Antialiasing,
                cx2,
                cy2,
                dx2,
                dy2,
                centerX2,
                centerY2,
                iterations);
        }
    }

    return result;
}

} // namespace FractalShark
