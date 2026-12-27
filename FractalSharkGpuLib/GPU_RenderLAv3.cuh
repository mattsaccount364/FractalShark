#pragma once
#include "LAv3Kernel.cuh"
#include "LosslessOrbit.cuh"

// Compiled in the renderer translation unit alongside the typed orbit
// collection accessors and the padded output index calculation.
namespace FractalShark {

template <class I, class T, class S, PerturbExtras Extras>
uint32_t
GPURenderer::RenderPerturbLAv3(T dx, T dy, T centerX, T centerY, I limit)
{
    if (!MemoryInitialized())
        return cudaErrorNotReady;
    auto *reference = m_PerturbResults.GetLaReference1<I, T, S>();
    if (!reference)
        return cudaErrorInvalidValue;
    const dim3 grid(w_block, h_block);
    const dim3 block(NB_THREADS_W, NB_THREADS_H);
    const auto run = [&]<class Policy>() -> uint32_t {
        // Preserve the policy selected for an uncompressed orbit. Storage
        // only changes the workspace used by the perturbation tail.
        const auto launch = [&](const auto &orbit) {
            mandel_1xHDR_float_perturb_lav3<I, T, S, Extras, Policy>
                <<<grid, block, 0, m_ComputeStream>>>(static_cast<I *>(OutputIterMatrix),
                                                      orbit,
                                                      *reference,
                                                      m_Width,
                                                      m_Height,
                                                      dx,
                                                      dy,
                                                      centerX,
                                                      centerY,
                                                      limit);
        };
        if constexpr (Extras == PerturbExtras::Disable) {
            if (const auto *upload = m_PerturbResults.GetLossless()) {
                upload->Dispatch<I, T>(launch);
                return cudaGetLastError();
            }
        }
        auto *raw = m_PerturbResults.GetPtr1<I, T, Extras>();
        if (!raw)
            return cudaErrorInvalidValue;
        launch(*raw);
        return cudaGetLastError();
    };
    using RenderPolicy = FractalShark::LAv3::RenderPolicyFor<I, T, S, Extras>;
    static_assert(!RenderPolicy::ScreenTraversal || std::is_same_v<T, HDRFloat<float>> ||
                  std::is_same_v<T, HDRFloat<double>>);
    static_assert((!RenderPolicy::DetectReset && !RenderPolicy::CarryReference) ||
                  std::is_same_v<S, float> || std::is_same_v<S, double>);
    if constexpr (RenderPolicy::DetectReset) {
        // A reset cycle starts at the origin. An AT or invalid table must
        // retain normal initialization even in a reset-enabled build.
        if (!reference->isValid || reference->HasUsableAT())
            return run.template operator()<typename RenderPolicy::WithTransform>();
    }
    return run.template operator()<RenderPolicy>();
}
template uint32_t GPURenderer::RenderPerturbLAv3<uint32_t, float, float, PerturbExtras::Disable>(
    float, float, float, float, uint32_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable>(
        HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, uint32_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint32_t, double, double, PerturbExtras::Disable>(
    double, double, double, double, uint32_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable>(
        HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, uint32_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint32_t, CudaDblflt<dblflt>, CudaDblflt<dblflt>, PerturbExtras::Disable>(
        CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, uint32_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint32_t,
                                                 HDRFloat<CudaDblflt<dblflt>>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::Disable>(HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         uint32_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint32_t, float, float, PerturbExtras::SimpleCompression>(
        float, float, float, float, uint32_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint32_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression>(
        HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, uint32_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint32_t, double, double, PerturbExtras::SimpleCompression>(
        double, double, double, double, uint32_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint32_t, HDRFloat<double>, double, PerturbExtras::SimpleCompression>(
        HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, uint32_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint32_t,
                                                 CudaDblflt<dblflt>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::SimpleCompression>(
    CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, uint32_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint32_t,
                                                 HDRFloat<CudaDblflt<dblflt>>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::SimpleCompression>(
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    uint32_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint64_t, float, float, PerturbExtras::Disable>(
    float, float, float, float, uint64_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint64_t, HDRFloat<float>, float, PerturbExtras::Disable>(
        HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, uint64_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint64_t, double, double, PerturbExtras::Disable>(
    double, double, double, double, uint64_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint64_t, HDRFloat<double>, double, PerturbExtras::Disable>(
        HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, uint64_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint64_t, CudaDblflt<dblflt>, CudaDblflt<dblflt>, PerturbExtras::Disable>(
        CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, uint64_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint64_t,
                                                 HDRFloat<CudaDblflt<dblflt>>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::Disable>(HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         uint64_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint64_t, float, float, PerturbExtras::SimpleCompression>(
        float, float, float, float, uint64_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint64_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression>(
        HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, uint64_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint64_t, double, double, PerturbExtras::SimpleCompression>(
        double, double, double, double, uint64_t);
template uint32_t GPURenderer::
    RenderPerturbLAv3<uint64_t, HDRFloat<double>, double, PerturbExtras::SimpleCompression>(
        HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, uint64_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint64_t,
                                                 CudaDblflt<dblflt>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::SimpleCompression>(
    CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, uint64_t);
template uint32_t GPURenderer::RenderPerturbLAv3<uint64_t,
                                                 HDRFloat<CudaDblflt<dblflt>>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::SimpleCompression>(
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    uint64_t);

} // namespace FractalShark
