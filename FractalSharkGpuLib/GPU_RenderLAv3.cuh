#pragma once
#include "GPU_RenderOrbit.cuh"
#include "LAv3Kernel.cuh"
#include "RefOrbitGpuBlocks.cuh"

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
            if (const auto *upload = m_PerturbResults.GetBlocks()) {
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
    using RenderPolicy = FractalShark::LAv3::RenderPolicyFor<I, T, S>;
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

} // namespace FractalShark
