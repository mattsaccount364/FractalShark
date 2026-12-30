// Explicit LA launches for one counter width. The two CUDA units supply
// IterType and compile this same list independently. The raw upload
// also dispatches the lossless readers, so it only needs one host entry.
// Keep LA v3 last. NVCC can schedule the final caller of the shared
// transform differently when it is an LA v2 kernel.

#define InitializeRenderPerturbLAv2(IterType, T, SubType, Mode, PExtras)                                \
    template uint32_t GPURenderer::RenderPerturbLAv2<IterType, T, SubType, Mode, PExtras>(              \
        RenderAlgorithm, T, T, T, T, T, T, IterType)

InitializeRenderPerturbLAv2(IterType, float, float, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType, float, float, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType, float, float, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(IterType, float, float, LAv2Mode::PO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(IterType, double, double, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType, double, double, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType, double, double, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(IterType, double, double, LAv2Mode::PO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(
    IterType, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(
    IterType, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(IterType,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(IterType, HDRFloat<float>, float, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType, HDRFloat<float>, float, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(
    IterType, HDRFloat<float>, float, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    IterType, HDRFloat<float>, float, LAv2Mode::PO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(IterType, HDRFloat<double>, double, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType, HDRFloat<double>, double, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(
    IterType, HDRFloat<double>, double, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    IterType, HDRFloat<double>, double, LAv2Mode::PO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(IterType,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::Disable);
InitializeRenderPerturbLAv2(IterType,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(IterType,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::SimpleCompression);

#undef InitializeRenderPerturbLAv2

template uint32_t GPURenderer::RenderPerturbLAv3<IterType, float, float, PerturbExtras::Disable>(
    float, float, float, float, IterType);
template uint32_t GPURenderer::
    RenderPerturbLAv3<IterType, HDRFloat<float>, float, PerturbExtras::Disable>(
        HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, IterType);
template uint32_t GPURenderer::RenderPerturbLAv3<IterType, double, double, PerturbExtras::Disable>(
    double, double, double, double, IterType);
template uint32_t GPURenderer::
    RenderPerturbLAv3<IterType, HDRFloat<double>, double, PerturbExtras::Disable>(
        HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, IterType);
template uint32_t GPURenderer::
    RenderPerturbLAv3<IterType, CudaDblflt<dblflt>, CudaDblflt<dblflt>, PerturbExtras::Disable>(
        CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, IterType);
template uint32_t GPURenderer::RenderPerturbLAv3<IterType,
                                                 HDRFloat<CudaDblflt<dblflt>>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::Disable>(HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         HDRFloat<CudaDblflt<dblflt>>,
                                                                         IterType);
template uint32_t GPURenderer::
    RenderPerturbLAv3<IterType, float, float, PerturbExtras::SimpleCompression>(
        float, float, float, float, IterType);
template uint32_t GPURenderer::
    RenderPerturbLAv3<IterType, HDRFloat<float>, float, PerturbExtras::SimpleCompression>(
        HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, HDRFloat<float>, IterType);
template uint32_t GPURenderer::
    RenderPerturbLAv3<IterType, double, double, PerturbExtras::SimpleCompression>(
        double, double, double, double, IterType);
template uint32_t GPURenderer::
    RenderPerturbLAv3<IterType, HDRFloat<double>, double, PerturbExtras::SimpleCompression>(
        HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, HDRFloat<double>, IterType);
template uint32_t GPURenderer::RenderPerturbLAv3<IterType,
                                                 CudaDblflt<dblflt>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::SimpleCompression>(
    CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, CudaDblflt<dblflt>, IterType);
template uint32_t GPURenderer::RenderPerturbLAv3<IterType,
                                                 HDRFloat<CudaDblflt<dblflt>>,
                                                 CudaDblflt<dblflt>,
                                                 PerturbExtras::SimpleCompression>(
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    HDRFloat<CudaDblflt<dblflt>>,
    IterType);
