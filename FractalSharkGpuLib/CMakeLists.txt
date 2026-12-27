add_library(FractalSharkGpuLib STATIC)

target_sources(FractalSharkGpuLib PRIVATE
    BlaHostInstantiate.cpp
    GPU_Render.cu
    ScaledKernels.cu
    PaletteGenerationGpu.cu
    CompressedOrbit.h
    LosslessOrbit.cuh
    GPU_LAv3Reference.h
    GPU_RenderLAv3.cuh
    LAv3Step.h
    LAv3Kernel.cuh
    PngEncoder.cu
    PngScanlines.cu
    PngDeflate.cu
    PngChunks.cu
    GpuSaveEncoder.cu
    NvencMovieEncoder.cu
    NvencMovieEncoder.h
    PngCudaSupport.cuh
    PngStages.cuh
    PngFormat.cuh
    GpuSaveEncoder.h
    PngHuffman.cuh
    CustomFormulaPtx.cpp
)

# The unoptimized CUB lookahead scan overflows the device stack on SM 120.
# With -G, device optimization retains line information for this file.
set_source_files_properties(PngDeflate.cu PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Debug>:--dopt=on>")

target_include_directories(FractalSharkGpuLib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/FractalSharkLib
    ${CMAKE_SOURCE_DIR}/HpSharkFloatLib
    ${CMAKE_SOURCE_DIR}/FractalSharkPlatform/Common
    ${CMAKE_SOURCE_DIR}
)

target_compile_options(FractalSharkGpuLib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
    $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177>
)
