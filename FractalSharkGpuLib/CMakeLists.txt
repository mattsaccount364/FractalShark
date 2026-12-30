add_library(FractalSharkGpuLib STATIC)

target_sources(FractalSharkGpuLib PRIVATE
    BlaHostInstantiate.cpp
    GPU_Render.cu
    GPU_RenderLA_32.cu
    GPU_RenderLA_64.cu
    ScaledKernels.cu
    PaletteGenerationGpu.cu
    RefOrbitGpuBlocks.cuh
    GPU_LAv3Reference.h
    GPU_RenderOrbit.cuh
    GPU_RenderLAv2.cuh
    GPU_RenderLAv3.cuh
    GPU_RenderLA.inc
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

# Smaller renderer modules can fall below fatbinary's automatic compression
# threshold. This only affects packaging, after device code generation.
target_compile_options(FractalSharkGpuLib PRIVATE
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>>:--fatbin-options=--compress-all>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
    $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177>
)
