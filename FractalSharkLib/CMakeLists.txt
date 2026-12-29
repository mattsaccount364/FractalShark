add_library(FractalSharkLib STATIC)

target_sources(FractalSharkLib PRIVATE
    ReferenceOrbitView.h
    ReferenceOrbitView.cpp
    OrbitDrawing.h
    OrbitDrawing.cpp
    OrbitProgress.h
    OrbitProgress.cpp
    AutoZoomer.cpp
    FeatureAutoZoomPlayback.cpp
    FeatureAutoZoomPlayback.h
    BenchmarkData.cpp
    BLAS.cpp
    CommandCatalog.cpp
    About.cpp
    About.h
    GuiHelp.cpp
    GuiFileOperations.cpp
    MovieCommandExport.cpp
    PortableCommandHandlers.cpp
    SavedLocation.cpp
    RenderBenchmark.cpp
    FeatureFinder.cpp
    FeatureFinderOrchestrator.cpp
    FeatureSummary.cpp
    Fractal.cpp
    CustomFormula.cpp
    CustomFormulaEditor.cpp
    CustomFormulaMpir.cpp
    CustomFormula.h
    FractalSaveThreadPool.cpp
    FractalPalette.cpp
    PaletteGeneration.h
    PaletteGenerationCpu.cpp
    ImaginaOrbit.cpp
    ItersMemoryContainer.cpp
    LAReference.cpp
    LARowDirectory.h
    LARowStorage.h
    LAv3Construction.h
    CpuRenderTrace.h
    MenuState.cpp
    OpenGLContext.cpp
    NewtonCertificate.cpp
    NewtonAdaptive.cpp
    NewtonAdaptiveCheckpoint.cpp
    NewtonAdaptiveMaps.cpp
    NewtonAdaptiveTrajectory.cpp
    NewtonAdaptive.h
    NewtonAdaptiveMaps.h
    NewtonAdaptiveMath.h
    NewtonAdaptiveState.h
    NewtonAdaptiveTrajectory.h
    NewtonTemporaries.h
    OrbitEndpointEvaluator.cpp
    OrbitParameterPack.cpp
    Crc64Ecma.h
    ExactImagina.h
    ExactImagina.cpp
    OrbitStorage.h
    OrbitStorageCommands.h
    OrbitStorageLayout.h
    OrbitStorageReader.h
    OrbitStorageUncompressed.h
    OrbitStorageLossyRC.h
    OrbitStorageWords.h
    OrbitStorageLosslessFma.h
    OrbitStorageLosslessFmaBitmap.h
    OrbitStorageLosslessFixedBitmap.h
    OrbitStorageLosslessBlocks.h
    RefOrbitUpload.h
    OrbitStorageBlockBuilder.h
    OrbitStorageBuilder.h
    OrbitStorageBlockBuilder.cpp
    PerturbationResults.cpp
    PngParallelSave.cpp
    SaveFileTransaction.cpp
    RecommendedSettings.cpp
    RefOrbitBackendPolicy.cpp
    RefOrbitBackendPolicy.h
    RefOrbitCalc.cpp
    RefOrbitKaratsuba.cpp
    RefOrbitPrecision.cpp
    CertifiedReturnMap.cpp
    HybridReturnMap.cpp
    HybridInterpolation.cpp
    HybridInterpolation.h
    RefOrbitPublication.h
    ReturnMapDriver.h
    HybridTrajectory.h
    HybridPolynomial.h
    HybridCapture.h
    HybridArithmetic.h
    HybridReturnMap.h
    ReturnMapStorage.h
    RenderAlgorithm.cpp
    RenderThreadPool.cpp
    RenderOverlaySnapshot.h
    RenderToPng.cpp
    RenderToConsole.cpp
    ScopedMpir.cpp
    Utilities.cpp

    WPngImage/lodepng.cpp
    WPngImage/WPngImage.cc
)
# stdafx.cpp is the MSVC PCH creator — excluded on CMake builds.
# GPU_Render.cu is compiled by the FractalSharkGpuLib target.

target_include_directories(FractalSharkLib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# stdafx.h lives in the repo root
target_include_directories(FractalSharkLib PRIVATE
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(FractalSharkLib PUBLIC FractalSharkPlatform)
target_link_libraries(FractalSharkLib PUBLIC HpSharkFloatLib)

# OpenGL + GLU (gluOrtho2D used by OpenGLContext.cpp)
find_package(OpenGL REQUIRED COMPONENTS OpenGL)
target_link_libraries(FractalSharkLib PUBLIC OpenGL::GL OpenGL::GLU)

# Outward error bounds require binary64 operation ordering without fast-math rewrites.
if(MSVC)
    set_source_files_properties(RefOrbitPrecision.cpp CertifiedReturnMap.cpp HybridReturnMap.cpp HybridInterpolation.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
else()
    set_source_files_properties(RefOrbitPrecision.cpp CertifiedReturnMap.cpp HybridReturnMap.cpp HybridInterpolation.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()
