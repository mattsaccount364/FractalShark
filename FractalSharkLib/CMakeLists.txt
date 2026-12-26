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
    LAv3Construction.h
    CpuRenderTrace.h
    MenuState.cpp
    OpenGLContext.cpp
    NewtonCertificate.cpp
    OrbitEndpointEvaluator.cpp
    OrbitParameterPack.cpp
    PerturbationResults.cpp
    PngParallelSave.cpp
    SaveFileTransaction.cpp
    RecommendedSettings.cpp
    RefOrbitBackendPolicy.cpp
    RefOrbitBackendPolicy.h
    RefOrbitCalc.cpp
    RefOrbitKaratsuba.cpp
    RefOrbitPrecision.cpp
    RefOrbitPublication.h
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
target_link_libraries(FractalSharkLib PUBLIC OpenGL::GL)
if(TARGET OpenGL::GLU)
    target_link_libraries(FractalSharkLib PUBLIC OpenGL::GLU)
else()
    find_library(GLU_LIBRARY GLU REQUIRED)
    target_link_libraries(FractalSharkLib PUBLIC ${GLU_LIBRARY})
endif()

# Outward error bounds require binary64 operation ordering without fast-math rewrites.
if(MSVC)
    set_source_files_properties(RefOrbitPrecision.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
else()
    set_source_files_properties(RefOrbitPrecision.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()
