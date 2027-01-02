add_library(FractalSharkLib STATIC)

target_sources(FractalSharkLib PRIVATE
    FeatureFinder/Detail/FeatureFinderHierarchicalMaps.h
    FeatureFinder/Detail/FeatureFinderHierarchicalState.h
    FeatureFinder/Detail/FeatureFinderHierarchicalTrajectory.h
    FeatureFinder/Detail/FeatureFinderDerivativeMath.h
    FeatureFinder/FeatureFinder.cpp
    FeatureFinder/FeatureFinder.h
    FeatureFinder/FeatureFinderCheckpoint.h
    FeatureFinder/FeatureFinderHierarchical.cpp
    FeatureFinder/FeatureFinderHierarchical.h
    FeatureFinder/FeatureFinderHierarchicalCheckpoint.cpp
    FeatureFinder/FeatureFinderHierarchicalMaps.cpp
    FeatureFinder/FeatureFinderHierarchicalPolynomial.cpp
    FeatureFinder/FeatureFinderHierarchicalTrajectory.cpp
    FeatureFinder/FeatureFinderMode.h
    FeatureFinder/FeatureFinderOrchestrator.cpp
    FeatureFinder/FeatureFinderOrchestrator.h
    FeatureFinder/FeatureSummary.cpp
    FeatureFinder/FeatureSummary.h
    FeatureFinder/RefOrbitEndpointEvaluator.cpp
    FeatureFinder/RefOrbitEndpointEvaluator.h

    RefOrbit/RefOrbitHierarchicalCapture.h
    RefOrbit/RefOrbitHierarchicalFit.cpp
    RefOrbit/RefOrbitHierarchicalGenerator.cpp
    RefOrbit/RefOrbitHierarchicalGenerator.h
    RefOrbit/RefOrbitHierarchicalInterpolation.cpp
    RefOrbit/RefOrbitHierarchicalInterpolation.h
    RefOrbit/RefOrbitHierarchicalPolynomial.h
    RefOrbit/RefOrbitHierarchicalRounding.h
    RefOrbit/RefOrbitHierarchicalTrajectory.h
    RefOrbit/RefOrbitMT2.h
    RefOrbit/RefOrbitBackendPolicy.cpp
    RefOrbit/RefOrbitBackendPolicy.h
    RefOrbit/RefOrbitBlockCursor.h
    RefOrbit/RefOrbitBlockPredictor.h
    RefOrbit/RefOrbitBlockStore.cpp
    RefOrbit/RefOrbitBlockStore.h
    RefOrbit/RefOrbitBlockWords.h
    RefOrbit/RefOrbitCalc.cpp
    RefOrbit/RefOrbitCalc.h
    RefOrbit/RefOrbitCalcTemplates.h
    RefOrbit/RefOrbitDetails.h
    RefOrbit/RefOrbitDisplay.cpp
    RefOrbit/RefOrbitDisplay.h
    RefOrbit/RefOrbitDrawing.cpp
    RefOrbit/RefOrbitDrawing.h
    RefOrbit/RefOrbitKaratsuba.cpp
    RefOrbit/RefOrbitKaratsuba.h
    RefOrbit/RefOrbitParameterPack.cpp
    RefOrbit/RefOrbitParameterPack.h
    RefOrbit/RefOrbitPrecision.cpp
    RefOrbit/RefOrbitPrecision.h
    RefOrbit/RefOrbitPrecisionStats.h
    RefOrbit/RefOrbitProgress.cpp
    RefOrbit/RefOrbitProgress.h
    RefOrbit/RefOrbitPublication.h
    RefOrbit/RefOrbitStorage.h
    RefOrbit/RefOrbitStorageBuilder.h
    RefOrbit/RefOrbitStorageCommands.h
    RefOrbit/RefOrbitStorageLayout.h
    RefOrbit/RefOrbitStorageReader.h
    RefOrbit/RefOrbitUpload.h
    RefOrbit/RefOrbitVectorCursor.h

    ReturnMap/ReturnMapArithmetic.h
    ReturnMap/ReturnMapErrorBound.cpp
    ReturnMap/ReturnMapErrorBound.h
    ReturnMap/ReturnMapStorage.h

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
    Crc64Ecma.h
    ExactImagina.h
    ExactImagina.cpp
    PerturbationResults.cpp
    PngParallelSave.cpp
    RecommendedSettings.cpp
    RenderAlgorithm.cpp
    RenderDetails.h
    RenderThreadPool.cpp
    RenderOverlaySnapshot.h
    RenderToPng.cpp
    RenderToConsole.cpp
    ScopedMpir.cpp
    ScopedMpir.h
    TransactionalFileSave.cpp
    TransactionalFileSave.h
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
set(return_map_sources
    RefOrbit/RefOrbitPrecision.cpp
    RefOrbit/RefOrbitHierarchicalFit.cpp
    RefOrbit/RefOrbitHierarchicalGenerator.cpp
    RefOrbit/RefOrbitHierarchicalInterpolation.cpp
    ReturnMap/ReturnMapErrorBound.cpp
)
if(MSVC)
    set_source_files_properties(${return_map_sources} PROPERTIES COMPILE_OPTIONS "/fp:strict")
else()
    set_source_files_properties(${return_map_sources} PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()
