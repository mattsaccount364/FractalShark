add_executable(FractalSharkTest)
if(WIN32)
    target_sources(FractalSharkTest PRIVATE ../FractalSharkWin32/NativeTests.cpp
                                           ../FractalSharkWin32/DynamicPopupMenu.cpp)
    target_link_libraries(FractalSharkTest PRIVATE user32 gdi32)
else()
    target_sources(FractalSharkTest PRIVATE ../FractalSharkLinux/NativeTests.cpp)
endif()

target_sources(FractalSharkTest PRIVATE
    main.cpp
    ../FractalSharkCli/MoviePath.cpp
    ../FractalSharkCli/ViewInput.cpp
    ../FractalSharkCli/CliArguments.cpp
    ../FractalSharkCli/BatchFile.cpp
    ../FractalSharkCli/RenderSettings.cpp
    GpuTestRuntime.cpp
    RenderTestSupport.cpp
    RenderTestCatalog.cpp
    TestRenderCases.cpp
    TestRenderUtilities.cpp
    TestGpuRenderModes.cpp
    TestGpuRecolor.cpp
    TestGpuReferenceBuckets.cpp
    TestTestFramework.cpp
    TestLAEvaluation.cpp
    TestCpuRenderProof.cpp
    QuadraticStudy.h
    RefOrbitStorageTrace.h
    RefOrbitStorageTraceRunner.h
    TestLAConstruction.cpp
    TestLAAccuracy.cpp
    TestLAStorage.cpp
    TestBLA.cpp
    TestCudaDblflt.cpp
    TestFloatComplex.cpp
    TestHeapAllocator.cpp
    TestHDRFloat.cpp
    TestHDRFloatComplex.cpp
    TestHighPrecisionStrings.cpp
    TestLAParameters.cpp
    TestRefOrbitStorage.cpp
    MenuStateTest.cpp
    TestMpirOrbitEval.cpp
    TestRefOrbitKaratsuba.cpp
    ReturnMapFixture.h
    FeatureFinderView36.h
    TestView36.cpp
    FeatureFinderCertificate.h
    FeatureFinderCertificate.cpp
    TestFeatureFinderHierarchical.cpp
    TestRefOrbitHierarchical.cpp
    TestPointZoomBBConverter.cpp
    TestPrecisionCalculator.cpp
    TestGrowableVector.cpp
    TestRenderGoldens.cpp
    TestGuiShared.cpp
    TestFractalSharkLib.cpp
    TestSaveTransactions.cpp
    TestBatchCompletion.cpp
    TestMovie.cpp
    ${CMAKE_SOURCE_DIR}/FractalSharkCli/MovieJob.cpp
    ${CMAKE_SOURCE_DIR}/FractalSharkCli/MovieVideo.cpp
    ${CMAKE_SOURCE_DIR}/FractalSharkCli/MovieRunner.cpp
    ${CMAKE_SOURCE_DIR}/FractalSharkCli/BatchCompletion.cpp
)

# TestMpirSerialization exercises raw stream I/O that is byte-compatible
# between MPIR (Windows) and GMP (Linux via mpz_export/mpz_import).
target_sources(FractalSharkTest PRIVATE TestMpirSerialization.cpp)

# HpSharkFloatLib is now a proper CMake library linked via FractalSharkLib.
# Its PUBLIC include directory and portable sources (HighPrecision,
# LAParameters, MpirSerialization, Vectors/VectorsLinux, Exceptions) are
# pulled in transitively — no direct target_sources entries are needed here.

target_include_directories(FractalSharkTest PRIVATE
    ${CMAKE_SOURCE_DIR}/FractalSharkGpuLib
)

# The custom heap allocator in HpSharkFloatLib/heap_allocator/HeapCpp.cpp is
# linked through HpSharkFloatLib on Linux and Windows.

target_include_directories(FractalSharkTest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/FractalSharkLib
    ${CMAKE_SOURCE_DIR}/HpSharkFloatLib
)

find_package(CUDAToolkit REQUIRED)

if(WIN32)
    enable_language(RC)
    target_sources(FractalSharkTest PRIVATE ImaginaFixtures.rc)
endif()

target_link_libraries(FractalSharkTest PRIVATE CUDA::cudart_static FractalSharkLib FractalSharkGpuLib FractalSharkPlatform)

# Separate hardware suite; the portable CPU suite remains runnable without CUDA hardware.
add_executable(FractalSharkCudaTest
    main.cpp
    GpuTestRuntime.cpp
    QuadraticStudy.h
    RefOrbitStorageTrace.h
    RefOrbitStorageTraceRunner.h
    TestLAUpload.cu
    TestLAPair.cu
    LAWideStudy.cpp
    TestDirectConvolution.cu
    ReferencePackingStudy.h
    ReferencePackingStudy.cu
    LAStudy.h
    TestLACudaRender.cpp
    TestPngCudaEncoder.cu
    TestPngSave.cpp
    TestGpuRecolor.cpp
)

# Test-only PNG adapters belong exclusively to this executable, not the production GPU library.
target_sources(FractalSharkCudaTest PRIVATE PngEncoderTestSupport.cu PngEncoderTestSupport.cuh)

target_include_directories(FractalSharkCudaTest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/FractalSharkGpuLib
    ${CMAKE_SOURCE_DIR}/FractalSharkLib
    ${CMAKE_SOURCE_DIR}/HpSharkFloatLib
)
target_compile_options(FractalSharkCudaTest PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
)
target_link_libraries(FractalSharkCudaTest PRIVATE
    FractalSharkLib FractalSharkGpuLib FractalSharkPlatform CUDA::cudart_static)
