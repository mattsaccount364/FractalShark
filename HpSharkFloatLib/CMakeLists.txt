set(HPSHARK_INST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Instantiation)

set(HPSHARK_EXPLICIT_CU_FILES
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_FeatureFinder.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_Dbf.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkRefOrbit_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkRefOrbit_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFeatureFinder.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkRefOrbit_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkRefOrbit_Dbf.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_P_Slots5To8.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_P_Slots9To12.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_NP_Slots5To8.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_NP_Slots9To12.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_FeatureFinderGpuLoop.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_FeatureFinderGpuLoop_Slots5To8.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_FeatureFinderGpuLoop_Slots9To12.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_Dbl_Slots5To8.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_Dbl_Slots9To12.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_Dbf.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_Dbf_Slots5To8.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_RefOrbitGpuLoop_Dbf_Slots9To12.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_FeatureFinder.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_Dbf.cu
)

add_library(HpSharkFloatLib STATIC)

target_sources(HpSharkFloatLib PRIVATE
    Instantiation/HpSharkFloat_Conversions.inc
    Instantiation/HpSharkFeatureFinder.inc
    Instantiation/HpSharkRefOrbit.inc
    Instantiation/FeatureFinderGpuLoop.inc
    Instantiation/RefOrbitGpuLoop.inc
    Instantiation/SharkNTT_Primitives.inc
    Instantiation/Slots.inc
    ../FractalSharkPlatform/Common/VectorInstantiations.inc
    Logging.cpp
    RefOrbitArithmetic_cu.h
    RefOrbitDevice.h
    PixelEscape.h
    RefOrbitRecurrence_cu.h
    DirectConvolutionSession.h
    DirectConvolutionSession_cu.h
    DirectConvolution.cuh
    RefOrbitPolynomialFit.h
    RefOrbitPolynomialFit.cu
    RefOrbitInterpolationProducts.h
    RefOrbitInterpolationProducts.cu
    PolynomialFitDevice.cuh
    FeatureFinderPolynomialFit.h
    FeatureFinderPolynomialFit.cu
    DirectConvolutionReference.cu
    DirectConvolutionFeatureFinder.cu
    FractalViewPresets.cpp
    LargeCoords36.h
    HighPrecision.cpp
    LAParameters.cpp
    MpirComplex.cpp
    MpirOrbitEval.cpp
    HpSharkFeatureFinderResults.h
    KernelHpSharkFeatureFinder.h
    KernelHpSharkFeatureFinder_cu.h
    KernelInvokeFeatureFinder.h
    KernelInvokeFeatureFinder_cu.h
    FeatureFinderCarry_cu.h
    FeatureFinderTransform_cu.h
    FeatureFinderProgress.h
    FeatureFinderObservations.h
    PointZoomBBConverter.cpp
    PrecisionCalculator.cpp
    AbortMonitor.cpp
    BenchmarkTimer.cpp
    KernelInvokeReferenceCache.cpp
    LaunchParamsCalculator.cpp
    ${HPSHARK_EXPLICIT_CU_FILES}
)

if(WIN32)
    target_sources(HpSharkFloatLib PRIVATE
        ../FractalSharkWin32/VectorsWin32.cpp
        ../FractalSharkWin32/MpirSerialization.cpp
    )
else()
    target_sources(HpSharkFloatLib PRIVATE
        ../FractalSharkLinux/VectorsLinux.cpp
        ../FractalSharkLinux/MpirSerialization.cpp
        Exceptions.cpp
        ../FractalSharkPlatform/Common/heap_allocator/HeapCpp.cpp
        ../FractalSharkPlatform/Common/heap_allocator/HeapPanic.cpp
        ../FractalSharkPlatform/Common/heap_allocator/llist.cpp
    )
endif()
target_include_directories(HpSharkFloatLib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# stdafx.h lives in the repo root
target_include_directories(HpSharkFloatLib PRIVATE
    ${CMAKE_SOURCE_DIR}
)

# Plain .cpp files that include <cuda_runtime.h> (e.g. LaunchParamsCalculator.cpp,
# AbortMonitor.cpp) need the CUDA toolkit include dir since they are compiled by
# the C++ compiler, not nvcc.
find_package(CUDAToolkit REQUIRED)
target_link_libraries(HpSharkFloatLib PUBLIC CUDA::cudart_static)

# Mirror the CUDA flags used by FractalSharkGpuLib.
target_compile_options(HpSharkFloatLib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
    $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177>
)

target_link_libraries(HpSharkFloatLib PUBLIC FractalSharkPlatform)

# MpirSerialization.cpp (Linux branch) uses mpz_export / mpz_import to emit
# the MPIR-compatible raw stream format. Fail configure clearly if the GMP
# headers don't expose these symbols so a silent no-op rebuild is impossible.
if(NOT WIN32)
    include(CheckSymbolExists)
    check_symbol_exists(mpz_export gmp.h HAVE_MPZ_EXPORT)
    check_symbol_exists(mpz_import gmp.h HAVE_MPZ_IMPORT)
    check_symbol_exists(mpz_out_raw gmp.h HAVE_MPZ_OUT_RAW)
    if(NOT HAVE_MPZ_EXPORT OR NOT HAVE_MPZ_IMPORT OR NOT HAVE_MPZ_OUT_RAW)
        message(FATAL_ERROR
            "GMP headers at 'gmp.h' do not expose mpz_export / mpz_import / "
            "mpz_out_raw. MpirSerialization requires these on Linux. Install "
            "libgmp-dev (or equivalent) >= 4.1.")
    endif()
endif()
