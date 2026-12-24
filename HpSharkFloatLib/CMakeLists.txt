set(HPSHARK_INST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Instantiation)

set(HPSHARK_EXPLICIT_CU_FILES
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_NR.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkFloat_Conversions_Dbf.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkReference_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkReference_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkNewton_NR.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkReference_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_HpSharkReference_Dbf.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_ReferenceGpuLoop_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_ReferenceGpuLoop_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_NewtonGpuLoop_NR.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_ReferenceGpuLoop_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_ReferenceGpuLoop_Dbf.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_P.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_NP.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_NR.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_Dbl.cu
    ${HPSHARK_INST_DIR}/SharkExplicitInstantiate_SharkNTT_Primitives_Dbf.cu
)

add_library(HpSharkFloatLib STATIC)

target_sources(HpSharkFloatLib PRIVATE
    Instantiation/HpSharkFloat_Conversions.inc
    Instantiation/HpSharkNewton.inc
    Instantiation/HpSharkReference.inc
    Instantiation/NewtonGpuLoop.inc
    Instantiation/ReferenceGpuLoop.inc
    Instantiation/SharkNTT_Primitives.inc
    Instantiation/Slots.inc
    ../FractalSharkPlatform/Common/VectorInstantiations.inc
    Logging.cpp
    OrbitDevice.h
    OrbitRecurrence_cu.h
    DirectConvolutionSession.h
    DirectConvolutionSession_cu.h
    DirectConvolution.cuh
    DirectConvolutionReference.cu
    DirectConvolutionNewton.cu
    FractalViewPresets.cpp
    HighPrecision.cpp
    LAParameters.cpp
    MpirComplex.cpp
    MpirOrbitEval.cpp
    NewtonProgress.h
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
        WorkaroundVcxAnnoyingCudaBug.cpp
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
