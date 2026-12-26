cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures for local builds")
endif()

project(FractalShark LANGUAGES CXX CUDA)

if(WIN32)
    enable_language(RC)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA configuration
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

# Warnings (CXX only — nvcc doesn't support these flags)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall>
                    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)

add_subdirectory(FractalSharkPlatform)
add_subdirectory(HpSharkFloatLib)
add_subdirectory(FractalSharkLib)
add_subdirectory(FractalSharkGpuLib)
add_subdirectory(HpSharkFloatTestLib)
add_subdirectory(HpSharkFloatTest)
add_subdirectory(FractalSharkTest)
add_subdirectory(FractalSharkCli)

if(UNIX AND NOT APPLE)
    add_subdirectory(FractalSharkLinux)
endif()

# Only the shared library needs the header on Linux. Each Windows resource also embeds its
# executable's name. configure_file keeps the header timestamp when the contents are unchanged.
function(fractalshark_version target)
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/version/${target}")
    add_custom_target(${target}Version
        COMMAND "${CMAKE_COMMAND}" "-DProgram=${target}" "-DOutput=${directory}/BuildVersion.h"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/FractalShark/BuildVersion.cmake"
        BYPRODUCTS "${directory}/BuildVersion.h" VERBATIM)
    add_dependencies(${target} ${target}Version)
    target_include_directories(${target} PRIVATE "${directory}")
    if(WIN32 AND NOT target STREQUAL "FractalSharkLib")
        target_sources(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/FractalShark/Version.rc")
    endif()
endfunction()

fractalshark_version(FractalSharkLib)
if(WIN32)
    foreach(target FractalSharkCli FractalSharkTest FractalSharkCudaTest HpSharkFloatTest)
        fractalshark_version(${target})
    endforeach()
endif()
