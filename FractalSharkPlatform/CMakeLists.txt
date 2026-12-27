add_library(FractalSharkPlatform STATIC)

target_sources(FractalSharkPlatform PRIVATE
    Common/ConsoleLog.cpp
    Common/TaskWorkers.cpp
    Common/TaskWorkers.h
    Common/MoviePlatform.cpp
)

if(WIN32)
    target_sources(FractalSharkPlatform PRIVATE
        ../FractalSharkWin32/MoviePlatformWin32.cpp
        ../FractalSharkWin32/WaitCursorWin32.cpp
        ../FractalSharkWin32/EnvironmentWin32.cpp
        ../FractalSharkWin32/WindowDpi.h
        ../FractalSharkWin32/CrashHandlerWin32.cpp
        ../FractalSharkWin32/JobObjectWin32.cpp
        ../FractalSharkWin32/LocalIpcTransportWin32.cpp
        ../FractalSharkWin32/NativeOpenGLContextWin32.cpp
    )
    find_package(OpenGL REQUIRED COMPONENTS OpenGL)
    target_link_libraries(FractalSharkPlatform PUBLIC OpenGL::GL)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(FRACTALSHARK_IMAGINA_FIXTURES
        "View0.im|0"
        "View5.im|5"
        "View14.im|14"
        "View15.im|15"
        "View19.im|19"
        "ViewEasy1.im|none"
    )

    function(fractalshark_bytes_for_file output_var file_path)
        file(READ "${file_path}" fixture_hex HEX)
        string(LENGTH "${fixture_hex}" fixture_hex_len)
        math(EXPR byte_count "${fixture_hex_len} / 2")

        set(bytes "")
        if(byte_count GREATER 0)
            math(EXPR last_byte "${byte_count} - 1")
            foreach(byte_index RANGE 0 ${last_byte})
                math(EXPR hex_index "${byte_index} * 2")
                math(EXPR column "${byte_index} % 16")
                string(SUBSTRING "${fixture_hex}" ${hex_index} 2 byte_hex)
                if(column EQUAL 0)
                    string(APPEND bytes "\n    ")
                endif()
                string(APPEND bytes "std::byte{0x${byte_hex}}, ")
            endforeach()
        endif()

        set(${output_var} "${bytes}" PARENT_SCOPE)
    endfunction()

    set(FRACTALSHARK_EMBEDDED_IMAGINA_SOURCE
        "${CMAKE_CURRENT_BINARY_DIR}/EmbeddedImaginaFixturesLinux.cpp")
    set(generated_source "#include \"Environment.h\"\n\n#include <array>\n\nnamespace FractalShark::Linux {\n\n")

    list(LENGTH FRACTALSHARK_IMAGINA_FIXTURES fixture_count)
    math(EXPR last_fixture "${fixture_count} - 1")

    foreach(fixture_index RANGE 0 ${last_fixture})
        list(GET FRACTALSHARK_IMAGINA_FIXTURES ${fixture_index} fixture_record)
        string(REPLACE "|" ";" fixture_fields "${fixture_record}")
        list(GET fixture_fields 0 fixture_name)
        string(MAKE_C_IDENTIFIER "${fixture_name}" fixture_symbol)
        set(fixture_path "${CMAKE_SOURCE_DIR}/FromImagina/${fixture_name}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fixture_path}")
        fractalshark_bytes_for_file(fixture_bytes "${fixture_path}")
        string(APPEND generated_source
            "alignas(16) const std::byte k${fixture_symbol}Bytes[] = {${fixture_bytes}\n};\n\n")
    endforeach()

    string(APPEND generated_source
        "struct ImaginaFixtureResource {\n"
        "    std::wstring_view name;\n"
        "    std::span<const std::byte> bytes;\n"
        "};\n\n"
        "const std::array<FractalShark::Platform::ImaginaFixtureInfo, ${fixture_count}> kImaginaFixtureInfos{{\n")

    foreach(fixture_index RANGE 0 ${last_fixture})
        list(GET FRACTALSHARK_IMAGINA_FIXTURES ${fixture_index} fixture_record)
        string(REPLACE "|" ";" fixture_fields "${fixture_record}")
        list(GET fixture_fields 0 fixture_name)
        list(GET fixture_fields 1 fixture_preset)
        if(fixture_preset STREQUAL "none")
            set(preset_expr "std::nullopt")
        else()
            set(preset_expr "size_t{${fixture_preset}}")
        endif()
        string(APPEND generated_source "    {L\"${fixture_name}\", ${preset_expr}},\n")
    endforeach()

    string(APPEND generated_source
        "}};\n\n"
        "const std::array<ImaginaFixtureResource, ${fixture_count}> kImaginaFixtureResources{{\n")

    foreach(fixture_index RANGE 0 ${last_fixture})
        list(GET FRACTALSHARK_IMAGINA_FIXTURES ${fixture_index} fixture_record)
        string(REPLACE "|" ";" fixture_fields "${fixture_record}")
        list(GET fixture_fields 0 fixture_name)
        string(MAKE_C_IDENTIFIER "${fixture_name}" fixture_symbol)
        string(APPEND generated_source
            "    {L\"${fixture_name}\", std::span<const std::byte>{k${fixture_symbol}Bytes}},\n")
    endforeach()

    string(APPEND generated_source
        "}};\n\n"
        "} // namespace FractalShark::Linux\n\n"
        "std::span<const FractalShark::Platform::ImaginaFixtureInfo>\n"
        "FractalShark::Platform::GetEmbeddedImaginaFixtureInfos()\n"
        "{\n"
        "    return FractalShark::Linux::kImaginaFixtureInfos;\n"
        "}\n\n"
        "std::optional<FractalShark::Platform::EmbeddedResourceView>\n"
        "FractalShark::Platform::FindEmbeddedImaginaFixture(std::wstring_view name)\n"
        "{\n"
        "    for (const auto &resource : FractalShark::Linux::kImaginaFixtureResources) {\n"
        "        if (resource.name == name) {\n"
        "            return EmbeddedResourceView{resource.name, resource.bytes};\n"
        "        }\n"
        "    }\n"
        "    return std::nullopt;\n"
        "}\n")

    file(WRITE "${FRACTALSHARK_EMBEDDED_IMAGINA_SOURCE}" "${generated_source}")

    target_sources(FractalSharkPlatform PRIVATE
        ../FractalSharkLinux/MoviePlatformLinux.cpp
        ../FractalSharkLinux/WaitCursorLinux.cpp
        ../FractalSharkLinux/EnvironmentLinux.cpp
        ../FractalSharkLinux/CrashHandlerLinux.cpp
        ../FractalSharkLinux/JobObjectLinux.cpp
        ../FractalSharkLinux/LocalIpcTransportLinux.cpp
        ../FractalSharkLinux/NativeOpenGLContextLinux.cpp
        "${FRACTALSHARK_EMBEDDED_IMAGINA_SOURCE}"
    )
    find_package(X11 REQUIRED)
    # OpenGL::GL supplies GLX via libGL or the GLVND pair. The separate
    # OpenGL::GLX target requires GLVND development libraries, even when
    # FindOpenGL reports the GLX component on a legacy libGL installation.
    find_package(OpenGL REQUIRED)
    target_link_libraries(FractalSharkPlatform PUBLIC X11::X11 OpenGL::GL ${CMAKE_DL_LIBS})
else()
    message(FATAL_ERROR "FractalSharkPlatform supports only Windows and Linux.")
endif()

target_include_directories(FractalSharkPlatform PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/Common
)

# GMP (MPIR on Windows, GMP on Linux — Environment.h pulls in the header)
find_library(GMP_LIBRARY gmp REQUIRED)
target_link_libraries(FractalSharkPlatform PUBLIC ${GMP_LIBRARY})
