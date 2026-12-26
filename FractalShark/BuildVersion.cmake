# Run at build time so a checkout or version edit updates incremental builds.
file(READ "${CMAKE_CURRENT_LIST_DIR}/../VERSION.txt" Version)
string(STRIP "${Version}" Version)
if(NOT Version MATCHES "^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$")
    message(FATAL_ERROR "VERSION.txt must contain a major.minor version")
endif()
if(CMAKE_MATCH_1 GREATER 65535 OR CMAKE_MATCH_2 GREATER 65535)
    message(FATAL_ERROR "Version components must fit in Windows version fields")
endif()
string(REPLACE "." "," Fields "${Version}")
set(Revision "unknown")
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../.git")
    execute_process(COMMAND git rev-parse --verify HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/.."
        OUTPUT_VARIABLE Revision OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()
configure_file("${CMAKE_CURRENT_LIST_DIR}/BuildVersion.h.in" "${Output}" @ONLY)
