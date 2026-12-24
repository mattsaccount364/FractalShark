add_executable(FractalSharkCli
    main.cpp
    RenderSettings.cpp
    BatchRunner.cpp
    CliArguments.cpp
    MoviePath.cpp
    ViewInput.cpp
    LocalIpc.cpp
    BatchFile.cpp
    BatchCompletion.cpp
    MovieJob.cpp
    MovieRunner.cpp
    MovieVideo.cpp
)


target_include_directories(FractalSharkCli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/FractalSharkLib
    ${CMAKE_SOURCE_DIR}/HpSharkFloatLib
    ${CMAKE_SOURCE_DIR}/FractalSharkGpuLib
)

target_link_libraries(FractalSharkCli PRIVATE FractalSharkLib FractalSharkGpuLib FractalSharkPlatform)
