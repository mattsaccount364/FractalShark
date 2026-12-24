// FractalShark - Linux GUI entry point.

#include "ConsoleLog.h"
#include "CrashHandler.h"
#include "Environment.h"
#include "Exceptions.h"
#include "LinuxMainWindow.h"
#include "LinuxSplashWindow.h"
#include "heap_allocator/include/HeapCpp.h"

#include <X11/Xlib.h>

#include <exception>
namespace FractalShark::Linux {

int
RunApplication(int /*argc*/, char ** /*argv*/)
{
    FractalShark::Platform::RegisterHeapCleanup();
    FractalShark::Platform::CrashHandler::Install();

    // Xlib functions are touched from both the GUI thread and the GL presentation path.
    // This must happen before any other Xlib call.
    try {
        if (XInitThreads() == 0) {
            throw FractalSharkSeriousException("XInitThreads failed");
        }

        FractalShark::Linux::SplashWindow splash;
        splash.Start();

        return FractalShark::Linux::RunMainWindow([&splash] { splash.Stop(); });
    } catch (const std::exception &exception) {
        FractalShark::Log::WriteException("FractalShark", exception, __FILE__, __LINE__);
        return 1;
    }
}

} // namespace FractalShark::Linux

// OS process entry point.
int
main(int argc, char **argv)
{
    return FractalShark::Linux::RunApplication(argc, argv);
}
