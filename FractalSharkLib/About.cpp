#include "stdafx.h"
#include "About.h"
#include "BuildVersion.h"
#include "Environment.h"

#include <sstream>

namespace FractalShark {

std::string_view
ApplicationVersion() noexcept
{
    return FRACTALSHARK_VERSION;
}

std::string_view
BuildRevision() noexcept
{
    return FRACTALSHARK_REVISION;
}

namespace {
std::string
CudaVersion(int version)
{
    // CUDA encodes API versions as 1000 * major + 10 * minor.
    if (!version)
        return "unavailable";
    return std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
}

std::string
BuildDescription()
{
    std::ostringstream text;
    text << Platform::PlatformName();
#if defined(_M_X64) || defined(__x86_64__)
    text << " x64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    text << " arm64";
#endif
#if defined(NDEBUG) || (defined(_MSC_VER) && !defined(_DEBUG))
    text << " Release";
#else
    text << " Debug";
#endif
#if defined(__clang__)
    text << "   /   Clang " << __clang_major__ << '.' << __clang_minor__ << '.' << __clang_patchlevel__;
#elif defined(_MSC_VER)
    text << "   /   MSVC " << _MSC_VER / 100 << '.' << _MSC_VER % 100;
#elif defined(__GNUC__)
    text << "   /   GCC " << __VERSION__;
#endif
    return text.str();
}
} // namespace

AboutInfo
BuildAboutInfo(const GpuDiagnostics &gpu, bool disabled, bool bypassed)
{
    std::ostringstream text;
    text << "Build: " << BuildDescription() << "\nCommit: " << BuildRevision()
         << "\nCPU: " << Platform::LogicalProcessorCount() << " logical processors";
    if (!gpu.Device.empty()) {
        constexpr uint64_t bytesPerMiB = 1024 * 1024;
        text << "\nGPU: " << gpu.Device << "\nCompute capability: " << gpu.Major << '.' << gpu.Minor
             << "   /   VRAM: " << gpu.MemoryBytes / bytesPerMiB << " MiB";
    }
    text << "\nCUDA: "
         << (disabled   ? "disabled"
             : bypassed ? "unavailable (CPU fallback)"
                        : "available");
    if (!disabled) {
        text << "\nCUDA runtime: " << CudaVersion(gpu.RuntimeVersion)
             << "   /   Driver API: " << CudaVersion(gpu.DriverVersion);
    }
    return {"FractalShark " + std::string(ApplicationVersion()), text.str()};
}

std::string
AboutInfo::ClipboardText() const
{
    return Title + "\n" + Diagnostics;
}

} // namespace FractalShark
