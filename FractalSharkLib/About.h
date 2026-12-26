#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace FractalShark {

// Snapshot written by the initialization thread and read only after it joins.
// DriverVersion is the CUDA API supported by the driver, not the display driver package.
struct GpuDiagnostics {
    std::string Device;
    uint64_t MemoryBytes{};
    int Major{};
    int Minor{};
    int RuntimeVersion{};
    int DriverVersion{};
};

std::string_view ApplicationVersion() noexcept;
std::string_view BuildRevision() noexcept;

struct AboutInfo {
    static constexpr auto Description = "High-performance Mandelbrot rendering";
    static constexpr auto Credit = "Matthew Renzelmann   /   GNU GPL v3";
    static constexpr auto Acknowledgments =
        "With thanks to the developers of FractalZoomer, Imagina, Fractadyne, and Kalles Fraktaler.";
    static constexpr auto Project = "https://github.com/mattsaccount364/FractalShark";
    static constexpr auto Issues = "https://github.com/mattsaccount364/FractalShark/issues";

    std::string Title;
    std::string Diagnostics;
    std::string ClipboardText() const;
};

AboutInfo BuildAboutInfo(const GpuDiagnostics &gpu, bool disabled, bool bypassed);

} // namespace FractalShark
