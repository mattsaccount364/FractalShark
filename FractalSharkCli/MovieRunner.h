#pragma once

#include "MovieJob.h"
#include "RenderToPng.h"

#include <functional>

namespace FractalShark::Cli {
struct MovieRenderSettings {
    RenderRequest Request;
    std::filesystem::path Palette;
    std::optional<uint32_t> PaletteDepth;
};

// The caller resolves render options before workers start or change directories.
int RunMovie(const std::filesystem::path &directory,
             const std::filesystem::path &configuration,
             GpuMode gpuMode,
             uint64_t commitCapBytes,
             const std::function<MovieRenderSettings(const MovieConfig &)> &buildSettings);
} // namespace FractalShark::Cli
