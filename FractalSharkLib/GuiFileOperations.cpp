#include "stdafx.h"

#include "GuiFileOperations.h"

#include "ConsoleLog.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "RecommendedSettings.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <filesystem>

namespace FractalShark {
namespace {

bool
HasPathExtension(std::string_view filename)
{
    const size_t slash = filename.find_last_of("/\\");
    const size_t dot = filename.find_last_of('.');
    return dot != std::string_view::npos && (slash == std::string_view::npos || dot > slash);
}

bool
HasPathExtension(std::wstring_view filename)
{
    const size_t slash = filename.find_last_of(L"/\\");
    const size_t dot = filename.find_last_of(L'.');
    return dot != std::wstring_view::npos && (slash == std::wstring_view::npos || dot > slash);
}

void
LowercaseAscii(std::string &value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
}

} // namespace

std::string
MakeTimestampedOutputStem()
{
    std::time_t now = std::time(nullptr);
    const auto localTime = Platform::LocalTime(now);

    char buffer[64];
    std::snprintf(buffer,
                  sizeof(buffer),
                  "output_%04d_%02d_%02d_%02d_%02d_%02d",
                  localTime.tm_year + 1900,
                  localTime.tm_mon + 1,
                  localTime.tm_mday,
                  localTime.tm_hour,
                  localTime.tm_min,
                  localTime.tm_sec);
    return std::string(buffer);
}

std::string
AppendExtensionIfMissing(std::string filename, std::string_view extension)
{
    if (filename.empty() || extension.empty() || HasPathExtension(filename)) {
        return filename;
    }
    filename.append(extension);
    return filename;
}

std::wstring
AppendExtensionIfMissing(std::wstring filename, std::wstring_view extension)
{
    if (filename.empty() || extension.empty() || HasPathExtension(filename)) {
        return filename;
    }
    filename.append(extension);
    return filename;
}

std::vector<std::filesystem::path>
FindReferenceOrbitFiles(const std::filesystem::path &directory, size_t maximumCount)
{
    struct Candidate {
        std::filesystem::path Path;
        std::string SortKey;
    };
    std::vector<Candidate> candidates;
    for (const std::filesystem::directory_entry &entry :
         std::filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        std::string extension = entry.path().extension().string();
        LowercaseAscii(extension);
        if (extension == ".im") {
            auto key = entry.path().filename().string();
            LowercaseAscii(key);
            candidates.push_back({entry.path(), std::move(key)});
        }
    }
    // Preserve the case-insensitive ordering and apply the menu limit after sorting.
    std::sort(candidates.begin(), candidates.end(), [](const Candidate &left, const Candidate &right) {
        return left.SortKey < right.SortKey;
    });
    const size_t count = std::min(maximumCount, candidates.size());
    std::vector<std::filesystem::path> files;
    files.reserve(count);
    for (size_t index = 0; index < count; ++index)
        files.push_back(std::move(candidates[index].Path));
    return files;
}

void
SaveFractalOutput(Fractal &fractal, FractalOutputFile type, std::wstring filename)
{
    if (auto *pool = fractal.GetRenderPool()) {
        pool->Drain();
    }
    switch (type) {
        case FractalOutputFile::CurrentImage:
            if (fractal.SaveReferenceOrbitImage(filename))
                return;
            fractal.SaveCurrentFractal(std::move(filename), true, SaveOverwritePolicy::ReplaceExisting);
            return;
        case FractalOutputFile::HighResolutionImage:
            fractal.SaveHiResFractal(std::move(filename), SaveOverwritePolicy::ReplaceExisting);
            return;
        case FractalOutputFile::IterationsText:
            fractal.SaveItersAsText(std::move(filename), SaveOverwritePolicy::ReplaceExisting);
            return;
    }
    throw FractalSharkSeriousException("Unknown fractal output type");
}

void
SaveReferenceOrbit(Fractal &fractal, CompressToDisk compression, std::wstring filename)
{
    fractal.EnqueueMutation("save reference orbit",
                            [compression, filename = std::move(filename)](Fractal &f) {
                                f.SaveRefOrbit(compression, filename);
                            });
}

void
DiffReferenceOrbits(Fractal &fractal, std::wstring output, std::wstring first, std::wstring second)
{
    fractal.EnqueueMutation(
        "diff reference orbits",
        [output = std::move(output), first = std::move(first), second = std::move(second)](Fractal &f) {
            f.DiffRefOrbits(CompressToDisk::MaxCompressionImagina, output, first, second);
        });
}

void
LoadReferenceOrbit(Fractal &fractal,
                   CompressToDisk compression,
                   ImaginaSettings settings,
                   std::wstring filename)
{
    fractal.EnqueueCommand("load reference orbit",
                           [compression, settings, filename = std::move(filename)](Fractal &f) {
                               RecommendedSettings recommended{};
                               f.LoadRefOrbit(&recommended, compression, settings, filename);
                               if (recommended.GetRenderAlgorithm() == RenderAlgorithmEnum::AUTO) {
                                   if (!f.SetRenderAlgorithm(recommended.GetRenderAlgorithm()))
                                       throw FractalSharkSeriousException(
                                           "Failed to restore the reference-orbit render algorithm");
                                   FractalShark::Log::LogLine(__FILE__, __LINE__)
                                       << "[Imagina] Restored Auto. The next frame uses "
                                       << f.GetRenderAlgorithmName() << ".";
                               }
                           });
}

} // namespace FractalShark
