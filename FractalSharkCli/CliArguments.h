#pragma once
#include "BatchCompletion.h"
#include "MovieRunner.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitStorage.h"
#include <iosfwd>
#include <string_view>
#include <vector>

namespace FractalShark::Cli {
enum class ViewSource { None, Builtin, LocationsFile, Direct };
enum class CliMode { SingleShot, Server, Client };

constexpr int ConsoleWidth = 80;
constexpr int ConsoleHeight = 40;

struct CliArgs {
    int Width = 1024;
    int Height = 768;
    bool WidthSet = false;
    bool HeightSet = false;

    CliMode Mode = CliMode::SingleShot;
    std::string Endpoint;
    bool Shutdown = false;
    std::string BatchPath;
    bool BatchSet = false;
    bool SkipExisting = false;
    std::string MovieDirectory;
    std::string MovieConfiguration;

    ViewSource Source = ViewSource::None;
    size_t BuiltinView = 0;
    std::string LocationsFile;
    size_t LocationIndex = SIZE_MAX; // SIZE_MAX => use last record
    std::string CenterX, CenterY, Zoom;

    uint64_t Iterations = 0;              // 0 => unspecified (parser rejects 0)
    uint32_t Antialiasing = 0;            // 0 => unspecified (parser rejects 0)
    uint64_t CommitCapBytes = UINT64_MAX; // UINT64_MAX => unlimited
    GpuMode GpuRuntimeMode = GpuMode::Auto;

    std::string RenderAlgorithm;
    std::string FormulaFile;
    std::string FormulaMode;
    std::string PerturbationAlg; // empty => unspecified
    bool ClearReferenceOrbits = false;
    bool AllowHierarchicalRestart{};
    std::optional<uint64_t> ReferencePrecision;
    std::optional<RefOrbitGuard> HierarchicalGuard;
    std::optional<RefOrbitStorageMode> Storage;
    std::optional<LAParameters::Grouping> LAGrouping;
    std::optional<LAParameters::Storage> LAStorage;
    std::optional<LAParameters::Acceptance> LAAcceptance;
    std::string PaletteMapFile;
    std::optional<uint32_t> PaletteDepth;

    std::string OutFile;

    bool ListRenderAlgorithms = false;
    bool Console = false;
    bool Color = false;
    bool Quiet = false;
    bool Help = false;
};

void PrintRenderAlgorithms(std::string_view indent);
void PrintUsage();
std::optional<RenderAlgorithm> ParseRenderAlgorithm(const std::string &name);
bool ParseUint64(const char *s, uint64_t &out);
bool ParseInt(const char *s, int &out);
bool ParsePaletteDepth(const char *s, uint32_t &out);
bool ParseArgs(int argc, char *argv[], CliArgs &a, std::ostream &errorOut);
bool ValidateRenderArgs(const CliArgs &args, std::string &error, bool fromClient);
bool ValidateShutdownArgs(const CliArgs &args, std::string &error);
bool ValidateBatchArgs(const CliArgs &args, std::string &error);
bool ValidateServerArgs(const CliArgs &args, std::string &error);
int BuildRenderRequest(const CliArgs &args,
                       RenderRequest &req,
                       std::string &error,
                       int defaultWidth,
                       int defaultHeight,
                       uint64_t commitCapBytes);
int ExecuteRenderRequest(const CliArgs &args,
                         const RenderRequest &req,
                         Fractal &fractal,
                         std::ostream &out,
                         std::ostream &errorOut,
                         std::future<SaveResult> *pngCompletion);
PendingBatchResult ExecuteBatchImage(const std::vector<std::string> &arguments,
                                     Fractal &fractal,
                                     int defaultWidth,
                                     int defaultHeight,
                                     uint64_t commitCapBytes,
                                     bool serverMode);
int RunBatch(const CliArgs &args);
bool ParseArgs(const std::vector<std::string> &arguments, CliArgs &args, std::ostream &error);
MovieRenderSettings BuildMovieSettings(const MovieConfig &config, uint64_t commitCapBytes);
} // namespace FractalShark::Cli
