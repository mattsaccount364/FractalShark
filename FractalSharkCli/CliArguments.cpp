#include "stdafx.h"

#include "About.h"
#include "CliArguments.h"
#include "FractalPalette.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitCalc.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace FractalShark::Cli {

void
PrintRenderAlgorithms(std::string_view indent)
{
    for (const auto &algorithm : RenderAlgorithms) {
        if (FractalShark::IsCliRenderAlgorithm(algorithm)) {
            std::cout << indent << algorithm.AlgorithmStr << "\n";
        }
    }
}

void
PrintUsage()
{
    std::cout
        << "FractalSharkCli " << ApplicationVersion() << " — headless Mandelbrot renderer\n"
        << "Commit: " << BuildRevision()
        << "\n"
           "\n"
           "Usage:\n"
           "  FractalSharkCli --render-algorithm NAME [--out FILE.png] [--console] [--color]\n"
           "                  [--width W --height H]\n"
           "                  {--builtin-view N |\n"
           "                   --locations FILE [--location-index N] |\n"
           "                   --center-x X --center-y Y --zoom Z}\n"
           "                  [--iterations N] [--antialiasing N]\n"
           "                  [--perturbation-alg NAME] [--palette-map FILE] [--palette-depth BITS]\n"
           "                  [--reference-precision auto|BITS] [--adaptive-guard-bits auto|off|BITS]\n"
           "                  [--clear-reference-orbits] [--allow-adaptive-restart]\n"
           "                  [--commit-cap-bytes N]\n"
           "                  [--no-gpu]\n"
           "                  [--quiet]\n"
           "\n"
           "  FractalSharkCli --server [--endpoint NAME] [--width W --height H]\n"
           "                   [--commit-cap-bytes N] [--no-gpu] [--quiet]\n"
           "  FractalSharkCli --connect [--endpoint NAME] <the render arguments above>\n"
           "  FractalSharkCli --connect --endpoint NAME --shutdown\n"
           "  FractalSharkCli [--connect [--endpoint NAME]] --batch FILE [--clear-reference-orbits] "
           "[--skip-existing]\n"
           "  FractalSharkCli --movie JOBDIR [--movie-config FILE]\n"
           "                  [--no-gpu] [--commit-cap-bytes N]\n"
           "\n"
           "  FractalSharkCli --list-render-algorithms\n"
           "  FractalSharkCli --version\n"
           "  FractalSharkCli --help\n"
           "\n"
           "The default endpoint is per-user: a Windows named pipe or a Unix-domain\n"
           "socket. Use --endpoint to select a different local endpoint. The server\n"
           "process stays in the foreground and handles requests in FIFO order.\n"
           "\n"
           "Server and batch mode:\n"
           "  --server          Keep the renderer alive and serve local client requests\n"
           "  --connect         Send a render, batch, or shutdown request to the server\n"
           "  --endpoint NAME   Local endpoint string (default: per-user endpoint)\n"
           "                    Windows accepts a pipe name or a full named-pipe path;\n"
           "                    Linux accepts a socket name or a socket path\n"
           "  --shutdown        Stop the server (requires --connect)\n"
           "  --skip-existing   Skip existing PNG outputs before batch rendering or IPC\n"
           "  --batch FILE      Read a batch file; put render options in its image sections\n"
           "  --movie JOBDIR    Create or resume a standalone zoom movie\n"
           "  --movie-config FILE  Movie INI (required only when creating a job)\n"
           "                    Writes resumable NVENC video to movie.ts\n"
           "                    Pause with Ctrl+C or hold Ctrl+Alt for three seconds on the desktop\n"
           "\n"
           "View and image dimensions:\n"
           "  --width W         Output width in pixels: integer 1-2147483647 (default: 1024)\n"
           "  --height H        Output height in pixels: integer 1-2147483647 (default: 768)\n"
           "                    Saved locations supply dimensions unless overridden;\n"
           "                    client defaults come from the server's startup dimensions\n"
           "                    Console-only output defaults to 80x40 if neither is set\n"
           "  --builtin-view N  Non-negative preset index; built-in presets are 0-36\n"
           "                    Other indices select the standard view (preset 0)\n"
           "  --locations FILE  Read a saved-location file containing view records\n"
           "  --location-index N\n"
           "                    Zero-based record index into --locations (default: last record)\n"
           "                    Must be within the records present in the file\n"
           "  --center-x X      High-precision real decimal coordinate (e.g. -0.75)\n"
           "  --center-y Y      High-precision imaginary decimal coordinate (e.g. 0.1)\n"
           "  --zoom Z          Positive high-precision decimal zoom (e.g. 1.0e10000)\n"
           "                    Specify --center-x, --center-y, and --zoom together\n"
           "                    Decimal exponents may use e, E, or @\n"
           "\n"
           "Rendering:\n"
           "  --orbit-storage uncompressed|lossy-rc|lossless-fma|lossless-fma-bitmap|\n"
           "                  lossless-fixed-bitmap   Per-pixel orbit (default uncompressed)\n"
           "                                         Unsupported renderers use uncompressed\n"
           "  --la-storage dense|deduplicated        LA v2/v3 row storage (default dense)\n"
           "                        FMA is the default. Fixed point can use fewer bytes\n"
           "  --la-acceptance standard|relaxed\n"
           "  --la-grouping fine|medium|compact      LA v2/v3 step size (default fine)\n"
           "  --render-algorithm NAME\n"
           "                    Required per-pixel algorithm; valid case-sensitive names:\n";
    PrintRenderAlgorithms("                      ");
    std::cout << "                    AutoSelect chooses the per-pixel algorithm automatically\n"
                 "  --formula-mode direct|perturbation    Default direct, requires --formula\n"
                 "  --formula FILE    Required with GpuAutoCustom, Gpu1x32Custom, Gpu2x32Custom or "
                 "Gpu1x64Custom (single render only)\n"
                 "  --iterations N    Maximum iterations: integer 1-18446744073709551615\n"
                 "                    Omit to use the view's iteration count\n"
                 "  --antialiasing N  Supersampling factor per dimension: 1, 2, 3, or 4\n"
                 "                    These give 1, 4, 9, or 16 samples per pixel\n"
                 "                    Integers up to 4294967295 are accepted; values above 4\n"
                 "                    are capped at 4, except 4294967295 retains the current factor\n"
                 "                    Omit to use the view's antialiasing factor\n"
                 "  --commit-cap-bytes N\n"
                 "                    Reference memory commit cap: integer 0-18446744073709551615\n"
                 "                    Default: 18446744073709551615 (unlimited)\n"
                 "                    For --connect requests, set this on --server instead\n"
                 "  --no-gpu          Disable CUDA (single-shot or server startup option)\n"
                 "\n"
                 "Reference orbits:\n"
                 "  --perturbation-alg NAME\n"
                 "                    Select reference generation; valid case-sensitive names:\n";
    for (const auto &algorithm : FractalShark::RefOrbitBackendPolicy::Catalog()) {
        std::cout << "                      " << algorithm.Name << "\n";
    }
    std::cout
        << FractalShark::RefOrbitBackendPolicy::Description()
        << "  --reference-precision auto|BITS\n"
           "                    Base precision for new references. Zero also selects Auto.\n"
           "  --adaptive-guard-bits auto|off|BITS\n"
           "                    Widen Hierarchical arithmetic only. Auto respects explicit base "
           "precision.\n"
           "                    Custom bits round up to whole limbs. Zero turns guards off.\n"
        << "  --allow-adaptive-restart\n"
           "                    Allow an ordinary rebuild if Hierarchical fails (default is to fail)\n"
           "  --clear-reference-orbits\n"
           "                    Clear all cached reference orbits before each render\n"
           "                    Combine with --perturbation-alg GPU to force GPU recalculation\n"
           "                    With --batch, force clearing before every image\n"
           "\n"
           "Output:\n"
           "  --out FILE.png    Write a PNG image (required unless --console is given)\n"
           "  --console         Print ASCII art to stdout (can combine with --out)\n"
           "  --color           Use ANSI 256-color for console output (implies --console)\n"
           "  --palette-map FILE\n"
           "                    Load Fractal Zoomer RGB8 triplets; blank, #, and // lines are ignored\n"
           "                    (the first three values per row are clamped to 0-255)\n"
           "  --palette-depth BITS\n"
           "                    Palette resolution in bits; valid values: ";
    for (size_t index = 0; index < FractalPalette::PaletteDepths.size(); ++index) {
        if (index != 0) {
            std::cout << ", ";
        }
        std::cout << FractalPalette::PaletteDepths[index];
    }
    std::cout << " (default: " << FractalPalette::DefaultPaletteDepth
              << ")\n"
                 "  --quiet           Suppress progress and rendering details\n"
                 "  Successful renders print the GUI rendering-details report.\n"
                 "\n"
                 "Information:\n"
                 "  --list-render-algorithms\n"
                 "                    Print all valid --render-algorithm names, one per line\n"
                 "  --version         Print the application version and exit\n"
                 "  --help, -h        Print this help\n"
                 "\n"
                 "Movie paths:\n"
                 "  Follow [movie] with ordered [keyframe NAME] sections. Give center-x, center-y,\n"
                 "  zoom and iterations, or locations and a zero-based location-index. Use frames\n"
                 "  on a destination to set the incoming duration, including for pans and holds.\n"
                 "  Otherwise zoom-per-frame sets timing. Resume using --movie JOBDIR alone.\n\n"
                 "Batch files:\n"
                 "  Batch files use [defaults] and named [image NAME] sections with key = value\n"
                 "  render options. Batch summaries include render and CLI image times.\n"
                 "  Algorithm names and palette depths use the same choices listed above.\n"
                 "  Algorithm names are case-sensitive. The boolean keys console, color, quiet,\n"
                 "  reference-precision and adaptive-guard-bits accept the same values as above.\n"
                 "  allow-adaptive-restart and clear-reference-orbits accept true or false.\n"
                 "  Use perturbation-alg = GPU and clear-reference-orbits = true in batch sections.\n"
                 "  The command-line clearing flag overrides clear-reference-orbits = false.\n";
}

std::optional<RenderAlgorithm>
ParseRenderAlgorithm(const std::string &name)
{
    for (const auto &algorithm : RenderAlgorithms) {
        if (FractalShark::IsCliRenderAlgorithm(algorithm) && name == algorithm.AlgorithmStr) {
            return algorithm;
        }
    }
    return std::nullopt;
}

bool
ParseUint64(const char *s, uint64_t &out)
{
    if (!s || !*s || s[0] == '-')
        return false;
    char *end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno || !end || *end != '\0')
        return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool
ParseSizeT(const char *s, size_t &out)
{
    uint64_t v;
    if (!ParseUint64(s, v) || v > std::numeric_limits<size_t>::max())
        return false;
    out = static_cast<size_t>(v);
    return true;
}

bool
ParseInt(const char *s, int &out)
{
    uint64_t v;
    if (!ParseUint64(s, v))
        return false;
    if (v > static_cast<uint64_t>(INT32_MAX))
        return false;
    out = static_cast<int>(v);
    return true;
}

bool
ParsePaletteDepth(const char *s, uint32_t &out)
{
    uint64_t depth;
    if (!ParseUint64(s, depth) || depth > UINT32_MAX) {
        return false;
    }

    const auto it =
        std::find(FractalPalette::PaletteDepths.begin(), FractalPalette::PaletteDepths.end(), depth);
    if (it == FractalPalette::PaletteDepths.end()) {
        return false;
    }

    out = static_cast<uint32_t>(depth);
    return true;
}

// Returns true on success, false on error (message already printed).
bool
ParseArgs(int argc, char *argv[], CliArgs &a, std::ostream &errorOut)
{
    auto expectValue = [&](int &i, const char *flag) -> const char * {
        if (i + 1 >= argc) {
            errorOut << "error: " << flag << " requires an argument\n";
            return nullptr;
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--movie" || arg == "--movie-config") {
            const auto value = expectValue(i, argv[i]);
            if (!value || !*value) {
                return false;
            }
            auto &destination = arg == "--movie" ? a.MovieDirectory : a.MovieConfiguration;
            if (!destination.empty()) {
                errorOut << "error: duplicate movie option\n";
                return false;
            }
            destination = value;
        } else if (arg == "--help" || arg == "-h") {
            a.Help = true;
        } else if (arg == "--list-render-algorithms") {
            a.ListRenderAlgorithms = true;
        } else if (arg == "--server") {
            if (a.Mode == CliMode::Client) {
                errorOut << "error: --server and --connect cannot be combined\n";
                return false;
            }
            a.Mode = CliMode::Server;
        } else if (arg == "--connect") {
            if (a.Mode == CliMode::Server) {
                errorOut << "error: --server and --connect cannot be combined\n";
                return false;
            }
            a.Mode = CliMode::Client;
        } else if (arg == "--endpoint") {
            auto v = expectValue(i, "--endpoint");
            if (!v)
                return false;
            a.Endpoint = v;
        } else if (arg == "--shutdown") {
            a.Shutdown = true;
        } else if (arg == "--skip-existing") {
            a.SkipExisting = true;
        } else if (arg == "--batch") {
            auto v = expectValue(i, "--batch");
            if (!v)
                return false;
            a.BatchPath = v;
            a.BatchSet = true;
        } else if (arg == "--quiet") {
            a.Quiet = true;
        } else if (arg == "--no-gpu") {
            a.GpuRuntimeMode = GpuMode::Disabled;
        } else if (arg == "--console") {
            a.Console = true;
        } else if (arg == "--color") {
            a.Color = true;
            a.Console = true; // --color implies --console
        } else if (arg == "--width") {
            auto v = expectValue(i, "--width");
            if (!v || !ParseInt(v, a.Width)) {
                errorOut << "error: --width must be a positive integer\n";
                return false;
            }
            a.WidthSet = true;
        } else if (arg == "--height") {
            auto v = expectValue(i, "--height");
            if (!v || !ParseInt(v, a.Height)) {
                errorOut << "error: --height must be a positive integer\n";
                return false;
            }
            a.HeightSet = true;
        } else if (arg == "--orbit-storage") {
            const auto *value = expectValue(i, "--orbit-storage");
            if (!value)
                return false;
            a.Storage = ParseRefOrbitStorage(value);
            if (!a.Storage) {
                errorOut << "Unknown --orbit-storage value " << value << ". Choose one of";
                for (const auto &method : RefOrbitStorageMethods)
                    errorOut << ' ' << method.Key;
                errorOut << '\n';
                return false;
            }
        } else if (arg == "--la-storage") {
            const auto *value = expectValue(i, "--la-storage");
            if (!value)
                return false;
            if (std::string_view{value} == "dense")
                a.LAStorage = LAParameters::Storage::Dense;
            else if (std::string_view{value} == "deduplicated")
                a.LAStorage = LAParameters::Storage::Deduplicated;
            else {
                errorOut << "Expected --la-storage dense or deduplicated\n";
                return false;
            }
        } else if (arg == "--la-acceptance") {
            const auto *value = expectValue(i, "--la-acceptance");
            if (!value)
                return false;
            if (std::string_view{value} == "standard")
                a.LAAcceptance = LAParameters::Acceptance::Standard;
            else if (std::string_view{value} == "relaxed")
                a.LAAcceptance = LAParameters::Acceptance::Relaxed;
            else {
                errorOut << "Expected --la-acceptance standard or relaxed\n";
                return false;
            }
        } else if (arg == "--la-grouping") {
            const auto *value = expectValue(i, "--la-grouping");
            if (!value)
                return false;
            const std::string_view option{value};
            if (option == "fine")
                a.LAGrouping = LAParameters::Grouping::Fine;
            else if (option == "medium")
                a.LAGrouping = LAParameters::Grouping::Medium;
            else if (option == "compact")
                a.LAGrouping = LAParameters::Grouping::Compact;
            else {
                errorOut << "Expected --la-grouping fine, medium or compact\n";
                return false;
            }
        } else if (arg == "--render-algorithm") {
            auto v = expectValue(i, "--render-algorithm");
            if (!v)
                return false;
            a.RenderAlgorithm = v;
        } else if (arg == "--formula-mode") {
            const auto *value = expectValue(i, "--formula-mode");
            if (!value ||
                (std::string_view(value) != "direct" && std::string_view(value) != "perturbation")) {
                errorOut << "Expected --formula-mode direct or perturbation\n";
                return false;
            }
            a.FormulaMode = value;
        } else if (arg == "--formula") {
            const auto *value = expectValue(i, "--formula");
            if (!value || !*value)
                return false;
            a.FormulaFile = value;
        } else if (arg == "--out") {
            auto v = expectValue(i, "--out");
            if (!v)
                return false;
            a.OutFile = v;
        } else if (arg == "--builtin-view") {
            auto v = expectValue(i, "--builtin-view");
            if (!v || !ParseSizeT(v, a.BuiltinView)) {
                errorOut << "error: --builtin-view must be a non-negative integer\n";
                return false;
            }
            a.Source = ViewSource::Builtin;
        } else if (arg == "--locations") {
            auto v = expectValue(i, "--locations");
            if (!v)
                return false;
            a.LocationsFile = v;
            a.Source = ViewSource::LocationsFile;
        } else if (arg == "--location-index") {
            auto v = expectValue(i, "--location-index");
            size_t idx;
            if (!v || !ParseSizeT(v, idx)) {
                errorOut << "error: --location-index must be a non-negative integer\n";
                return false;
            }
            a.LocationIndex = idx;
        } else if (arg == "--center-x") {
            auto v = expectValue(i, "--center-x");
            if (!v)
                return false;
            a.CenterX = v;
            a.Source = ViewSource::Direct;
        } else if (arg == "--center-y") {
            auto v = expectValue(i, "--center-y");
            if (!v)
                return false;
            a.CenterY = v;
            a.Source = ViewSource::Direct;
        } else if (arg == "--zoom") {
            auto v = expectValue(i, "--zoom");
            if (!v)
                return false;
            a.Zoom = v;
            a.Source = ViewSource::Direct;
        } else if (arg == "--iterations") {
            auto v = expectValue(i, "--iterations");
            uint64_t n;
            if (!v || !ParseUint64(v, n)) {
                errorOut << "error: --iterations must be a positive integer\n";
                return false;
            }
            if (n == 0) {
                errorOut << "error: --iterations must be > 0\n";
                return false;
            }
            a.Iterations = n;
        } else if (arg == "--antialiasing") {
            auto v = expectValue(i, "--antialiasing");
            uint64_t n;
            if (!v || !ParseUint64(v, n) || n > UINT32_MAX) {
                errorOut << "error: --antialiasing must be an integer from 1 to 4294967295\n";
                return false;
            }
            if (n == 0) {
                errorOut << "error: --antialiasing must be >= 1\n";
                return false;
            }
            a.Antialiasing = static_cast<uint32_t>(n);
        } else if (arg == "--commit-cap-bytes") {
            auto v = expectValue(i, "--commit-cap-bytes");
            uint64_t n;
            if (!v || !ParseUint64(v, n)) {
                errorOut << "error: --commit-cap-bytes must be a non-negative integer\n";
                return false;
            }
            a.CommitCapBytes = n;
        } else if (arg == "--perturbation-alg") {
            auto v = expectValue(i, "--perturbation-alg");
            if (!v)
                return false;
            a.PerturbationAlg = v;
        } else if (arg == "--reference-precision") {
            const auto *value = expectValue(i, "--reference-precision");
            if (!value)
                return false;
            uint64_t bits{};
            if (std::string_view(value) != "auto" &&
                (!ParseUint64(value, bits) || bits > RefOrbitCalc::MaxReferencePrecisionOverrideBits)) {
                errorOut << "error: --reference-precision requires auto or 0 to "
                         << RefOrbitCalc::MaxReferencePrecisionOverrideBits << " bits\n";
                return false;
            }
            a.ReferencePrecision = bits;
        } else if (arg == "--adaptive-guard-bits") {
            const auto *value = expectValue(i, "--adaptive-guard-bits");
            if (!value)
                return false;
            a.HierarchicalGuard = RefOrbitGuard::Parse(value);
            if (!a.HierarchicalGuard) {
                errorOut << "error: --adaptive-guard-bits requires auto, off or a supported bit count\n";
                return false;
            }
        } else if (arg == "--allow-adaptive-restart") {
            a.AllowHierarchicalRestart = true;
        } else if (arg == "--clear-reference-orbits") {
            a.ClearReferenceOrbits = true;
        } else if (arg == "--palette-map") {
            auto v = expectValue(i, "--palette-map");
            if (!v)
                return false;
            a.PaletteMapFile = v;
        } else if (arg == "--palette-depth") {
            auto v = expectValue(i, "--palette-depth");
            uint32_t depth;
            if (!v || !ParsePaletteDepth(v, depth)) {
                errorOut << "error: --palette-depth must be one of 5, 6, 8, 12, 16, or 20\n";
                return false;
            }
            a.PaletteDepth = depth;
        } else {
            errorOut << "error: unknown argument: " << arg << "\n";
            return false;
        }
    }
    if (a.SkipExisting && !a.BatchSet) {
        errorOut << "error: --skip-existing requires --batch\n";
        return false;
    }
    return true;
}

bool
ParseArgs(const std::vector<std::string> &arguments, CliArgs &a, std::ostream &errorOut)
{
    std::vector<std::string> argvStorage;
    argvStorage.reserve(arguments.size() + 1);
    argvStorage.push_back("FractalSharkCli");
    argvStorage.insert(argvStorage.end(), arguments.begin(), arguments.end());

    std::vector<char *> argv;
    argv.reserve(argvStorage.size());
    for (auto &argument : argvStorage) {
        argv.push_back(argument.data());
    }
    return ParseArgs(static_cast<int>(argv.size()), argv.data(), a, errorOut);
}

bool
ValidateRenderArgs(const CliArgs &args, std::string &error, bool fromClient)
{
    if (!args.MovieDirectory.empty() || !args.MovieConfiguration.empty()) {
        error = "movie options are not image render requests";
        return false;
    }
    if (fromClient) {
        if (args.Mode != CliMode::Client) {
            error = "--connect is required for a client render request";
            return false;
        }
    } else if (args.Mode != CliMode::SingleShot) {
        error = "render requests cannot contain --server or --connect";
        return false;
    }
    if (args.Help || args.ListRenderAlgorithms) {
        error = "--help and --list-render-algorithms are not render requests";
        return false;
    }
    if (args.RenderAlgorithm.empty()) {
        error = "--render-algorithm is required";
        return false;
    }
    if (args.OutFile.empty() && !args.Console) {
        error = "--out is required (unless --console is given)";
        return false;
    }
    if (args.Source == ViewSource::None) {
        error = "one of --builtin-view, --locations, or --center-x/--center-y/--zoom is required";
        return false;
    }
    if (args.Source == ViewSource::Direct &&
        (args.CenterX.empty() || args.CenterY.empty() || args.Zoom.empty())) {
        error = "--center-x, --center-y, and --zoom must be specified together";
        return false;
    }
    if (args.Width <= 0 || args.Height <= 0) {
        error = "--width and --height must be positive";
        return false;
    }
    if (fromClient && args.CommitCapBytes != UINT64_MAX) {
        error = "--commit-cap-bytes is a server startup option; put it on --server";
        return false;
    }
    if (fromClient && args.GpuRuntimeMode == GpuMode::Disabled) {
        error = "--no-gpu is a server startup option; put it on --server";
        return false;
    }
    if (!args.FormulaMode.empty() && args.FormulaFile.empty()) {
        error = "--formula-mode requires --formula FILE";
        return false;
    }
    const auto selected = ParseRenderAlgorithm(args.RenderAlgorithm);
    if (selected &&
        (IsCustomFormula(selected->Algorithm) != !args.FormulaFile.empty() ||
         (!args.FormulaFile.empty() && (fromClient || args.GpuRuntimeMode == GpuMode::Disabled)))) {
        error = "Use --formula FILE with GpuAutoCustom, Gpu1x32Custom, Gpu2x32Custom or Gpu1x64Custom "
                "for a single GPU render";
        return false;
    }
    if (!selected) {
        error = "unknown render algorithm: " + args.RenderAlgorithm +
                "\n(run --list-render-algorithms for valid names)";
        return false;
    }
    // Auto may use a table on only some frames. The resolved renderer
    // determines the effective storage method after installing the view.
    if (selected->Algorithm != RenderAlgorithmEnum::AUTO &&
        (args.LAGrouping || args.LAStorage || args.LAAcceptance)) {
        bool hasTable = false;
        IterateRenderAlgs([&](auto index) {
            constexpr auto candidate = std::get<index.value>(RenderAlgorithmsTuple);
            if (selected->Algorithm == candidate.Algorithm)
                hasTable = RequiresLATable(candidate.Algorithm, candidate.LAv2);
        });
        if (!hasTable) {
            error = args.LAGrouping  ? "--la-grouping requires an LA table"
                    : args.LAStorage ? "--la-storage requires an LA table"
                                     : "--la-acceptance requires an LA table";
            return false;
        }
    }
    if (!args.PerturbationAlg.empty() &&
        !FractalShark::RefOrbitBackendPolicy::Parse(args.PerturbationAlg)) {
        error = "unknown perturbation algorithm: " + args.PerturbationAlg;
        return false;
    }
    return true;
}

bool
ValidateServerArgs(const CliArgs &args, std::string &error)
{
    if (args.Mode != CliMode::Server) {
        error = "--server is required";
        return false;
    }
    if (args.Shutdown) {
        error = "--shutdown is only valid with --connect";
        return false;
    }
    if (args.Width <= 0 || args.Height <= 0) {
        error = "server --width and --height must be positive";
        return false;
    }
    if (!args.FormulaMode.empty() || !args.FormulaFile.empty() || !args.RenderAlgorithm.empty() ||
        args.Source != ViewSource::None || !args.OutFile.empty() || args.Console || args.Color ||
        args.Iterations != 0 || args.Antialiasing != 0 || !args.PerturbationAlg.empty() ||
        args.ClearReferenceOrbits || args.AllowHierarchicalRestart || args.ReferencePrecision ||
        args.HierarchicalGuard || args.Storage || args.LAGrouping || args.LAStorage ||
        args.LAAcceptance || !args.PaletteMapFile.empty() || args.PaletteDepth.has_value() ||
        args.LocationIndex != SIZE_MAX) {
        error = "server accepts only --endpoint, --width, --height, --commit-cap-bytes, --no-gpu, and "
                "--quiet";
        return false;
    }
    return true;
}

bool
ValidateShutdownArgs(const CliArgs &args, std::string &error)
{
    if (args.Mode != CliMode::Client) {
        error = "--shutdown requires --connect";
        return false;
    }
    if (args.GpuRuntimeMode == GpuMode::Disabled) {
        error = "--no-gpu is a server startup option; put it on --server";
        return false;
    }
    if (!args.FormulaMode.empty() || !args.FormulaFile.empty() || !args.RenderAlgorithm.empty() ||
        args.Source != ViewSource::None || !args.OutFile.empty() || args.Console || args.Color ||
        args.WidthSet || args.HeightSet || args.Iterations != 0 || args.Antialiasing != 0 ||
        args.CommitCapBytes != UINT64_MAX || !args.PerturbationAlg.empty() ||
        args.ClearReferenceOrbits || args.AllowHierarchicalRestart || args.ReferencePrecision ||
        args.HierarchicalGuard || args.Storage || args.LAGrouping || args.LAStorage ||
        args.LAAcceptance || !args.PaletteMapFile.empty() || args.PaletteDepth.has_value() ||
        args.LocationIndex != SIZE_MAX) {
        error = "--shutdown cannot be combined with render arguments";
        return false;
    }
    return true;
}

bool
ValidateBatchArgs(const CliArgs &args, std::string &error)
{
    if (args.BatchPath.empty()) {
        error = "--batch requires a nonempty file path";
        return false;
    }
    if (args.Mode == CliMode::Server || args.Shutdown) {
        error = "--batch cannot be combined with --server or --shutdown";
        return false;
    }
    if (args.Mode == CliMode::SingleShot && !args.Endpoint.empty()) {
        error = "--endpoint requires --connect";
        return false;
    }
    if (!args.FormulaMode.empty() || !args.FormulaFile.empty() || !args.RenderAlgorithm.empty() ||
        args.Source != ViewSource::None || !args.OutFile.empty() || args.Console || args.Color ||
        args.WidthSet || args.HeightSet || args.Iterations != 0 || args.Antialiasing != 0 ||
        args.CommitCapBytes != UINT64_MAX || args.GpuRuntimeMode == GpuMode::Disabled ||
        !args.PerturbationAlg.empty() || args.ReferencePrecision || args.HierarchicalGuard ||
        args.Storage || args.LAGrouping || args.LAStorage || args.LAAcceptance ||
        !args.PaletteMapFile.empty() || args.PaletteDepth.has_value() ||
        args.LocationIndex != SIZE_MAX || args.Quiet) {
        error = "render options for --batch belong in the batch file";
        return false;
    }
    return true;
}

} // namespace FractalShark::Cli
