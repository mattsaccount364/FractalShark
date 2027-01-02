#include "stdafx.h"

#include "ConsoleLog.h"
#include "MovieRunner.h"
#include "MovieVideo.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <future>
#include <thread>

#include <algorithm>
#include <charconv>
#include <sstream>

namespace FractalShark::Cli {
namespace {
long double
ResolveLaDepth(const RenderAlgorithm &algorithm, bool gpuBypassed, long double targetDepth)
{
    if (algorithm.Algorithm == RenderAlgorithmEnum::AUTO) {
        return std::log2(gpuBypassed ? 1e34L : 1e9L);
    }
    bool fullLa = false;
    IterateRenderAlgs([&](auto index) {
        constexpr auto candidate = std::get<index.value>(RenderAlgorithmsTuple);
        if (candidate.Algorithm == algorithm.Algorithm) {
            fullLa = RequiresLATable(candidate.Algorithm, candidate.LAv2);
        }
    });
    return fullLa ? 0 : targetDepth;
}
// Retain the original fixed-center iteration curve for GUI exports. An
// explicit path instead carries its own centers, direction and iteration limits.
class Timeline {
public:
    Timeline(const MovieConfig &config, const RenderRequest &target, long double laDepth)
        : m_Target(target)
    {
        if (config.Keyframes.empty()) {
            m_Zoom.emplace(target.Zoom,
                           config.Values.at("zoom-per-frame"),
                           config.WideIterations,
                           target.Iterations,
                           laDepth,
                           config.SlopeRatio,
                           config.WideToDeep);
        } else {
            m_Path.emplace(config);
        }
    }
    uint64_t
    FrameCount() const
    {
        return m_Path ? m_Path->FrameCount() : m_Zoom->FrameCount();
    }
    uint64_t
    IterationsAt(uint64_t index) const
    {
        return m_Path ? m_Path->IterationsAt(index) : m_Zoom->IterationsAt(index);
    }

    const std::optional<MoviePath> &
    Path() const
    {
        return m_Path;
    }

    void
    SetFrame(Fractal &fractal, uint64_t index) const
    {
        const auto set = [&](const HighPrecision &cx, const HighPrecision &cy, HighPrecision zoom) {
            // Keep enough guard bits for authoritative reuse and raster dimensions.
            constexpr uint64_t RasterGuardBits = 128;
            const auto precision = static_cast<uint64_t>(std::ceil(MovieSchedule::Log2(zoom))) +
                                   AuthoritativeReuseExtraPrecisionInBits + RasterGuardBits;
            HighPrecision::defaultPrecisionInBits(precision);
            HighPrecision x{HighPrecision::SetPrecision::True, precision};
            HighPrecision y{HighPrecision::SetPrecision::True, precision};
            mpf_set(x.backend(), cx.backend());
            mpf_set(y.backend(), cy.backend());
            PointZoomBBConverter view(
                std::move(x), std::move(y), std::move(zoom), PointZoomBBConverter::TestMode::Disabled);
            fractal.SetOfflineView(view);
            // A frame can be visited during anchor selection, out of order
            // or after resume. Resolve the job request afresh at each zoom.
            fractal.SetOrbitStorage({m_Target.Storage});
            fractal.SetNumIterations<uint64_t>(IterationsAt(index));
        };
        if (m_Path) {
            auto view = m_Path->ViewAt(index);
            set(view.X, view.Y, std::move(view.Zoom));
        } else {
            set(m_Target.CenterX, m_Target.CenterY, m_Zoom->ZoomAt(index));
        }
    }

private:
    const RenderRequest &m_Target;
    std::optional<MovieSchedule> m_Zoom;
    std::optional<MoviePath> m_Path;
};

RenderAlgorithmEnum
MovieReferenceType(const RenderAlgorithm &algorithm)
{
    // Auto's perturbation-only and full LA float modes consume the same
    // float reference in the job storage. Prepare it at the deepest of both ranges.
    if (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO) {
        return RenderAlgorithmEnum::Gpu1x32PerturbedLAv3;
    }
    return algorithm.Algorithm;
}

void
PrepareReferenceRange(Fractal &fractal,
                      const RenderRequest &target,
                      const Timeline &schedule,
                      uint64_t firstFrame,
                      uint64_t endFrame,
                      bool wideToDeep,
                      const auto &stopped)
{
    // Search in increasing zoom order even for a deep-to-wide job. The
    // effective view and selector must match rendering, including aspect ratio
    // adjustments and CPU fallback at the transition frames.
    const auto frameAtDepth = [&](uint64_t depthIndex) {
        return wideToDeep ? firstFrame + depthIndex : endFrame - 1 - depthIndex;
    };
    constexpr uint64_t firstDepth = 0;
    auto endDepth = endFrame - firstFrame;
    while (firstDepth < endDepth && !stopped()) {
        const auto anchorFrame = frameAtDepth(endDepth - 1);
        schedule.SetFrame(fractal, anchorFrame);
        const auto algorithm = fractal.GetRenderAlgorithm();
        if (!algorithm.RequiresReferencePoints) {
            // Auto's direct renderers occupy the remaining wider views.
            break;
        }

        auto startDepth = firstDepth;
        if (target.Algorithm == RenderAlgorithmEnum::AUTO) {
            const auto referenceType = MovieReferenceType(algorithm);
            auto right = endDepth - 1;
            while (startDepth < right && !stopped()) {
                const auto middle = startDepth + (right - startDepth) / 2;
                schedule.SetFrame(fractal, frameAtDepth(middle));
                if (MovieReferenceType(fractal.GetRenderAlgorithm()) == referenceType) {
                    right = middle;
                } else {
                    startDepth = middle + 1;
                }
            }
        }

        if (!stopped()) {
            schedule.SetFrame(fractal, anchorFrame);
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "Movie preparing reference frame=" << anchorFrame
                << " algorithm=" << algorithm.AlgorithmStr;
            fractal.PrepareReferenceForCurrentView();
        }
        endDepth = startDepth;
    }
}
} // namespace

void
ApplyMoviePalette(FractalPalette &palette, const MovieConfig &config)
{
    const auto &values = config.Values;
    auto number = [&](const std::string &key, uint64_t fallback, uint64_t maximum) {
        if (!values.contains(key))
            return fallback;
        const auto &value = values.at(key);
        uint64_t result{};
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, result);
        if (parsed.ec != std::errc{} || parsed.ptr != end || result > maximum)
            throw FractalSharkSeriousException("Invalid movie " + key);
        return result;
    };
    const auto depth = number("palette-depth", FractalPalette::DefaultPaletteDepth, 32);
    if (std::find(FractalPalette::PaletteDepths.begin(), FractalPalette::PaletteDepths.end(), depth) ==
        FractalPalette::PaletteDepths.end())
        throw FractalSharkSeriousException("Invalid movie palette depth");
    const auto aux = number("palette-aux-depth", 0, 16);
    const PaletteMapping mapping{number("palette-rotation", 0, UINT64_MAX),
                                 number("palette-fit-low", 0, INT64_MAX),
                                 number("palette-fit-high", 0, INT64_MAX)};
    if (values.contains("palette-fit-low") != values.contains("palette-fit-high") ||
        (values.contains("palette-fit-low") && !mapping.Fitted()))
        throw FractalSharkSeriousException("Movie fit requires an increasing pair of escaped counts");

    // Existing hand-written jobs may specify a map without naming its type.
    auto type =
        values.contains("palette-map") ? FractalPaletteType::Custom : FractalPaletteType::Default;
    if (values.contains("palette-type")) {
        size_t index = 0;
        while (index < static_cast<size_t>(FractalPaletteType::Num) &&
               values.at("palette-type") != PaletteName(static_cast<FractalPaletteType>(index)))
            ++index;
        if (index == static_cast<size_t>(FractalPaletteType::Num))
            throw FractalSharkSeriousException("Unknown movie palette");
        type = static_cast<FractalPaletteType>(index);
    }
    if ((type == FractalPaletteType::Custom) != values.contains("palette-map") ||
        (type == FractalPaletteType::Random) != values.contains("palette-stops"))
        throw FractalSharkSeriousException("Movie palette type and palette data disagree");
    if (type == FractalPaletteType::Custom)
        palette.LoadCustomPalette(values.at("palette-map"));
    if (type == FractalPaletteType::Random) {
        std::istringstream input(values.at("palette-stops"));
        input.imbue(std::locale::classic());
        FractalPalette::RandomStops colors{};
        auto channel = [&] {
            int value{};
            if (!(input >> value) || value < 0 || value > 65535)
                throw FractalSharkSeriousException("Expected ten RGB16 movie palette stops");
            return static_cast<uint16_t>(value);
        };
        for (size_t i = 1; i + 1 < colors.size(); ++i)
            colors[i] = {channel(), channel(), channel(), 0};
        if (!(input >> std::ws).eof())
            throw FractalSharkSeriousException("Unexpected movie palette data");
        palette.SetRandomStops(colors);
    }
    palette.UsePaletteType(type);
    palette.UsePalette(static_cast<int>(depth));
    palette.SetPaletteAuxDepth(static_cast<int32_t>(aux));
    palette.SetMapping(mapping);
}

static int
RunMovieJob(MovieJob &job,
            FractalShark::Platform::MovieInterruptScope &signals,
            GpuMode gpuMode,
            uint64_t commitCapBytes,
            const std::function<MovieRenderSettings(const MovieConfig &)> &buildSettings)
{
    const bool pngOnly = job.Config().Video.Codec == FractalShark::MovieCodec::PngOnly;
    if (!pngOnly && job.FrameCount() != 0 && job.Remaining() == 0) {
        MovieVideo(job).Finish();
        FractalShark::Log::Write("Movie complete", __FILE__, __LINE__);
        return 0;
    }

    const auto settings = buildSettings(job.Config());
    const auto &target = settings.Request;
    // Native reference files use the process working directory. Resolve CLI
    // paths before entering the job and leave it fixed for every render worker.
    struct RestoreDirectory {
        std::filesystem::path Previous = std::filesystem::current_path();
        ~RestoreDirectory()
        {
            std::error_code ignored;
            std::filesystem::current_path(Previous, ignored);
        }
    } restoreDirectory;
    std::filesystem::current_path(job.Directory());
    Fractal fractal(target.Width, target.Height, nullptr, false, commitCapBytes, true, gpuMode);
    fractal.SetIterType(IterTypeEnum::Bits64);
    const auto initialBackend = fractal.GetRequestedPerturbationAlg();
    fractal.SetReferencePrecisionOverride(target.ReferencePrecision);
    fractal.SetHierarchicalGuard(target.HierarchicalGuard);
    fractal.SetFailOnHierarchicalRestart(!target.AllowHierarchicalRestart);
    if (target.Perturbation) {
        fractal.SetPerturbationAlg(*target.Perturbation);
    }
    if (!fractal.SetRenderAlgorithm(target.Algorithm)) {
        throw FractalSharkSeriousException("Movie render algorithm is unavailable");
    }
    auto &parameters = fractal.GetLAParameters();
    parameters.SetGrouping(target.LAGrouping.value_or(LAParameters::Grouping::Fine));
    parameters.SetStorage(target.LAStorage.value_or(LAParameters::Storage::Dense));
    parameters.SetAcceptance(target.LAAcceptance.value_or(LAParameters::Acceptance::Standard));
    ApplyMoviePalette(fractal.GetPalette(), job.Config());
    fractal.ResetDimensions(static_cast<size_t>(target.Width),
                            static_cast<size_t>(target.Height),
                            target.Antialiasing == 0 ? UINT32_MAX : target.Antialiasing);
    const auto resolvedLaDepth =
        ResolveLaDepth(target.Algorithm, fractal.GpuBypassed(), MovieSchedule::Log2(target.Zoom));
    const auto &config = job.Config();
    {
        const Timeline provisional(config, target, resolvedLaDepth);
        job.InitializeProgress(provisional.FrameCount(), fractal.GpuBypassed(), resolvedLaDepth);
    }
    const Timeline schedule(config, target, job.LaDepth());
    fractal.SetResultsAutosave(AddPointOptions::EnableWithSave);
    // The constructor opens the job's references before its requested
    // backend is applied. A change of producer can evict them. The job
    // configuration is fixed across resumes, so reopen the same job
    // directory and leave compatibility checks to the reference cache.
    if (FractalShark::RefOrbitBackendPolicy::InvalidatesCache(initialBackend,
                                                              fractal.GetRequestedPerturbationAlg())) {
        fractal.LoadPerturbationOrbits();
    }

    std::unique_ptr<MovieVideo> output;
    std::unique_ptr<FractalShark::NvencMovieEncoder> encoder;
    if (pngOnly) {
        for (uint64_t frame = 0; frame < job.NextFrame(); ++frame) {
            if (!std::filesystem::is_regular_file(job.FramePath(frame))) {
                job.Rewind(frame);
                break;
            }
        }
    } else {
        output = std::make_unique<MovieVideo>(job);
        if (!signals.StopRequested()) {
            encoder = std::make_unique<FractalShark::NvencMovieEncoder>(
                static_cast<unsigned>(target.Width), static_cast<unsigned>(target.Height), config.Video);
            if (config.Video.Codec == FractalShark::MovieCodec::Hevc) {
                const auto &rate = config.Video.Hevc;
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "Movie HEVC profile=" << config.Values.at("video-profile")
                    << " fps=" << config.Video.Fps << " cq=" << config.Values.at("video-cq")
                    << " tier=" << (rate.Tier == FractalShark::MovieHevcTier::High ? "high" : "main")
                    << " level_idc=" << rate.LevelIdc << " peak_bps=" << rate.PeakBitsPerSecond
                    << " average_bps=" << rate.AverageBitsPerSecond << " vbv_bits=" << rate.BufferBits
                    << " vbv_initial_bits=" << rate.InitialBufferBits;
            }
        }
    }

    std::atomic<bool> cancelled{false};
    const auto stopped = [&] { return signals.StopRequested() || cancelled.load(); };
    // The render requests borrow both the schedule and the encoder's surfaces.
    // Drain them before either object can be destroyed, including on exceptions.
    struct RenderLifetime {
        RenderThreadPool &Pool;
        std::atomic<bool> &Cancelled;
        ~RenderLifetime()
        {
            Cancelled.store(true);
            Pool.Drain();
        }
    } renderLifetime{*fractal.GetRenderPool(), cancelled};

    if (job.Remaining() != 0 && !stopped()) {
        std::packaged_task<void(Fractal &)> prepare([&](Fractal &current) {
            current.ResetStopCalculating();
            if (const auto &path = schedule.Path()) {
                const auto &points = path->Endpoints();
                for (size_t i = 1; i < points.size() && !stopped(); ++i) {
                    const auto &a = points[i - 1];
                    const auto &b = points[i];
                    // A moving center can require a different orbit at every frame.
                    // Let normal renderer selection and reuse handle those segments.
                    if (b.Index < job.NextFrame() || mpf_cmp(a.View.X.backend(), b.View.X.backend()) ||
                        mpf_cmp(a.View.Y.backend(), b.View.Y.backend()))
                        continue;
                    const bool increasing = mpf_cmp(a.View.Zoom.backend(), b.View.Zoom.backend()) <= 0;
                    PrepareReferenceRange(current,
                                          target,
                                          schedule,
                                          std::max(a.Index, job.NextFrame()),
                                          b.Index + 1,
                                          increasing,
                                          stopped);
                }
            } else {
                PrepareReferenceRange(current,
                                      target,
                                      schedule,
                                      job.NextFrame(),
                                      schedule.FrameCount(),
                                      config.WideToDeep,
                                      stopped);
            }
        });
        auto prepared = prepare.get_future();
        fractal
            .EnqueueMutation("prepare movie references",
                             [&prepare](Fractal &current) { prepare(current); })
            .Wait();
        prepared.get();
    }

    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Movie frames=" << job.FrameCount() << " durable_frames=" << job.NextFrame()
        << " remaining=" << job.Remaining() << " output=" << (pngOnly ? "PNG" : "NVENC");

    // One worker owns the ordered encode/mux stream. The render pool can
    // populate the other three surfaces while the worker reads a bitstream.
    auto worker = std::async(std::launch::async, [&] {
        struct PendingFrame {
            uint64_t Index;
            std::future<SaveResult> Render;
        };
        std::deque<PendingFrame> pending;
        const auto first = job.NextFrame();
        auto next = first;
        uint64_t completed = 0;
        std::chrono::steady_clock::duration encodeTime{}, writeTime{};
        constexpr auto slots = FractalShark::NvencMovieEncoder::SurfaceCount;
        while (!pending.empty() || (next < job.FrameCount() && !stopped())) {
            while (!stopped() && next < job.FrameCount() && pending.size() < slots) {
                const auto index = next++;
                const auto prepare = [&schedule, index](Fractal &current) {
                    schedule.SetFrame(current, index);
                };
                std::future<SaveResult> rendered;
                if (encoder) {
                    rendered = fractal.GetRenderPool()->EnqueueMovieSurface(
                        prepare, *encoder, index % slots, stopped);
                } else {
                    const auto path = job.FramePath(index);
                    std::filesystem::create_directories(path.parent_path());
                    if (std::filesystem::exists(path)) {
                        // An orphan PNG is reusable only after validating it.
                        try {
                            ReadMovieRgb8(path, target.Width, target.Height);
                        } catch (const FractalSharkSeriousException &) {
                            std::filesystem::remove(path);
                        }
                    }
                    if (!std::filesystem::exists(path)) {
                        rendered = fractal.EnqueueRenderToPng("render movie PNG",
                                                              prepare,
                                                              FractalShark::Platform::FromFsPath(path),
                                                              SaveOverwritePolicy::SkipExisting,
                                                              stopped);
                    }
                }
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "Movie submitted " << index + 1 << '/' << job.FrameCount() << " frame=" << index
                    << " iterations=" << schedule.IterationsAt(index);
                pending.push_back({index, std::move(rendered)});
            }
            if (pending.empty()) {
                break;
            }
            auto &frame = pending.front();
            if (frame.Render.valid()) {
                while (frame.Render.wait_for(std::chrono::milliseconds(50)) !=
                       std::future_status::ready) {
                    job.CheckTiming();
                    if (output) {
                        output->CheckpointIfDue();
                    }
                }
                const auto result = frame.Render.get();
                if (!result.Succeeded() && stopped()) {
                    break;
                }
                if (!result.Succeeded()) {
                    throw FractalSharkSeriousException("Movie frame failed: " + result.Diagnostic);
                }
            }
            if (encoder) {
                const bool idr = frame.Index == first || frame.Index % config.Video.GopFrames == 0;
                const auto started = std::chrono::steady_clock::now();
                const auto unit = encoder->Encode(frame.Index % slots, frame.Index, idr);
                const auto encoded = std::chrono::steady_clock::now();
                encodeTime += encoded - started;
                output->Append(frame.Index, unit, idr);
                writeTime += std::chrono::steady_clock::now() - encoded;
            } else {
                FractalShark::Platform::FlushMovieFile(job.FramePath(frame.Index));
                job.CompleteFrame(frame.Index);
            }
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "Movie completed frame=" << frame.Index << " durable_frames=" << job.NextFrame();
            pending.pop_front();
            ++completed;
            job.CheckTiming();
        }
        if (output) {
            output->Finish();
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "Movie NVENC session frames=" << completed
                << " encode_seconds=" << std::chrono::duration<double>(encodeTime).count()
                << " mux_seconds=" << std::chrono::duration<double>(writeTime).count();
        }
    });
    worker.get();

    FractalShark::Log::Write(
        job.Remaining() == 0 ? "Movie complete" : "Movie paused; rerun --movie to resume",
        __FILE__,
        __LINE__);
    return job.Remaining() == 0 ? 0 : 130;
}

int
RunMovie(const std::filesystem::path &directory,
         const std::filesystem::path &configuration,
         GpuMode gpuMode,
         uint64_t commitCapBytes,
         const std::function<MovieRenderSettings(const MovieConfig &)> &buildSettings)
{
    try {
        FractalShark::Platform::MovieInterruptScope signals;
        MovieJob job(directory, configuration);
        const auto result = RunMovieJob(job, signals, gpuMode, commitCapBytes, buildSettings);
        // The job finalizes timing on unwind. On success also report a failed final save.
        return job.FinishTiming() ? result : 1;
    } catch (const std::exception &exception) {
        FractalShark::Log::WriteException("Movie failed", exception, __FILE__, __LINE__);
        return 1;
    }
}
} // namespace FractalShark::Cli
