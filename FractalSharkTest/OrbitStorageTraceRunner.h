#pragma once

#include "CpuRenderTrace.h"
#include "Environment.h"
#include "Fractal.h"
#include "OrbitStorageBlockBuilder.h"
#include "OrbitStorageTrace.h"
#include "PerturbationResults.h"
#include "RefOrbitDetails.h"
#include "RenderThreadPool.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <vector>

namespace FractalShark::Tests {

// Inspect the exact cache entry used for the completed frame, including
// the paired raw conversion. Never construct another orbit as an oracle.
class OrbitStorageTraceAccess {
public:
    template <class I, class Source, class Mantissa, class Host, PerturbExtras Extras, bool Third>
    static const auto *
    Lookup(Fractal &camera)
    {
        constexpr auto version =
            Third ? RefOrbitCalc::Extras::IncludeLAv3 : RefOrbitCalc::Extras::IncludeLAv2;
        return camera.m_RefOrbit
            .GetUsefulPerturbationResults<I, Source, Mantissa, Extras, version, Host>();
    }

    struct PredictionCounts {
        uint64_t Predicted{}, BothExact{};
    };

    // Count the opportunities that actually cost bytes. A span alias
    // contributes no second copy of its transitions. Literal blocks and
    // anchors likewise have no predictor result. Walk masks only in the
    // opt-in benchmark, outside the measured section.
    static PredictionCounts
    CountPredictions(Fractal &camera)
    {
        auto &cache = camera.m_RefOrbit;
        std::scoped_lock lock{cache.m_PerturbationMutex};
        PredictionCounts counts;
        const auto count = [&](const auto *result) {
            const auto *orbit = result ? result->GetBlocks() : nullptr;
            if (!orbit)
                return;
            const auto &view = orbit->GetView();
            if (!OrbitStorage::Blocks::HasMask(view.Settings.Method))
                return;
            const uint64_t blockSize = view.Settings.BlockSize;
            const uint64_t pairWords = view.Single ? OrbitStorage::Blocks::Format<float>::PairWords
                                                   : OrbitStorage::Blocks::Format<double>::PairWords;
            for (uint64_t i = 0; i < view.Blocks(); ++i) {
                const uint64_t offset = view.Offsets[i];
                if (offset & OrbitStorage::Blocks::LiteralBlock)
                    continue;
                const auto *mask = view.Words + (offset & OrbitStorage::Blocks::OffsetMask) + pairWords;
                const uint64_t predicted = std::min(blockSize, view.PhysicalCount - i * blockSize) - 1;
                uint64_t misses{};
                for (uint64_t word = 0; word < (blockSize + 63) / 64; ++word)
                    misses += std::popcount(mask[word]);
                ASSERT_TRUE(misses <= predicted);
                counts.Predicted += predicted;
                counts.BothExact += predicted - misses;
            }
        };
        std::visit(count, cache.m_LastUsedRefOrbit);
        return counts;
    }

    template <class T>
    static T
    Center(Fractal &camera, const HighPrecision &difference)
    {
        T value;
        camera.FillCoord(difference, value);
        return value;
    }
};

namespace OrbitStorageTrace {

inline std::filesystem::path
TraceDirectory()
{
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces || options.OutputDirectory.empty())
        return {};
    const auto path = std::filesystem::absolute(options.OutputDirectory) / "orbit-storage";
    std::filesystem::create_directories(path);
    return path;
}

// The checker consumes little-endian 64-bit words. Every variable-length
// array begins with its element count. No .im, native cache metadata or C++
// object layout is part of this test protocol.
class Writer {
    std::vector<uint64_t> m_Words;

    void
    Word(uint64_t value)
    {
        m_Words.push_back(value);
    }
    void
    Exponent(int32_t exponent)
    {
        Word(std::bit_cast<uint32_t>(exponent));
    }
    void
    Complex(const LA::PayloadKey::Complex &z)
    {
        Word(z.X);
        Word(z.Y);
        Exponent(z.Exponent);
    }
    void
    Scalar(const LA::PayloadKey::Scalar &value)
    {
        Word(value.Value);
        Exponent(value.Exponent);
    }
    void
    Row(const Entry &row)
    {
        Complex(row.Data.Reference);
        Complex(row.Data.Z);
        Complex(row.Data.C);
        Scalar(row.Data.Limit);
        Scalar(row.Data.LimitC);
        Word(row.Data.Length);
        Word(row.Link);
    }
    template <class T>
    void
    Array(const T *data, size_t count)
    {
        Word(count);
        for (size_t i = 0; i < count; ++i)
            Word(data[i]);
    }
    void
    Frame(const Readback &frame)
    {
        Word(frame.Samples.size());
        for (const auto &p : frame.Samples) {
            Word(p.X);
            Word(p.Y);
            Word(std::bit_cast<uint32_t>(p.Ex) | (uint64_t{std::bit_cast<uint32_t>(p.Ey)} << 32));
        }
        Word(frame.Rows.size());
        for (const auto &row : frame.Rows)
            Row(row);
        Word(frame.Stages.size());
        for (const auto &stage : frame.Stages) {
            Word(stage.Base);
            Word(stage.Count);
            Scalar(stage.Limit);
        }
        Word(frame.Events.size());
        for (const auto &event : frame.Events) {
            Word(static_cast<uint32_t>(event.Operation));
            Word(event.Begin);
            Word(event.Length);
            Word(event.Level);
            Word(event.Slot);
        }
        Array(frame.Counts.data(), frame.Counts.size());
    }

public:
    template <class Target, class Mantissa, class I, class Host, PerturbExtras Extras>
    void
    Write(const std::filesystem::path &filename,
          bool device,
          bool third,
          bool extended,
          bool paired,
          bool single,
          I limit,
          size_t width,
          size_t height,
          const PerturbationResults<I, Host, Extras> &result,
          const Readback &dense,
          const Readback &candidate)
    {
        static_assert(std::endian::native == std::endian::little);
        Word(0x46534f53); // FSOS
        Word(device);
        Word(third ? 3 : 2);
        Word(extended);
        Word(paired);
        Word(single ? 32 : 64);
        Word(sizeof(I) * 8);
        Word(limit);
        Word(width);
        Word(height);
        if (const auto *orbit = result.GetBlocks()) {
            const auto &v = orbit->GetView();
            // Replay tags are part of the test protocol, independent of both
            // the application enum and Imagina's extension tags.
            switch (v.Settings.Method) {
                case OrbitStorage::Mode::LosslessFma:
                    Word(2);
                    break;
                case OrbitStorage::Mode::LosslessFmaBitmap:
                    Word(3);
                    break;
                case OrbitStorage::Mode::LosslessFixedBitmap:
                    Word(4);
                    break;
                default:
                    throw FractalSharkSeriousException("Invalid packed trace method");
            }
            Word(device && v.PrefersDirect());
            Word(v.Settings.BlockSize);
            Word(v.PhysicalCount);
            Word(single ? OrbitStorage::Blocks::Bits(v.C.SingleX) : OrbitStorage::Blocks::Bits(v.C.X));
            Word(single ? OrbitStorage::Blocks::Bits(v.C.SingleY) : OrbitStorage::Blocks::Bits(v.C.Y));
            Word(static_cast<uint64_t>(v.C.FixedX));
            Word(static_cast<uint64_t>(v.C.FixedY));
            Array(v.Words, v.WordCount());
            Array(v.Offsets, v.Blocks() + 1);
            Array(v.Spans, 2 * v.SpanCount);
        } else {
            // Capture the physical backing independently of the two rendered
            // frames. For RC only retained samples have original word values.
            constexpr bool rc = Extras == PerturbExtras::SimpleCompression;
            Word(rc ? 1 : 0);
            const auto count = result.GetCompressedOrUncompressedOrbitSize();
            Word(count);
            for (size_t index = 0; index < count; ++index) {
                const auto &point = result.GetOrbitData()[index];
                if constexpr (rc)
                    Word(point.u.f.CompressionIndex);
                const auto x = LA::PayloadKey::Field(point.x);
                const auto y = LA::PayloadKey::Field(point.y);
                Word(x.Value);
                Word(y.Value);
                Word(std::bit_cast<uint32_t>(x.Exponent) |
                     (uint64_t{std::bit_cast<uint32_t>(y.Exponent)} << 32));
            }
        }

        const auto &table = *result.GetLaReference();
        const auto &index = table.GetRowIndex();
        Word(index.RecordWords());
        Array(index.View().Records, index.WordCount());
        const auto &rows = table.GetLAs();
        Word(rows.GetSize());
        for (size_t i = 0; i < rows.GetSize(); ++i) {
            if constexpr (std::is_same_v<Target, Host>)
                Row({LA::PayloadKey::Read(rows[i]), rows[i].LAi.NextStageLAIndex});
            else {
                // Production paired upload converts only canonical rows.
                LAInfoDeep<I, Target, Mantissa, Extras> converted{rows[i]};
                Row({LA::PayloadKey::Read(converted), converted.LAi.NextStageLAIndex});
            }
        }
        Frame(dense);
        Frame(candidate);
        std::ofstream out{filename, std::ios::binary};
        out.write(reinterpret_cast<const char *>(m_Words.data()),
                  static_cast<std::streamsize>(m_Words.size() * sizeof(uint64_t)));
        out.close();
        ASSERT_TRUE(out.good());
    }
};

inline void
ReadCounts(Fractal &camera, Readback &frame)
{
    ASSERT_FALSE(camera.GetStopCalculating());
    ASSERT_EQ(camera.SaveCurrentFractal(L"trace.png", true, SaveOverwritePolicy::SkipExisting), 0);
    camera.CleanupThreads(true);
    ASSERT_TRUE(std::filesystem::remove("trace.png"));
    const auto &pixels = camera.GetCurIters();
    for (size_t y = 0; y < camera.GetRenderHeight(); ++y)
        for (size_t x = 0; x < camera.GetRenderWidth(); ++x)
            frame.Counts.push_back(pixels.GetItersArrayValSlow(x, y));
}

template <class I, class T, PerturbExtras Extras>
void
ReadHost(const PerturbationResults<I, T, Extras> &result, const CpuRenderTrace &trace, Readback &out)
{
    OrbitStorage::Reader reader{result};
    for (I i = 0; i < result.GetCountOrbitEntries(); ++i) {
        T x{}, y{};
        result.GetComplex(reader, i, x, y);
        out.Samples.push_back({OrbitStorage::Blocks::Bits(x.getMantissa()),
                               OrbitStorage::Blocks::Bits(y.getMantissa()),
                               x.getExp(),
                               y.getExp()});
    }
    // Read back in descending order with the pixel worker cursor. This
    // exercises seeks independently of the construction reader's forward pass.
    OrbitStorage::Visit(result.GetOrbitStorage().Method, [&]<OrbitStorage::Mode Method>() {
        if constexpr (OrbitStorage::Layout<Method> == Extras) {
            OrbitStorage::View<Method, I, T> random{result};
            for (I i = result.GetCountOrbitEntries(); i > 0; --i) {
                T x{}, y{};
                random.Read(i - 1, x, y);
                const Point sample{OrbitStorage::Blocks::Bits(x.getMantissa()),
                                   OrbitStorage::Blocks::Bits(y.getMantissa()),
                                   x.getExp(),
                                   y.getExp()};
                ASSERT_TRUE(sample == out.Samples[i - 1]);
            }
        }
    });
    const auto &table = *result.GetLaReference();
    for (size_t i = 0; i < table.LogicalRows(); ++i) {
        const auto row = table.LogicalRow(i);
        out.Rows.push_back({LA::PayloadKey::Read(row), row.LAi.NextStageLAIndex});
    }
    ASSERT_EQ(trace.m_Pixels.size(), out.Counts.size());
    for (size_t i = 0; i < out.Counts.size(); ++i) {
        ASSERT_TRUE(trace.m_Pixels[i].m_Complete);
        ASSERT_EQ(trace.m_Pixels[i].m_Count, out.Counts[i]);
    }
    for (const auto &e : trace.m_Pixels.front().m_Events) {
        const bool scalar = e.m_Kind == CpuTraceEvent::Kind::Scalar;
        ASSERT_FALSE(e.m_Kind == CpuTraceEvent::Kind::BLA);
        out.Events.push_back({scalar                                ? Kind::Scalar
                              : e.m_Kind == CpuTraceEvent::Kind::LA ? Kind::Jump
                                                                    : Kind::Transform,
                              e.m_Begin,
                              e.m_Escaped ? 0 : e.m_Length,
                              e.m_Stage,
                              scalar ? e.m_Reference : e.m_Slot});
    }
}

template <bool Device,
          bool Third,
          PerturbExtras Extras,
          class I,
          class Source,
          class S,
          class Target,
          class M>
void
CheckLayout(Fractal &camera,
            const std::filesystem::path &directory,
            RenderAlgorithmEnum algorithm,
            unsigned view,
            I limit)
{
    constexpr bool paired = !std::is_same_v<Target, Source>;
    constexpr bool single = std::is_same_v<S, float>;
    constexpr bool hdr = !std::is_same_v<Source, S>;
    constexpr bool rc = Extras == PerturbExtras::SimpleCompression;
    camera.GetRenderPool()->Drain();
    camera.View(view, false);
    camera.ResetDimensions(12, 8, 1);
    camera.SetIterType(sizeof(I) == 4 ? IterTypeEnum::Bits32 : IterTypeEnum::Bits64);
    camera.SetNumIterations<I>(limit);
    camera.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.GetLAParameters() = LAParameters{};
    ASSERT_TRUE(camera.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    camera.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    Readback baseline;
    const auto capture = [&]<bool Indexed, bool Packed>(OrbitStorage::Options options) {
        // Paired raw/RC references are converted before upload. Packed
        // references retain the source words until the device reader runs.
        using Host = std::conditional_t<Packed, Source, Target>;
        ASSERT_TRUE(OrbitStorage::IsPacked(options.Method) == Packed);
        camera.GetRenderPool()->Drain();
        camera.GetLAParameters().SetStorage(Indexed ? LAParameters::Storage::Deduplicated
                                                    : LAParameters::Storage::Dense);
        camera.SetOrbitStorage(options);
        ASSERT_TRUE(camera.GetOrbitStorage() == options);
        camera.ForceRecalc();
        camera.PrepareReferenceForCurrentView();
        const auto filename = std::string(GetRenderAlgorithmTupleEntry(algorithm).AlgorithmStr) + "-" +
                              std::to_string(view) + "-" + OrbitStorage::Describe(options.Method).Key +
                              (options.Upload == OrbitStorage::Dictionary::Direct ? "-direct" : "") +
                              ".fsos";
        size_t importedGeneration{};
        if constexpr (Packed) {
            // The companion file lets Lean compare the actual on-disk
            // recovery stream to the words served to both renderers.
            // With tracing disabled the scoped test directory owns the file.
            const auto path = FractalShark::Platform::FromFsPath(directory / (filename + ".im"));
            camera.SaveRefOrbit(CompressToDisk::ExactImagina, path);
            camera.LoadRefOrbit(
                nullptr, CompressToDisk::MaxCompressionImagina, ImaginaSettings::ConvertToCurrent, path);
            RefOrbitDetails details{};
            camera.GetSomeDetails(details);
            ASSERT_TRUE(details.Imported && details.Storage == options.Method);
            importedGeneration = details.Generation;
            ASSERT_TRUE(importedGeneration != 0);
        }
        CpuRenderTrace cpu;
        if constexpr (Device)
            camera.CalcFractal(true);
        else {
            ScopedCpuRenderTrace recording{cpu};
            camera.CalcFractal(true);
        }
        Readback frame;
        ReadCounts(camera, frame);
        const auto *result = OrbitStorageTraceAccess::Lookup<I, Source, S, Host, Extras, Third>(camera);
        ASSERT_TRUE(result && result->GetLaReference());
        if constexpr (Packed)
            ASSERT_EQ(result->GetGenerationNumber(), importedGeneration);
        ASSERT_TRUE((result->GetBlocks() != nullptr) == (Packed));
        const auto &table = *result->GetLaReference();
        ASSERT_TRUE(table.UsesDeduplication() == Indexed);
        ASSERT_TRUE(table.ValidateTablesForOrbit(result->GetCountOrbitEntries()));
        if constexpr (Device) {
            const auto cx = OrbitStorageTraceAccess::Center<Target>(
                camera, result->GetHiX() - camera.GetPtz().GetMinX());
            const auto cy = OrbitStorageTraceAccess::Center<Target>(
                camera, result->GetHiY() - camera.GetPtz().GetMaxY());
            const auto *encoded = result->GetBlocks();
            const DeviceInput<I, Host, Extras> input{
                *result->GetLaReference(),
                result->GetCountOrbitEntries(),
                static_cast<I>(result->GetCompressedOrUncompressedOrbitSize()),
                result->GetPeriodMaybeZero(),
                result->GetOrbitXLow(),
                result->GetOrbitYLow(),
                encoded ? nullptr : result->GetOrbitData(),
                encoded ? &encoded->GetView() : nullptr};
            ReadDevice<I, Host, Target, M, Extras>(input, Third, cx, cy, limit, frame);
        } else {
            ReadHost(*result, cpu, frame);
        }
        if constexpr (Device) {
            ASSERT_EQ(frame.Stages.size(), static_cast<size_t>(table.GetLAStageCount()));
        }
        for (I i = 0; i < table.GetLAStageCount(); ++i) {
            LAStageInfo<I, Target> stage;
            stage = table.GetLAStages()[i];
            const Stage expected{
                stage.LAIndex, stage.MacroItCount, LA::PayloadKey::Field(stage.LAThresholdC)};
            if constexpr (Device) {
                ASSERT_TRUE(frame.Stages[i] == expected);
            } else {
                frame.Stages.push_back(expected);
            }
        }
        ASSERT_TRUE(!frame.Events.empty() && !frame.Counts.empty());
        const auto &last = frame.Events.back();
        ASSERT_EQ(last.Begin + last.Length, frame.Counts.front());
        if constexpr (Indexed) {
            ASSERT_TRUE(frame.Samples == baseline.Samples);
            ASSERT_TRUE(frame.Stages == baseline.Stages);
            ASSERT_TRUE(frame.Rows == baseline.Rows);
            ASSERT_TRUE(frame.Events == baseline.Events);
            ASSERT_TRUE(frame.Counts == baseline.Counts);
            if (!directory.empty()) {
                Writer writer;
                writer.Write<Target, M>(directory / filename,
                                        Device,
                                        Third,
                                        hdr,
                                        paired,
                                        single,
                                        limit,
                                        camera.GetRenderWidth(),
                                        camera.GetRenderHeight(),
                                        *result,
                                        baseline,
                                        frame);
            }
        } else
            baseline = std::move(frame);
    };
    if constexpr (rc) {
        // The reference is identical across the two row layouts. RC makes
        // no promise of equality with the uncompressed source.
        capture.template operator()<false, false>({OrbitStorage::Mode::LossyRC});
        capture.template operator()<true, false>({OrbitStorage::Mode::LossyRC});
    } else {
        capture.template operator()<false, false>({});
        capture.template operator()<true, false>({});
        // Exercise every mask capacity as well as both CUDA upload policies.
        capture.template operator()<true, true>(
            {OrbitStorage::Mode::LosslessFma, OrbitStorage::Dictionary::Packed, 32});
        capture.template operator()<true, true>(
            {OrbitStorage::Mode::LosslessFmaBitmap, OrbitStorage::Dictionary::Packed, 128});
        capture.template operator()<true, true>(
            {OrbitStorage::Mode::LosslessFixedBitmap, OrbitStorage::Dictionary::Packed, 64});
        if constexpr (Device)
            capture.template operator()<true, true>(
                {OrbitStorage::Mode::LosslessFixedBitmap, OrbitStorage::Dictionary::Direct, 64});
    }
}

// Use precisely the same camera, counter width, iteration budget and
// arithmetic for both physical layouts and all five methods.
template <bool Device, bool Third, class I, class Source, class S, class Target, class M>
void
Check(Fractal &camera,
      const std::filesystem::path &directory,
      RenderAlgorithmEnum algorithm,
      unsigned view,
      I limit)
{
    CheckLayout<Device, Third, PerturbExtras::Disable, I, Source, S, Target, M>(
        camera, directory, algorithm, view, limit);
    CheckLayout<Device, Third, PerturbExtras::SimpleCompression, I, Source, S, Target, M>(
        camera, directory, algorithm, view, limit);
}

} // namespace OrbitStorageTrace
} // namespace FractalShark::Tests
