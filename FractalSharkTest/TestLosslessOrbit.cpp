#include "Crc64Ecma.h"
#include "Environment.h"
#include "ExactImagina.h"
#include "Fractal.h"
#include "FractalSharkCli/CliArguments.h"
#include "LAReference.h"
#include "LAv3Construction.h"
#include "LosslessOrbitBuilder.h"
#include "LosslessTraceRunner.h"
#include "PerturbationResults.h"
#include "RecommendedSettings.h"
#include "ReferenceOrbitView.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace FractalShark::Tests {
namespace {

// Build a predictable stream with both reserved escape codes, wide values,
// carries across binades and signed zeros. Every expected value comes from
// the original words, never from decoding another compressed representation.
std::vector<Lossless::Sample>
MakeSamples(bool extended)
{
    const auto wrap = [extended](double x, double y) {
        Lossless::Sample value{x, y};
        if (extended) {
            value.X = Lossless::Unfold(x, value.Ex);
            value.Y = Lossless::Unfold(y, value.Ey);
        }
        return value;
    };
    std::vector<Lossless::Sample> samples{wrap(0.0, 0.0)};
    constexpr double cx = -0.125, cy = 0.25;
    double x = cx, y = cy;
    for (uint32_t i = 1; i < 800; ++i) {
        samples.push_back(wrap(x, y));
        const double next = std::fma(x, x, std::fma(-y, y, cx));
        y = std::fma(x + x, y, cy);
        x = next;
        const int delta = i % 31 == 3 ? -8 : i % 31 == 6 ? -128 : i % 31 == 9 ? 127 : 0;
        x = Lossless::Number(Lossless::Bits(x) + delta);
        y = Lossless::Number(Lossless::Bits(y) + delta);
    }

    // A short false candidate, a shared prefix, then a longer match that
    // crosses the first alias and a final partial block of pending matches.
    const auto appendPrefix = [&](size_t n) {
        for (size_t i = 1; i <= n; ++i) {
            const auto point = samples[i];
            samples.push_back(point);
        }
    };
    appendPrefix(255);
    samples.push_back(wrap(0.0, -0.0));
    appendPrefix(410);
    samples.push_back(wrap(-0.0, -0.0));
    const auto firstRun = samples.size();
    for (unsigned n = 0; n < 12; ++n)
        appendPrefix(firstRun - 1);
    if (extended) {
        samples.push_back({1.125, -1.25, -12000, 32000});
        samples.push_back({-0.0, 0.0, INT32_MIN, INT32_MAX});
        samples.push_back({-0.5, 1.375, 3, -1023});
        samples.push_back({1.0, -1.5, -1022, 1023});
    } else {
        samples.push_back({-0.0, std::numeric_limits<double>::denorm_min()});
        samples.push_back(
            {std::numeric_limits<double>::infinity(), Lossless::Number(0xfff8000000000312ull)});
    }
    appendPrefix(87);
    return samples;
}

void
CheckStream(const Lossless::Orbit &orbit, const std::vector<Lossless::Sample> &expected)
{
    const auto &view = orbit.GetView();
    ASSERT_EQ(view.Count, expected.size());
    ASSERT_TRUE(view.PhysicalCount < 1500);
    ASSERT_TRUE(view.SpanCount > 2);
    ASSERT_TRUE(view.Bytes() < 4 * view.Count);
    Lossless::Cursor sequential;
    for (size_t i = 0; i < expected.size(); ++i)
        ASSERT_TRUE(orbit.Read(sequential, i) == expected[i]);
    std::mt19937_64 random{1234};
    Lossless::Cursor jumps;
    for (size_t i = 0; i < 4096; ++i) {
        const auto index = random() % expected.size();
        ASSERT_TRUE(orbit.Read(jumps, index) == expected[index]);
        ASSERT_TRUE(orbit.Read(jumps, index) == expected[index]);
        if (index + 1 < expected.size())
            ASSERT_TRUE(orbit.Read(jumps, index + 1) == expected[index + 1]);
    }
    ASSERT_TRUE(orbit.Read(jumps, view.Count) == Lossless::Sample{});
}
} // namespace

TEST(LosslessOrbit_CliSelection)
{
    std::ostringstream errors;
    std::string validation;
    const auto request = [&](const char *algorithm, const char *predictor) {
        Cli::CliArgs args;
        ASSERT_TRUE(Cli::ParseArgs({"--builtin-view",
                                    "5",
                                    "--out",
                                    "test.png",
                                    "--render-algorithm",
                                    algorithm,
                                    predictor,
                                    "--la-grouping",
                                    "medium",
                                    "--la-storage",
                                    "deduplicated"},
                                   args,
                                   errors));
        ASSERT_TRUE(Cli::ValidateRenderArgs(args, validation, false));
        ASSERT_TRUE(args.LAGrouping == LAParameters::Grouping::Medium);
        ASSERT_TRUE(args.LAStorage == LAParameters::Storage::Deduplicated);
        return args.LosslessOrbit;
    };
    ASSERT_TRUE(request("GpuHDRx32PerturbedLAv2", "--lossless-orbit") == Lossless::Predictor::Fma);
    ASSERT_TRUE(request("Gpu1x64PerturbedLAv3", "--lossless-orbit=fma") == Lossless::Predictor::Fma);
    ASSERT_TRUE(request("Gpu2x32PerturbedLAv2", "--lossless-orbit=fma-bitmap") ==
                Lossless::Predictor::FmaBitmap);
    ASSERT_TRUE(request("GpuHDRx2x32PerturbedLAv3", "--lossless-orbit=fixed") ==
                Lossless::Predictor::Fixed);

    // RC already specifies the orbit. The row representation remains free.
    Cli::CliArgs rc;
    ASSERT_TRUE(!rc.LAStorage && !rc.LosslessOrbit);
    ASSERT_TRUE(Cli::ParseArgs({"--builtin-view",
                                "5",
                                "--out",
                                "test.png",
                                "--render-algorithm",
                                "GpuHDRx64PerturbedRCLAv3",
                                "--la-storage",
                                "dense"},
                               rc,
                               errors));
    ASSERT_TRUE(rc.LAStorage == LAParameters::Storage::Dense);
    ASSERT_TRUE(Cli::ValidateRenderArgs(rc, validation, false));
    rc.LAStorage = LAParameters::Storage::Deduplicated;
    rc.LAGrouping = LAParameters::Grouping::Compact;
    ASSERT_TRUE(Cli::ValidateRenderArgs(rc, validation, false));
    rc.LosslessOrbit = Lossless::Predictor::Fma;
    ASSERT_FALSE(Cli::ValidateRenderArgs(rc, validation, false));
    rc.RenderAlgorithm = "Gpu1x64PerturbedLAv2PO";
    ASSERT_FALSE(Cli::ValidateRenderArgs(rc, validation, false));
    rc.LAStorage.reset();
    ASSERT_FALSE(Cli::ValidateRenderArgs(rc, validation, false));
    rc.LAGrouping.reset();
    ASSERT_TRUE(Cli::ValidateRenderArgs(rc, validation, false));

    Cli::CliArgs invalid;
    ASSERT_FALSE(Cli::ParseArgs({"--lossless-orbit=unknown"}, invalid, errors));
    ASSERT_FALSE(Cli::ParseArgs({"--la-storage", "unknown"}, invalid, errors));
    Cli::CliArgs batch;
    batch.BatchPath = "test.txt";
    ASSERT_TRUE(Cli::ValidateBatchArgs(batch, validation));
    batch.LAStorage = LAParameters::Storage::Dense;
    ASSERT_FALSE(Cli::ValidateBatchArgs(batch, validation));
}

TEST(LosslessOrbit_StreamingRandomSequentialAndAliases)
{
    for (bool extended : {false, true}) {
        const auto expected = MakeSamples(extended);
        for (auto method : {Lossless::Predictor::Fma,
                            Lossless::Predictor::Wide,
                            Lossless::Predictor::Fixed,
                            Lossless::Predictor::FmaBitmap}) {
            for (auto block : {32u, 64u, 128u}) {
                Lossless::Orbit orbit{{method, Lossless::Dictionary::Automatic, block},
                                      extended,
                                      false,
                                      HighPrecision{-0.125},
                                      HighPrecision{0.25},
                                      AddPointOptions::DontSave,
                                      L""};
                Lossless::Cursor live;
                for (size_t i = 0; i < expected.size(); ++i) {
                    orbit.Append(expected[i]);
                    ASSERT_TRUE(orbit.Read(live, i) == expected[i]);
                    if (i && i % 67 == 0)
                        ASSERT_TRUE(orbit.Read(live, i / 2) == expected[i / 2]);
                }
                // A live read after a repeated interval addresses physical
                // words. Cross that same interval after Seal with the live
                // cursor, including the first transition into a shared span.
                ASSERT_TRUE(orbit.Read(live, 1023) == expected[1023]);
                orbit.Seal();
                for (int index = 1024; index <= 1056; ++index)
                    ASSERT_TRUE(orbit.Read(live, index) == expected[index]);
                CheckStream(orbit, expected);
                const auto copy = orbit.Copy(AddPointOptions::DontSave, L"");
                CheckStream(*copy, expected);
            }
        }
    }
}

TEST(LosslessOrbit_Binary32StorageAndExceptionalWords)
{
    for (bool extended : {false, true}) {
        auto expected = MakeSamples(extended);
        for (auto &value : expected) {
            value.X = Lossless::ExpandSingle(static_cast<float>(value.X));
            value.Y = Lossless::ExpandSingle(static_cast<float>(value.Y));
        }
        // Test native binary32 fields, including signaling NaNs, both zero
        // signs and a change of HDR normalization partway through a block.
        expected.push_back(Lossless::Sample::Capture(std::bit_cast<float>(0xff800123u),
                                                     std::bit_cast<float>(0x00000001u)));
        expected.push_back(Lossless::Sample::Capture(std::bit_cast<float>(0x7fc01234u), -0.f));
        for (auto method : {Lossless::Predictor::Fma,
                            Lossless::Predictor::FmaBitmap,
                            Lossless::Predictor::Fixed,
                            Lossless::Predictor::Wide}) {
            for (auto block : {32u, 64u, 128u}) {
                Lossless::Orbit orbit{{method, Lossless::Dictionary::Packed, block},
                                      extended,
                                      true,
                                      HighPrecision{-0.125},
                                      HighPrecision{0.25},
                                      AddPointOptions::DontSave,
                                      L""};
                Lossless::Cursor live;
                for (size_t i = 0; i < expected.size(); ++i) {
                    orbit.Append(expected[i]);
                    ASSERT_TRUE(orbit.Read(live, i) == expected[i]);
                }
                orbit.Seal();
                ASSERT_TRUE(orbit.GetView().Single);
                CheckStream(orbit, expected);
                auto copy = orbit.Copy(AddPointOptions::DontSave, L"");
                CheckStream(*copy, expected);
            }
        }
    }
    // Exercise all finite binary32 exponent bins, payload bits and signs
    // through the common CPU cursor's carrier independently of the codec.
    std::mt19937 random{1952};
    for (unsigned i = 0; i < 32768; ++i) {
        const auto bits = static_cast<uint32_t>(random());
        const auto carried = Lossless::ExpandSingle(std::bit_cast<float>(bits));
        ASSERT_EQ(std::bit_cast<uint32_t>(Lossless::RestoreSingle(carried)), bits);
    }
}

TEST(LosslessOrbit_EscapeTail)
{
    // A short reference can fit in a single block. The final few points
    // frequently leave [-2, 2] before the producer stops.
    for (const auto method :
         {Lossless::Predictor::Fma, Lossless::Predictor::Fixed, Lossless::Predictor::FmaBitmap}) {
        Lossless::Orbit orbit{{method, Lossless::Dictionary::Packed, 64},
                              true,
                              false,
                              HighPrecision{0},
                              HighPrecision{0},
                              AddPointOptions::DontSave,
                              L""};
        std::vector<Lossless::Sample> expected;
        for (size_t i = 0; i < 59; ++i) {
            Lossless::Sample sample;
            sample.X = Lossless::Unfold(i < 56 ? 0.0 : (i - 55) * 2.125, sample.Ex);
            sample.Y = Lossless::Unfold(i < 56 ? 0.0 : -0.375, sample.Ey);
            orbit.Append(sample);
            expected.push_back(sample);
        }
        orbit.Seal();
        ASSERT_TRUE(orbit.GetView().Bytes() < expected.size() * sizeof(Lossless::Sample) / 2);
        Lossless::Cursor cursor;
        for (size_t i = 0; i < expected.size(); ++i)
            ASSERT_TRUE(orbit.Read(cursor, i) == expected[i]);
    }
}

TEST(LosslessOrbit_BlockBoundariesAndLargeLogicalIndices)
{
    for (unsigned size : {1u, 2u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 257u}) {
        Lossless::Orbit orbit{
            {}, false, false, HighPrecision{0}, HighPrecision{0}, AddPointOptions::DontSave, L""};
        for (unsigned i = 0; i < size; ++i)
            orbit.Append({i % 2 ? -0.0 : 0.0, 0.0});
        orbit.Seal();
        ASSERT_EQ(orbit.GetView().SpanCount, 0u);
        Lossless::Cursor cursor;
        for (unsigned i = size; i; --i)
            ASSERT_EQ(Lossless::Bits(orbit.Read(cursor, i - 1).X), (i - 1) % 2 ? Lossless::Sign : 0u);
    }
    // Exercise 64-bit mapping and physical offsets without constructing a
    // large orbit. Only the final two logical ranges are dereferenced.
    constexpr uint64_t first = (uint64_t{1} << 33) + 55;
    const uint64_t spans[]{0, 0, first, 1, first + 3, 0};
    const uint64_t words[]{
        Lossless::Bits(-0.0), 0, Lossless::Bits(1.0), 0, Lossless::Bits(2.0), 0, Lossless::Bits(3.0), 0};
    const uint64_t offsets[]{Lossless::LiteralBlock, 8};
    const Lossless::View view{words, offsets, spans, first + 4, 4, 3};
    Lossless::Cursor cursor;
    ASSERT_EQ(cursor.Read(view, first).X, 1.0);
    ASSERT_EQ(cursor.Read(view, first + 1).X, 2.0);
    ASSERT_EQ(cursor.Read(view, first + 2).X, 3.0);
    ASSERT_EQ(Lossless::Bits(cursor.Read(view, first + 3).X), Lossless::Sign);
    ASSERT_EQ(cursor.Read(view, first + 1).X, 2.0);
}

TEST(LosslessOrbit_MapsAndValidatesNativeStreams)
{
    const auto expected = MakeSamples(true);
    const auto path =
        std::filesystem::temp_directory_path() /
        ("fractalshark-lossless-" + std::to_string(Platform::CurrentProcessId()) + ".FullOrbit");
    ASSERT_FALSE(std::filesystem::exists(path));
    struct Cleanup {
        std::filesystem::path Path;
        ~Cleanup()
        {
            std::error_code error;
            std::filesystem::remove(Path, error);
        }
    } cleanup{path};

    std::stringstream metadata;
    {
        Lossless::Orbit orbit{{Lossless::Predictor::Fixed, Lossless::Dictionary::Packed, 128},
                              true,
                              false,
                              HighPrecision{-0.125},
                              HighPrecision{0.25},
                              AddPointOptions::EnableWithSave,
                              path.wstring()};
        for (const auto &sample : expected)
            orbit.Append(sample);
        orbit.Seal();
        orbit.WriteMetadata(metadata);
        CheckStream(orbit, expected);
    }
    {
        // Native HDR metadata finishes its previous field in hexadecimal.
        auto loaded =
            Lossless::Orbit::Open(metadata >> std::hex, true, false, expected.size(), path.wstring());
        ASSERT_TRUE(loaded != nullptr);
        CheckStream(*loaded, expected);
    }
    // A malformed directory must be rejected before the CUDA upload.
    std::stringstream invalid{"400 99999999 4 64 0 0 0 0 0 0"};
    ASSERT_FALSE(Lossless::Orbit::Open(invalid, true, false, expected.size(), path.wstring()));
    std::stringstream truncated{metadata.str()};
    std::filesystem::resize_file(path, 16);
    ASSERT_FALSE(Lossless::Orbit::Open(truncated, true, false, expected.size(), path.wstring()));
}

namespace {
template <class I>
void
CheckRowDirectory(const std::wstring &name)
{
    using Row = LAInfoDeep<I, double, double, PerturbExtras::Disable>;
    constexpr size_t page = LA::RowDirectory<I>::PageSize;
    constexpr size_t count = 2 * page + 83;
    const auto makeRow = [](size_t i) {
        // Indexed, dense, indexed. The last page contains signed zeros
        // and distinct NaN payloads that numerical comparison would lose.
        Row row;
        row.LAi.NextStageLAIndex = static_cast<I>((uint64_t{9} << 32) + 17 * i);
        row.LAi.StepLength = i % 5 + 1;
        if (i >= page && i < 2 * page)
            row.LAThreshold = static_cast<double>(i);
        if (i >= 2 * page)
            row.LAThreshold = i % 2 ? -0.0 : 0.0;
        row.LAThresholdC = std::bit_cast<double>(0x7ff8000000000001ull + i % 2);
        return row;
    };
    const auto compare = [](const auto &expected, const auto &actual) {
        ASSERT_TRUE(LA::PayloadKey::Read(expected) == LA::PayloadKey::Read(actual));
        ASSERT_EQ(expected.LAi.NextStageLAIndex, actual.LAi.NextStageLAIndex);
    };
    size_t records{}, physical{};
    {
        GrowableVector<Row> rows{AddPointOptions::EnableWithSave, name.c_str()};
        LA::RowIndex<I> index;
        // Force collisions between all inter-page candidates.
        LA::RowWriter<I, Row> writer{rows, index, 1};
        for (size_t i = 0; i < count; ++i) {
            if ((i + 1) % page == 0) {
                writer.Push(makeRow(i + 3));
                writer.Pop();
            }
            writer.Push(makeRow(i));
            compare(makeRow(i), writer.Read(i));
            compare(makeRow(i / 2), writer.Read(i / 2));
        }
        writer.Seal();
        ASSERT_EQ(index.IndexedPages(), 2u);
        ASSERT_EQ(index.Logical(), count);
        ASSERT_TRUE(rows.GetSize() >= page && rows.GetSize() < page + 83);
        for (size_t i = count; i != 0; --i)
            compare(makeRow(i - 1), writer.Read(i - 1));
        records = index.RecordWords();
        physical = rows.GetSize();
        LA::RowIndex<I> copy;
        copy.Copy(index, AddPointOptions::DontSave, L"");
        ASSERT_EQ(copy.WordCount(), index.WordCount());
        ASSERT_TRUE(std::equal(
            index.View().Records, index.View().Records + index.WordCount(), copy.View().Records));
        rows.Trim();
    }
    {
        LA::RowIndex<I> mapped;
        ASSERT_TRUE(mapped.Open(name, count, records, physical));
        GrowableVector<Row> rows{AddPointOptions::OpenExistingWithSave, name.c_str()};
        for (size_t i = 0; i < count; ++i) {
            const auto location = mapped.View().Locate(i);
            auto row = rows[location.Physical];
            row.LAi.NextStageLAIndex = location.Next(row.LAi.NextStageLAIndex);
            compare(makeRow(i), row);
        }
    }
    const auto path = Platform::ToFsPath(name + L".index");
    {
        // A future or out-of-range physical ID cannot be trusted on reload.
        std::fstream file{path, std::ios::binary | std::ios::in | std::ios::out};
        const uint32_t invalid = UINT32_MAX;
        file.write(reinterpret_cast<const char *>(&invalid), sizeof(invalid));
        ASSERT_TRUE(file.good());
    }
    {
        LA::RowIndex<I> corrupt;
        ASSERT_FALSE(corrupt.Open(name, count, records, physical));
    }
    std::filesystem::resize_file(path, sizeof(uint32_t));
    LA::RowIndex<I> truncated;
    ASSERT_FALSE(truncated.Open(name, count, records, physical));
}
} // namespace

TEST(LosslessRows_PagesAndMappedSidecars)
{
    RenderTests::ScopedDirectory directory{"LosslessRows_PagesAndMappedSidecars"};
    CheckRowDirectory<uint32_t>(L"short.LAs");
    CheckRowDirectory<uint64_t>(L"long.LAs");
    // A partition is allowed to begin above the 32-bit physical boundary.
    const uint32_t pages[]{120, 7, 0, 0};
    const uint32_t words[]{71, 5, 19};
    const LA::RowDirectory<uint64_t> directoryView{words, pages};
    const auto slot = directoryView.Locate(0);
    ASSERT_EQ(slot.Physical, (uint64_t{7} << 32) + 191);
    ASSERT_EQ(slot.Next(0), (uint64_t{19} << 32) + 5);
}

TEST(LosslessOrbit_CpuTraceReplay)
{
    const auto output = LosslessTrace::TraceDirectory();
    RenderTests::ScopedDirectory directory{"LosslessOrbit_CpuTraceReplay"};
    MPIRPrecision precision{256};
    Fractal camera{12, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    LosslessTrace::Check<false,
                         false,
                         PerturbExtras::Disable,
                         uint32_t,
                         HDRFloat<float>,
                         float,
                         HDRFloat<float>,
                         float>(camera, output, RenderAlgorithmEnum::Cpu32PerturbedBLAV2HDR, 5, 8192);
    LosslessTrace::Check<false,
                         false,
                         PerturbExtras::Disable,
                         uint64_t,
                         HDRFloat<double>,
                         double,
                         HDRFloat<double>,
                         double>(camera, output, RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR, 28, 40000);
}

TEST(LosslessOrbit_NativeCpuBackends)
{
    MPIRPrecision precision{256};
    Fractal fractal{8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    fractal.GetRenderPool()->Drain();
    fractal.View(5, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    fractal.SetNumIterations<uint64_t>(2048);
    RefOrbitCalc calculator{fractal, UINT64_MAX};
    calculator.SetOptions(AddPointOptions::DontSave);
    const auto check = [&]<class T>() {
        const auto build = [&](bool packed) {
            fractal.SetLosslessOrbit(packed);
            return calculator.GetAndCreateUsefulPerturbationResults<uint64_t,
                                                                    T,
                                                                    double,
                                                                    PerturbExtras::Disable,
                                                                    RefOrbitCalc::Extras::IncludeLAv2>(
                fractal.GetPtz());
        };
        const auto *raw = build(false);
        ASSERT_TRUE(raw && raw->GetOrbitData() && !raw->GetLossless());
        const auto count = raw->GetCountOrbitEntries();
        ASSERT_TRUE(count > 256);
        for (auto method :
             {Lossless::Predictor::Fma, Lossless::Predictor::Fixed, Lossless::Predictor::FmaBitmap}) {
            fractal.SetLosslessOptions({method});
            const auto *packed = build(true);
            ASSERT_TRUE(packed && !packed->GetOrbitData() && packed->GetLossless());
            ASSERT_TRUE(packed->GetLossless()->GetOptions().Method == method);
            ASSERT_EQ(count, packed->GetCountOrbitEntries());
            ASSERT_EQ(raw->GetPeriodMaybeZero(), packed->GetPeriodMaybeZero());
            ASSERT_EQ(raw->GetLaReference()->GetLAs().GetSize(),
                      packed->GetLaReference()->GetLAs().GetSize());
            RuntimeDecompressor reader{*packed};
            for (size_t i = 0; i < count; ++i) {
                T x, y;
                packed->GetComplex(reader, i, x, y);
                const auto &entry = raw->GetOrbitData()[i];
                ASSERT_TRUE(Lossless::Sample::Capture(x, y) ==
                            Lossless::Sample::Capture(entry.x, entry.y));
            }
            OrbitDensity flat{64, 64, -2, 2, 4, 4}, compressed{64, 64, -2, 2, 4, 4};
            flat.AddSamples(std::span{raw->GetOrbitData(), static_cast<size_t>(count)});
            compressed.AddLossless(*packed->GetLossless(), 0);
            ASSERT_TRUE(flat.SameCounts(compressed));
            ASSERT_TRUE(packed == build(true));
        }
        ASSERT_TRUE(raw == build(false));
        calculator.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    };
    for (const auto algorithm :
         {RefOrbitCalc::PerturbationAlg::STPeriodicity,
          RefOrbitCalc::PerturbationAlg::MTPeriodicity3,
          RefOrbitCalc::PerturbationAlg::MTPeriodicity9Karatsuba,
          RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision}) {
        calculator.SetPerturbationAlg(algorithm);
        check.template operator()<double>();
        check.template operator()<HDRFloat<double>>();
    }
}

// Reuse keeps its intermediate MPIR trajectory independent of the
// published per-pixel words. Exercise both the original and replay writer
// while changing storage across the two generations of the same cache.
TEST(LosslessOrbit_IntermediateReplay)
{
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera{8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.View(5, false);
    camera.SetIterType(IterTypeEnum::Bits64);
    camera.SetNumIterations<uint64_t>(18000);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    // Both producers detect the 16045-step return here. On a short
    // real-axis fixture the MT producer can legitimately have no detected
    // period, which would select fresh generation instead of replay.
    const PointZoomBBConverter wide{camera.GetPtz()};
    const auto nearby = wide.GetPtX() + (wide.GetMaxY() - wide.GetMinY()) / HighPrecision{8};
    const auto imaginary = wide.GetPtY();
    const PointZoomBBConverter narrow{nearby,
                                      imaginary,
                                      wide.GetZoomFactor() * HighPrecision{1024},
                                      PointZoomBBConverter::TestMode::Disabled};

    for (const auto backend : {RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed,
                               RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3}) {
        std::vector<Lossless::Sample> expected;
        for (unsigned mode = 0; mode < 4; ++mode) {
            ASSERT_TRUE(camera.RecenterViewCalc(wide));
            RefOrbitCalc cache{camera, UINT64_MAX};
            cache.SetPerturbationAlg(backend);
            cache.SetReferencePrecisionOverride(512);
            const auto fetch = [&](bool packed) {
                camera.SetLosslessOrbit(packed);
                return cache.GetAndCreateUsefulPerturbationResults<uint64_t,
                                                                   HDRFloat<double>,
                                                                   double,
                                                                   PerturbExtras::Disable,
                                                                   RefOrbitCalc::Extras::None>(
                    camera.GetPtz());
            };
            const bool packedSource = (mode & 1) != 0;
            const bool packedReplay = (mode & 2) != 0;
            const auto *source = fetch(packedSource);
            ASSERT_TRUE(source && source->GetAuthoritativePrecisionInBits());
            ASSERT_TRUE((source->GetLossless() != nullptr) == packedSource);
            ASSERT_TRUE(source->GetPeriodMaybeZero() >= 5);
            ASSERT_TRUE(camera.RecenterViewCalc(narrow));
            cache.ResetGuess(nearby, imaginary);
            const auto *result = fetch(packedReplay);
            ASSERT_TRUE(result && result != source);
            ASSERT_TRUE((result->GetLossless() != nullptr) == packedReplay);
            ASSERT_TRUE(result->GetReferencePrecisionKey().ReplayAnchorBits > 0);
            std::vector<Lossless::Sample> samples;
            RuntimeDecompressor reader{*result};
            for (size_t i = 0; i < result->GetCountOrbitEntries(); ++i) {
                HDRFloat<double> x, y;
                result->GetComplex(reader, i, x, y);
                samples.push_back(Lossless::Sample::Capture(x, y));
            }
            if (!mode)
                expected = samples;
            ASSERT_TRUE(!expected.empty() && expected == samples);
        }
    }
}

// Exercise existing Imagina files independently of FractalShark's writer.
// UseSaved is the ordinary reader and selects the numeric layout in the file.
// ConvertToCurrent must encode the final, corrected samples without another
// rounding step. The plain double destination names a CUDA renderer only to
// select that layout. Reading and comparing the two streams is CPU-only.
TEST(LosslessOrbit_ExistingImagina)
{
    RenderTests::ScopedDirectory directory{"LosslessOrbit_ExistingImagina"};
    MPIRPrecision precision{256};
    Fractal camera{32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.SetIterType(IterTypeEnum::Bits32);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));

    const auto check = [&]<class T>(const wchar_t *name, RenderAlgorithmEnum destination) {
        const auto fixture = Platform::FindEmbeddedImaginaFixture(name);
        ASSERT_TRUE(fixture.has_value());
        const auto file = std::filesystem::current_path() / name;
        {
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char *>(fixture->bytes.data()), fixture->bytes.size());
            out.close();
            ASSERT_TRUE(out.good());
        }
        // Keep all imports in the same cache, as in the application. Its
        // generation counter gives simultaneously live mappings unique names.
        RefOrbitCalc cache{camera, UINT64_MAX};
        const auto load = [&](ImaginaSettings mode) {
            const auto *loaded = cache.LoadOrbit(mode,
                                                 CompressToDisk::MaxCompressionImagina,
                                                 GetRenderAlgorithmTupleEntry(destination),
                                                 file.wstring(),
                                                 nullptr);
            ASSERT_TRUE(loaded);
            const auto *typed = cache.GetLast<uint32_t, T, PerturbExtras::Disable>();
            ASSERT_TRUE(loaded == typed);
            return typed;
        };

        camera.SetLosslessOrbit(false);
        // Imagina supplies binary64. CPU binary32 uses the existing import
        // conversion on both sides so only runtime storage differs.
        const auto *raw = load(Lossless::SingleSource<T> ? ImaginaSettings::ConvertToCurrent
                                                         : ImaginaSettings::UseSaved);
        ASSERT_TRUE(!raw->GetLossless() && raw->GetOrbitData() && raw->GetCountOrbitEntries() > 1);
        camera.SetLosslessOrbit(true);
        for (auto method :
             {Lossless::Predictor::Fma, Lossless::Predictor::Fixed, Lossless::Predictor::FmaBitmap}) {
            camera.SetLosslessOptions({method});
            const auto *encoded = load(ImaginaSettings::ConvertToCurrent);
            ASSERT_TRUE(encoded->GetLossless() && !encoded->GetOrbitData());
            ASSERT_TRUE(encoded->GetLossless()->GetOptions().Method == method);
            ASSERT_EQ(encoded->GetMaxIterations(), raw->GetMaxIterations());
            ASSERT_EQ(encoded->GetPeriodMaybeZero(), raw->GetPeriodMaybeZero());
            ASSERT_EQ(encoded->GetCountOrbitEntries(), raw->GetCountOrbitEntries());
            RuntimeDecompressor cursor{*encoded};
            for (uint32_t i = 0; i < raw->GetCountOrbitEntries(); ++i) {
                const auto &entry = raw->GetOrbitData()[i];
                T x, y;
                encoded->GetComplex(cursor, i, x, y);
                ASSERT_TRUE(Lossless::Sample::Capture(x, y) ==
                            Lossless::Sample::Capture(entry.x, entry.y));
            }
        }
    };
    check.template operator()<double>(L"View5.im", RenderAlgorithmEnum::Gpu1x64PerturbedLAv2);
    check.template operator()<HDRFloat<double>>(L"ViewEasy1.im",
                                                RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
    check.template operator()<HDRFloat<float>>(L"ViewEasy1.im",
                                               RenderAlgorithmEnum::Cpu32PerturbedBLAV2HDR);
}

TEST(LosslessOrbit_NativeHierarchyAndImagina)
{
    RenderTests::ScopedDirectory directory{"LosslessOrbit_NativeHierarchyAndImagina"};
    MPIRPrecision precision{256};
    Fractal camera{64, 48, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.View(5, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(18000);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    camera.SetLosslessOrbit(true);
    auto &parameters = camera.GetLAParameters();
    const auto v3 = LAv3::ConstructionParameters(parameters);
    const auto &box = camera.GetPtz();
    const auto fetch = [&](RefOrbitCalc &cache) {
        return cache.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                           HDRFloat<double>,
                                                           double,
                                                           PerturbExtras::Disable,
                                                           RefOrbitCalc::Extras::IncludeLAv2>(box);
    };
    const auto lookup = [](RefOrbitCalc &cache) {
        return cache.GetUsefulPerturbationResults<uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv2>();
    };
    const auto samples = [](const auto &result) {
        std::vector<Lossless::Sample> values;
        RuntimeDecompressor reader{result};
        for (uint32_t i = 0; i < result.GetCountOrbitEntries(); ++i) {
            HDRFloat<double> x, y;
            result.GetComplex(reader, i, x, y);
            values.push_back(Lossless::Sample::Capture(x, y));
        }
        return values;
    };
    std::vector<Lossless::Sample> expected;
    {
        RefOrbitCalc writer{camera, UINT64_MAX};
        writer.SetOptions(AddPointOptions::EnableWithSave);
        writer.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
        const auto *source = fetch(writer);
        ASSERT_TRUE(source && source->GetLossless() && source->GetLaReference()->ValidateTables());
        expected = samples(*source);
        const auto generation = source->GetUploadGeneration();
        const auto rows = source->GetLaReference()->GetLAs().GetSize();
        parameters.SetGrouping(LAParameters::Grouping::Fine);
        ASSERT_TRUE(lookup(writer) == source);
        ASSERT_TRUE(fetch(writer) == source);
        ASSERT_EQ(source->GetUploadGeneration(), generation);
        writer.SaveOrbit(CompressToDisk::MaxCompressionImagina, L"exact.im");
        parameters.SetGrouping(LAParameters::Grouping::Compact);
        ASSERT_TRUE(v3 != LAv3::ConstructionParameters(parameters));
        ASSERT_EQ(LAv3::ConstructionParameters(parameters).PeriodDivisor(false), 8);
        ASSERT_TRUE(lookup(writer) == nullptr);
        ASSERT_TRUE(fetch(writer) == source);
        ASSERT_TRUE(source->GetUploadGeneration() != generation);
        ASSERT_TRUE(source->GetLaReference()->GetLAs().GetSize() < rows);
        ASSERT_TRUE(samples(*source) == expected);
        writer.SaveAllOrbits();
    }
    {
        RefOrbitCalc reader{camera, UINT64_MAX};
        reader.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
        reader.LoadAllOrbits();
        for (auto grouping : {LAParameters::Grouping::Compact, LAParameters::Grouping::Default}) {
            parameters.SetGrouping(grouping);
            const auto *loaded = lookup(reader);
            ASSERT_TRUE(loaded);
            ASSERT_TRUE(loaded->GetLossless());
            ASSERT_TRUE(loaded->GetLaReference() && loaded->GetLaReference()->ValidateTables());
            ASSERT_TRUE(samples(*loaded) == expected);
        }
        camera.SetLosslessOrbit(false);
        ASSERT_TRUE(!lookup(reader));
        const auto *raw = fetch(reader);
        ASSERT_TRUE(raw && !raw->GetLossless() && samples(*raw) == expected);
        reader.SaveOrbit(CompressToDisk::MaxCompressionImagina, L"raw.im");
    }

    // Compare the actual corrected interchange samples. Imagina max is
    // independently lossy, so the pre-export reference is not the oracle.
    camera.SetIterType(IterTypeEnum::Bits64);
    std::vector<Lossless::Sample> imported;
    for (bool encoded : {false, true}) {
        camera.SetLosslessOrbit(encoded);
        RefOrbitCalc reader{camera, UINT64_MAX};
        const auto *base = reader.LoadOrbit(ImaginaSettings::ConvertToCurrent,
                                            CompressToDisk::MaxCompressionImagina,
                                            camera.GetRenderAlgorithm(),
                                            encoded ? L"raw.im" : L"exact.im",
                                            nullptr);
        ASSERT_TRUE(base);
        const auto *loaded = reader.GetLast<uint64_t, HDRFloat<double>, PerturbExtras::Disable>();
        ASSERT_TRUE(base == loaded);
        ASSERT_TRUE((loaded->GetLossless() != nullptr) == encoded);
        if (!encoded)
            imported = samples(*loaded);
        else
            ASSERT_TRUE(imported == samples(*loaded));
    }
    ASSERT_EQ(imported.size(), expected.size());
}

namespace {

std::vector<char>
ReadInterchange(const std::filesystem::path &path)
{
    std::ifstream in(path, std::ios::binary);
    ASSERT_TRUE(in.is_open());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

uint64_t
InterchangeWord(const std::vector<char> &data, size_t offset)
{
    ASSERT_TRUE(offset <= data.size() && data.size() - offset >= sizeof(uint64_t));
    uint64_t result{};
    std::memcpy(&result, data.data() + offset, sizeof(result));
    return result;
}

void
WriteInterchange(const std::filesystem::path &path, const std::vector<char> &data)
{
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    ASSERT_TRUE(out.good());
}

template <class Result>
std::vector<Lossless::Sample>
PublishedWords(const Result &result)
{
    std::vector<Lossless::Sample> expected;
    RuntimeDecompressor cursor{result};
    for (size_t i = 0; i < result.GetCountOrbitEntries(); ++i) {
        typename Result::Type x{}, y{};
        result.GetComplex(cursor, i, x, y);
        expected.push_back(Lossless::Sample::Capture(x, y));
    }
    return expected;
}

} // namespace

TEST(ExactImagina_PrecisionStorageAndStandardPreview)
{
    RenderTests::ScopedDirectory directory{"ExactImagina_PrecisionStorageAndStandardPreview"};
    MPIRPrecision precision{256};
    Fractal camera{32, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    // A binary32-representable radius and a reference spanning multiple
    // blocks even with the single-precision periodicity detector enabled.
    camera.View(25, false);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    const auto check = [&]<class I, class T>(bool packed, Lossless::Predictor method) {
        using Mantissa = std::conditional_t<Lossless::SingleSource<T>, float, double>;
        constexpr auto width = sizeof(I) == 8 ? IterTypeEnum::Bits64 : IterTypeEnum::Bits32;
        constexpr auto extras = PerturbExtras::Disable;
        camera.SetIterType(width);
        camera.SetNumIterations<I>(2048);
        camera.SetLosslessOrbit(packed);
        camera.SetLosslessOptions({method, Lossless::Dictionary::Packed, 64});
        RefOrbitCalc cache{camera, UINT64_MAX};
        cache.SetOptions(AddPointOptions::DontSave);
        cache.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
        const auto fetch = [&]() {
            return cache.GetAndCreateUsefulPerturbationResults<I,
                                                               T,
                                                               Mantissa,
                                                               extras,
                                                               RefOrbitCalc::Extras::None>(
                camera.GetPtz());
        };
        const auto *source = fetch();
        ASSERT_TRUE(source && source->HasExactSource() && source->GetCountOrbitEntries() > 128);
        ASSERT_TRUE((source->GetLossless() != nullptr) == packed);
        const auto expected = PublishedWords(*source);
        const auto referenceLimit = source->GetMaxIterations();
        const auto period = source->GetPeriodMaybeZero();
        const auto x = source->GetHiX();
        const auto y = source->GetHiY();
        cache.SaveOrbit(CompressToDisk::MaxCompressionImagina, L"ordinary.im");
        const auto legacy = ReadInterchange("ordinary.im");
        ASSERT_EQ(InterchangeWord(legacy, 0),
                  Lossless::SingleSource<T> ? Imagina::SharksMagicNumber : Imagina::IMMagicNumber);
        ASSERT_EQ(InterchangeWord(legacy, 8), 0u);
        cache.SaveOrbit(CompressToDisk::ExactImagina, L"saved.im");
        const auto data = ReadInterchange("saved.im");
        ASSERT_EQ(InterchangeWord(data, 0), Imagina::IMMagicNumber);
        ASSERT_EQ(InterchangeWord(data, 8), ExactImagina::Marker);
        const auto footer = data.size() - ExactImagina::FooterBytes;
        const auto offset = InterchangeWord(data, footer + 8);
        ASSERT_TRUE(offset > InterchangeWord(data, 24) && offset < footer);
        ASSERT_EQ(offset + InterchangeWord(data, footer + 16), footer);
        ASSERT_EQ(InterchangeWord(data, footer + 24), Crc64Ecma::Update(0, data.data(), footer + 24));
        const auto laStart = InterchangeWord(data, 24) + sizeof(Imagina::ReferenceHeader) +
                             sizeof(Imagina::ReferenceTrivialContent);
        const auto padding =
            laStart + offsetof(Imagina::LAReferenceTrivialContent, UseAT) + sizeof(bool);
        const auto atStart = laStart + offsetof(Imagina::LAReferenceTrivialContent, AT);
        ASSERT_TRUE(atStart <= offset);
        ASSERT_TRUE(std::all_of(
            data.begin() + padding, data.begin() + atStart, [](char byte) { return byte == 0; }));
        // The binary64 preview and ordinary writer must produce identical
        // counted arrays. Skip native Imagina structs with ABI padding.
        if constexpr (!Lossless::SingleSource<T>) {
            constexpr size_t prefix = sizeof(Imagina::ReferenceHeader) +
                                      sizeof(Imagina::ReferenceTrivialContent) +
                                      sizeof(Imagina::LAReferenceTrivialContent);
            const auto previewArrays = InterchangeWord(data, 24) + prefix;
            const auto legacyArrays = InterchangeWord(legacy, 24) + prefix;
            ASSERT_TRUE(previewArrays < offset && legacyArrays < legacy.size());
            ASSERT_TRUE(std::equal(data.begin() + previewArrays,
                                   data.begin() + offset,
                                   legacy.begin() + legacyArrays,
                                   legacy.end()));
        }
        for (const auto &file : std::filesystem::directory_iterator("."))
            ASSERT_FALSE(file.path().filename().string().starts_with("FractalShark-IM-"));

        // Keep the original entry in the cache and demand the just-loaded
        // generation. A cache hit on the original would be a vacuous test.
        for (unsigned target = 0; target < 3; ++target) {
            camera.SetLosslessOrbit(target != 0);
            const auto requested = target == 2 ? Lossless::Predictor::FmaBitmap
                                   : packed    ? method
                                               : Lossless::Predictor::Fixed;
            camera.SetLosslessOptions(
                {requested, Lossless::Dictionary::Automatic, target == 2 ? 32u : 64u});
            RecommendedSettings recommendation;
            const auto *base = cache.LoadOrbit(ImaginaSettings::UseSaved,
                                               CompressToDisk::MaxCompressionImagina,
                                               camera.GetRenderAlgorithm(),
                                               L"saved.im",
                                               &recommendation);
            const auto *loaded = cache.GetLast<I, T, extras>();
            ASSERT_TRUE(loaded && loaded == base && loaded != source && loaded->HasExactSource());
            ASSERT_TRUE(recommendation.GetIterType() == width);
            ASSERT_EQ(recommendation.GetNumIterations(), 2048u);
            ASSERT_TRUE(recommendation.GetPointZoomBBConverter().GetMinX() == camera.GetMinX());
            ASSERT_TRUE(recommendation.GetPointZoomBBConverter().GetMaxY() == camera.GetMaxY());
            ASSERT_TRUE(loaded->GetHiX() == x && loaded->GetHiY() == y);
            ASSERT_EQ(loaded->GetMaxIterations(), referenceLimit);
            ASSERT_EQ(loaded->GetPeriodMaybeZero(), period);
            ASSERT_TRUE(PublishedWords(*loaded) == expected);
            ASSERT_TRUE((loaded->GetLossless() != nullptr) == (target != 0));
            ASSERT_TRUE((loaded->GetOrbitData() != nullptr) == (target == 0));
            if (target)
                ASSERT_TRUE(loaded->GetLossless()->GetOptions() == camera.GetLosslessOptions());
            ASSERT_TRUE(fetch() == loaded);
        }

        // Strip only the extension and reset the ignored Reserved word. The
        // ordinary loader must find a complete binary64 reference even for
        // a file whose exact source was float.
        std::vector<char> preview(data.begin(), data.begin() + offset);
        std::fill_n(preview.begin() + 8, 8, char{});
        WriteInterchange("preview.im", preview);
        const auto *base = cache.LoadOrbit(ImaginaSettings::UseSaved,
                                           CompressToDisk::MaxCompressionImagina,
                                           camera.GetRenderAlgorithm(),
                                           L"preview.im",
                                           nullptr);
        using Preview = typename PerturbationResults<I, T, extras>::PreviewType;
        const auto *approximation = cache.GetLast<uint32_t, Preview, extras>();
        ASSERT_TRUE(base && base == approximation && approximation->GetLossless());
        ASSERT_EQ(approximation->GetCountOrbitEntries(), expected.size());
        ASSERT_FALSE(approximation->HasExactSource());
        ASSERT_THROWS(cache.SaveOrbit(CompressToDisk::ExactImagina, L"saved.im"),
                      FractalSharkSeriousException);
        ASSERT_TRUE(ReadInterchange("saved.im") == data);
    };
    check.template operator()<uint32_t, float>(false, Lossless::Predictor::Fixed);
    check.template operator()<uint64_t, HDRFloat<float>>(true, Lossless::Predictor::Fma);
    check.template operator()<uint32_t, double>(true, Lossless::Predictor::FmaBitmap);
    check.template operator()<uint64_t, HDRFloat<double>>(true, Lossless::Predictor::Fixed);
}

TEST(ExactImagina_DamagePreservesViewAndReference)
{
    RenderTests::ScopedDirectory directory{"ExactImagina_DamagePreservesViewAndReference"};
    MPIRPrecision precision{256};
    Fractal camera{16, 12, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.View(5, false);
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(2048);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    camera.SetLosslessOrbit(true);
    camera.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    ASSERT_THROWS(camera.SaveRefOrbit(CompressToDisk::ExactImagina, L"missing.im"),
                  FractalSharkSeriousException);
    ASSERT_FALSE(std::filesystem::exists("missing.im"));
    camera.PrepareReferenceForCurrentView();
    camera.SaveRefOrbit(CompressToDisk::ExactImagina, L"good.im");
    const auto bytes = ReadInterchange("good.im");
    const auto footer = bytes.size() - ExactImagina::FooterBytes;
    const auto offset = InterchangeWord(bytes, footer + 8);
    ASSERT_TRUE(offset > 64 && offset + 19 * 8 < footer);
    camera.View(2, false);
    camera.SetNumIterations<uint32_t>(1024);
    camera.PrepareReferenceForCurrentView();
    RefOrbitDetails original{};
    camera.GetSomeDetails(original);
    ASSERT_TRUE(original.Generation != 0);
    const auto minX = camera.GetMinX();
    const auto maxY = camera.GetMaxY();
    const auto limit = camera.GetNumIterationsRT();
    const auto precisionBefore = HighPrecision::defaultPrecisionInBits();
    const auto reject = [&](const auto &damaged) {
        WriteInterchange("damaged.im", damaged);
        for (const auto mode : {ImaginaSettings::UseSaved, ImaginaSettings::ConvertToCurrent}) {
            ASSERT_THROWS(
                camera.LoadRefOrbit(nullptr, CompressToDisk::MaxCompressionImagina, mode, L"damaged.im"),
                FractalSharkSeriousException);
            RefOrbitDetails remaining{};
            camera.GetSomeDetails(remaining);
            ASSERT_EQ(remaining.Generation, original.Generation);
            ASSERT_EQ(camera.GetNumIterationsRT(), limit);
            ASSERT_TRUE(camera.GetMinX() == minX && camera.GetMaxY() == maxY);
            ASSERT_EQ(HighPrecision::defaultPrecisionInBits(), precisionBefore);
        }
    };
    // The header and footer each independently advertise recovery. Also
    // cover damaged preview bytes, format version, data and checksum.
    for (const size_t at : std::vector<size_t>{
             8, 40, offset + 8, footer - 3, footer, footer + 8, footer + 16, footer + 24}) {
        auto bad = bytes;
        bad[at] ^= 1;
        reject(bad);
    }
    for (const auto length : {offset, footer, bytes.size() - 1}) {
        auto truncated = bytes;
        truncated.resize(length);
        reject(truncated);
    }
    // Recompute the checksum to exercise structural validation independently.
    for (const size_t word : {2, 9, 10, 11, 12, 13, 14, 19, 21}) {
        auto bad = bytes;
        std::fill_n(bad.begin() + offset + word * 8, 8, static_cast<char>(0xff));
        const auto crc = Crc64Ecma::Update(0, bad.data(), footer + 24);
        std::memcpy(bad.data() + footer + 24, &crc, sizeof(crc));
        reject(bad);
    }
    std::filesystem::create_directory("occupied.im");
    ASSERT_THROWS(camera.SaveRefOrbit(CompressToDisk::ExactImagina, L"occupied.im"),
                  FractalSharkSeriousException);
    ASSERT_TRUE(std::filesystem::is_directory("occupied.im"));
    for (const auto &file : std::filesystem::directory_iterator(".")) {
        ASSERT_FALSE(file.path().filename().string().starts_with(".fractalshark-save-"));
        ASSERT_FALSE(file.path().filename().string().starts_with("FractalShark-IM-"));
    }

    // Saved precision must keep the newly imported reference active even
    // before the GUI requests a frame. An immediate second export exercises
    // that lifetime and the CPU-only renderer resolution.
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu32PerturbedRCBLAV2HDR)));
    camera.SetIterType(IterTypeEnum::Bits64);
    camera.LoadRefOrbit(
        nullptr, CompressToDisk::MaxCompressionImagina, ImaginaSettings::UseSaved, L"good.im");
    ASSERT_TRUE(camera.GetIterType() == IterTypeEnum::Bits32);
    ASSERT_TRUE(camera.GetRenderAlgorithm().Algorithm == RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
    RefOrbitDetails imported{};
    camera.GetSomeDetails(imported);
    ASSERT_TRUE(imported.Imported && imported.LosslessOrbit);
    camera.SaveRefOrbit(CompressToDisk::ExactImagina, L"again.im");
    // Matching storage and settings must reproduce even the preview's
    // padding, the file offsets and the checksum.
    ASSERT_TRUE(ReadInterchange("again.im") == bytes);
}

TEST(ExactImagina_PairedSourceAndCurrentRenderer)
{
    RenderTests::ScopedDirectory directory{"ExactImagina_PairedSourceAndCurrentRenderer"};
    MPIRPrecision precision{256};
    Fractal camera{32, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.View(5, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(8192);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    constexpr auto raw = PerturbExtras::Disable;
    constexpr auto rc = PerturbExtras::SimpleCompression;
    constexpr auto mode = RefOrbitCalc::Extras::None;
    using Source = HDRFloat<double>;
    using Pair = HDRFloat<CudaDblflt<MattDblflt>>;
    RefOrbitCalc cache{camera, UINT64_MAX};
    cache.SetOptions(AddPointOptions::DontSave);
    cache.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    const auto *source =
        cache.GetAndCreateUsefulPerturbationResults<uint32_t, Source, double, raw, mode>(
            camera.GetPtz());
    const auto *converted =
        cache.GetAndCreateUsefulPerturbationResults<uint32_t, Source, double, raw, mode, Pair>(
            camera.GetPtz());
    ASSERT_TRUE(source && converted);
    ASSERT_EQ(converted->GetConversionSourceGeneration(), source->GetGenerationNumber());
    const auto expected = PublishedWords(*source);
    cache.SaveOrbit(CompressToDisk::ExactImagina, L"paired.im");
    RecommendedSettings recommendation;
    const auto load = [&](ImaginaSettings settings, RenderAlgorithmEnum destination) {
        return cache.LoadOrbit(settings,
                               CompressToDisk::MaxCompressionImagina,
                               GetRenderAlgorithmTupleEntry(destination),
                               L"paired.im",
                               &recommendation);
    };
    camera.SetLosslessOrbit(true);
    const auto *base = load(ImaginaSettings::UseSaved, RenderAlgorithmEnum::Cpu32PerturbedRCBLAV2HDR);
    ASSERT_TRUE(recommendation.GetRenderAlgorithm().Algorithm ==
                RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3);
    const auto *restored = cache.GetLast<uint32_t, Source, raw>();
    ASSERT_TRUE(base && base == restored && restored->GetLossless());
    ASSERT_TRUE(PublishedWords(*restored) == expected);

    // Convert the exact input into binary32, changing the counter width at
    // the same time. Compare each stored word to the corresponding cast.
    camera.SetIterType(IterTypeEnum::Bits64);
    const auto *narrowed =
        load(ImaginaSettings::ConvertToCurrent, RenderAlgorithmEnum::Cpu32PerturbedBLAV2HDR);
    const auto *single = cache.GetLast<uint64_t, HDRFloat<float>, raw>();
    ASSERT_TRUE(narrowed && narrowed == single && single->GetLossless() && !single->HasExactSource());
    const auto values = PublishedWords(*single);
    ASSERT_EQ(values.size(), expected.size());
    for (size_t i = 0; i < values.size(); ++i) {
        ASSERT_EQ(values[i].Ex, expected[i].Ex);
        ASSERT_EQ(values[i].Ey, expected[i].Ey);
        ASSERT_EQ(Lossless::Bits(values[i].X),
                  Lossless::Bits(Lossless::ExpandSingle(static_cast<float>(expected[i].X))));
        ASSERT_EQ(Lossless::Bits(values[i].Y),
                  Lossless::Bits(Lossless::ExpandSingle(static_cast<float>(expected[i].Y))));
    }

    // An RC request receives the existing forward compressor's waypoints.
    // Reading the Imagina approximation first would change those words.
    camera.SetIterType(IterTypeEnum::Bits32);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedRCBLAV2HDR)));
    const auto *lossy = load(ImaginaSettings::ConvertToCurrent, camera.GetRenderAlgorithm().Algorithm);
    const auto *waypoints = cache.GetLast<uint32_t, Source, rc>();
    ASSERT_TRUE(lossy && lossy == waypoints && !waypoints->HasExactSource());
    const auto ordinary =
        source->Compress(camera.GetCompressionErrorExp(Fractal::CompressionError::Low), 1000);
    ASSERT_TRUE(waypoints->GetCompressedOrbitSize() > 1);
    ASSERT_EQ(waypoints->GetCompressedOrbitSize(), ordinary->GetCompressedOrbitSize());
    ASSERT_EQ(waypoints->GetCountOrbitEntries(), expected.size());
    for (size_t i = 0; i < ordinary->GetCompressedOrbitSize(); ++i) {
        const auto &a = ordinary->GetOrbitData()[i];
        const auto &b = waypoints->GetOrbitData()[i];
        ASSERT_TRUE(a.u.f.CompressionIndex == b.u.f.CompressionIndex);
        ASSERT_TRUE(Lossless::Sample::Capture(a.x, a.y) == Lossless::Sample::Capture(b.x, b.y));
    }
    ASSERT_THROWS(cache.SaveOrbit(CompressToDisk::ExactImagina, L"rc-exact.im"),
                  FractalSharkSeriousException);
    ASSERT_FALSE(std::filesystem::exists("rc-exact.im"));
    cache.SaveOrbit(CompressToDisk::MaxCompressionImagina, L"rc-ordinary.im");
    ASSERT_EQ(InterchangeWord(ReadInterchange("rc-ordinary.im"), 8), 0u);
}

TEST(LosslessRows_StepSizeBothRenderers)
{
    RenderTests::ScopedDirectory directory{"LosslessRows_StepSizeBothRenderers"};
    MPIRPrecision precision{256};
    Fractal camera{32, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.View(5, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(18000);
    auto &parameters = camera.GetLAParameters();
    const auto check = [&]<RefOrbitCalc::Extras Mode, PerturbExtras Extras>(bool packed) {
        constexpr bool rc = Extras == PerturbExtras::SimpleCompression;
        ASSERT_TRUE(camera.SetRenderAlgorithm(
            GetRenderAlgorithmTupleEntry(rc ? RenderAlgorithmEnum::Cpu64PerturbedRCBLAV2HDR
                                            : RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
        camera.SetLosslessOrbit(packed);
        RefOrbitCalc cache{camera, UINT64_MAX};
        cache.SetOptions(AddPointOptions::DontSave);
        cache.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
        const auto fetch = [&]() {
            return cache
                .GetAndCreateUsefulPerturbationResults<uint32_t, HDRFloat<double>, double, Extras, Mode>(
                    camera.GetPtz());
        };
        const auto lookup = [&]() {
            return cache
                .GetUsefulPerturbationResults<uint32_t, HDRFloat<double>, double, Extras, Mode>();
        };
        parameters = LAParameters{};
        const auto *result = fetch();
        ASSERT_TRUE(result && result->GetLaReference() && result->GetLaReference()->ValidateTables());
        const auto generation = result->GetUploadGeneration();
        parameters.SetGrouping(rc ? LAParameters::Grouping::Compact : LAParameters::Grouping::Fine);
        ASSERT_TRUE(lookup() == result && fetch() == result);
        ASSERT_EQ(result->GetUploadGeneration(), generation);
        for (auto grouping : {LAParameters::Grouping::Medium,
                              LAParameters::Grouping::Compact,
                              LAParameters::Grouping::Fine}) {
            parameters.SetGrouping(grouping);
            ASSERT_TRUE(lookup() == nullptr);
            parameters.SetStorage(LAParameters::Storage::Dense);
            ASSERT_TRUE(fetch() == result && lookup() == result);
            ASSERT_TRUE(result->GetLaReference()->ValidateTables());
            const auto count = result->GetLaReference()->LogicalRows();
            std::vector<LA::PayloadKey> rows;
            for (size_t i = 0; i < count; ++i)
                rows.push_back(LA::PayloadKey::Read(result->GetLaReference()->LogicalRow(i)));
            parameters.SetStorage(LAParameters::Storage::Deduplicated);
            ASSERT_TRUE(lookup() == nullptr);
            ASSERT_TRUE(fetch() == result && lookup() == result);
            const auto &table = *result->GetLaReference();
            ASSERT_TRUE(table.UsesDeduplication() && table.ValidateTables());
            ASSERT_EQ(count, table.LogicalRows());
            for (size_t i = 0; i < count; ++i)
                ASSERT_TRUE(rows[i] == LA::PayloadKey::Read(table.LogicalRow(i)));
        }
    };
    constexpr auto v2 = RefOrbitCalc::Extras::IncludeLAv2;
    constexpr auto v3 = RefOrbitCalc::Extras::IncludeLAv3;
    for (const auto packed : {false, true}) {
        check.template operator()<v2, PerturbExtras::Disable>(packed);
        check.template operator()<v3, PerturbExtras::Disable>(packed);
    }
    check.template operator()<v2, PerturbExtras::SimpleCompression>(false);
    check.template operator()<v3, PerturbExtras::SimpleCompression>(false);
}

} // namespace FractalShark::Tests
