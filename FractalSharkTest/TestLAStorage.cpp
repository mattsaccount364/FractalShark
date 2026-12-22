#include "Fractal.h"
#include "GPU_LAInfoDeep.h"
#include "LAReference.h"
#include "LAv3Construction.h"
#include "PerturbationResults.h"
#include "RenderTestSupport.h"
#include "TestFramework.h"

#include <filesystem>
#include <fstream>
#include <string_view>
#include <type_traits>

namespace {

constexpr std::string_view ExpectedNativeVersion = "0.55";

class StorageFiles {
public:
    std::filesystem::path m_Base =
        std::filesystem::temp_directory_path() /
        ("fractalshark-la-storage-" + std::to_string(Environment::CurrentProcessId()));
    ~StorageFiles()
    {
        for (const char *suffix :
             {".LAs", ".LAStages", ".FullOrbit", ".met", ".parameters", ".construction"}) {
            std::error_code error;
            std::filesystem::remove(m_Base.string() + suffix, error);
        }
    }
};

template <typename IterType, class Float, class SubType>
void
CheckLayout()
{
    // A converted or compressed orbit must use the same bundle version as its source.
    ASSERT_EQ((PerturbationResults<IterType, Float, PerturbExtras::Disable>::Version),
              ExpectedNativeVersion);
    ASSERT_EQ((PerturbationResults<IterType, Float, PerturbExtras::SimpleCompression>::Version),
              ExpectedNativeVersion);
    FractalShark::LA::CheckRowLayout<LAInfoDeep<IterType, Float, SubType, PerturbExtras::Disable>,
                                     GPU_LAInfoDeep<IterType, Float, SubType>>();
    FractalShark::LA::CheckRowLayout<
        LAInfoDeep<IterType, Float, SubType, PerturbExtras::SimpleCompression>,
        GPU_LAInfoDeep<IterType, Float, SubType>>();
}

template <typename IterType>
void
CheckGeneration()
{
    PerturbationResults<IterType, HDRFloat<float>, PerturbExtras::Disable> orbit{
        AddPointOptions::DontSave, 0};
    HDRFloatComplex<float> z{0.0f, 0.0f};
    const HDRFloatComplex<float> c{-0.12256f, 0.74486f};
    // Enough entries to exercise multiple construction workers and boundary merging.
    for (size_t i = 0; i <= 100003; ++i) {
        orbit.AddUncompressedIteration({z.getRe(), z.getIm()});
        z = z * z + c;
        z.Reduce();
    }
    LAParameters parameters;
    parameters.SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
    LAReference<IterType, HDRFloat<float>, float, PerturbExtras::Disable> single{
        parameters, AddPointOptions::DontSave, L"", L""};
    single.GenerateApproximationData(orbit, HDRFloat<float>{0.00001f}, false);
    parameters.SetThreading(LAParameters::LAThreadingAlgorithm::MultiThreaded);
    LAReference<IterType, HDRFloat<float>, float, PerturbExtras::Disable> parallel{
        parameters, AddPointOptions::DontSave, L"", L""};
    parallel.GenerateApproximationData(orbit, HDRFloat<float>{0.00001f}, false);
    ASSERT_TRUE(single.ValidateTables());
    ASSERT_TRUE(parallel.ValidateTables());
    ASSERT_EQ(single.GetLAStageCount(), parallel.GetLAStageCount());
    ASSERT_EQ(single.GetLAs().GetSize(), parallel.GetLAs().GetSize());
    for (size_t i = 0; i < single.GetLAs().GetSize(); ++i) {
        const auto &left = single.GetLAs()[i];
        const auto &right = parallel.GetLAs()[i];
        ASSERT_TRUE(left.Ref == right.Ref);
        ASSERT_TRUE(left.ZCoeff == right.ZCoeff);
        ASSERT_TRUE(left.CCoeff == right.CCoeff);
        ASSERT_TRUE(left.LAThreshold == right.LAThreshold);
        ASSERT_TRUE(left.LAThresholdC == right.LAThresholdC);
        ASSERT_EQ(left.LAi.StepLength, right.LAi.StepLength);
        ASSERT_EQ(left.LAi.NextStageLAIndex, right.LAi.NextStageLAIndex);
    }
    for (IterType stage = 0; stage < single.GetLAStageCount(); ++stage) {
        const auto &left = single.GetLAStages()[stage];
        const auto &right = parallel.GetLAStages()[stage];
        ASSERT_EQ(left.LAIndex, right.LAIndex);
        ASSERT_EQ(left.MacroItCount, right.MacroItCount);
        ASSERT_TRUE(left.LAThresholdC == right.LAThresholdC);
        ASSERT_TRUE(
            single.GetLAs()[left.LAIndex + left.MacroItCount].Ref ==
            (HDRFloatComplex<float>{orbit.GetOrbitData()[100003].x, orbit.GetOrbitData()[100003].y}));
    }
}

} // namespace

TEST(LAStorage_LayoutCompatibilityAcrossTypes)
{
    CheckLayout<uint32_t, float, float>();
    CheckLayout<uint64_t, float, float>();
    CheckLayout<uint32_t, double, double>();
    CheckLayout<uint64_t, double, double>();
    CheckLayout<uint32_t, HDRFloat<float>, float>();
    CheckLayout<uint64_t, HDRFloat<float>, float>();
    CheckLayout<uint32_t, HDRFloat<double>, double>();
    CheckLayout<uint64_t, HDRFloat<double>, double>();
    CheckLayout<uint32_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>>();
    CheckLayout<uint64_t, HDRFloat<CudaDblflt<MattDblflt>>, CudaDblflt<MattDblflt>>();
    ASSERT_EQ((sizeof(LAInfoDeep<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable>)),
              size_t{60});
    ASSERT_EQ((sizeof(LAConstructionInfo<HDRFloat<float>>)), size_t{8});
    ASSERT_EQ((sizeof(LAStageInfo<uint32_t, HDRFloat<float>>)), size_t{16});
}

TEST(LAStorage_ConstructionMethodsKeepSeparateMetadata)
{
    LAParameters settings;
    LAParametersRuntime<double> parameters{settings};
    for (int method : {0, 1}) {
        parameters.m_DetectionMethod = method;
        LAConstructionEntry<uint32_t, double, double, PerturbExtras::Disable> entry{
            parameters, FloatComplex<double>{0, 0}};
        auto stepped = entry.Step(parameters, FloatComplex<double>{0.5, 0.25});
        ASSERT_NEAR(stepped.ZCoeff.getRe(), 1.0, 0.0);
        ASSERT_NEAR(stepped.ZCoeff.getIm(), 0.5, 0.0);
        ASSERT_NEAR(stepped.CCoeff.getRe(), 2.0, 0.0);
        ASSERT_NEAR(stepped.CCoeff.getIm(), 0.5, 0.0);
        ASSERT_NEAR(stepped.LAThreshold, 0.5 * parameters.m_LAThresholdScale, 0.0);
        ASSERT_NEAR(stepped.LAThresholdC, 0.5 * parameters.m_LAThresholdCScale, 0.0);
        if (method == 1) {
            ASSERT_NEAR(stepped.m_Construction.MinMag, 0.5, 0.0);
        }
        auto composed = stepped.Composite(parameters, entry);
        ASSERT_TRUE(composed.LAThresholdC <= stepped.LAThresholdC);
        ATInfo<uint32_t, double, double> at;
        stepped.CreateAT(at, entry, false, 0.00001);
        ASSERT_NEAR(at.ThresholdC, 0.00001, 0.0);
    }
}

TEST(LAStorage_ParallelGenerationMatchesSingleThreaded)
{
    CheckGeneration<uint32_t>();
    CheckGeneration<uint64_t>();
}

TEST(LAStorage_StageThresholdIsIndependentOfCurrentRow)
{
    LAReference<uint32_t, double, double, PerturbExtras::Disable> reference{
        AddPointOptions::DontSave, L"", L""};
    reference.GetLAs().MutableResize(4);
    reference.GetLAStages().MutableResize(1);
    reference.GetLAStages()[0] = LAStageInfo<uint32_t, double>{0, 3, 0.01};
    reference.GetLAs()[2].LAi.NextStageLAIndex = 7;
    reference.GetLAs()[2].LAThreshold = 0;
    ASSERT_FALSE(reference.IsLAStageInvalid(0, {0.005, 0}));
    ASSERT_TRUE(reference.IsLAStageInvalid(0, {0.01, 0}));
    ASSERT_EQ(reference.getLA(0, {}, {}, 2, 0, 100).nextStageLAindex, uint32_t{7});
}

TEST(LAStorage_LaterRowRejectsOffsetOutsideConstructionLimit)
{
    constexpr double anchor = -127.0 / 128.0;
    constexpr uint32_t rowLength = 2;
    constexpr uint32_t referenceEnd = 2 * rowLength;
    PerturbationResults<uint32_t, double, PerturbExtras::Disable> orbit{AddPointOptions::DontSave, 0};
    double z = 0;
    for (uint32_t index = 0; index <= referenceEnd; ++index) {
        orbit.AddUncompressedIteration({z, 0});
        z = z * z + anchor;
    }

    const LAParameters settings;
    LAReference<uint32_t, double, double, PerturbExtras::Disable> reference{
        settings, AddPointOptions::DontSave, L"", L""};
    // A zero viewport radius keeps the Approximation Transform inactive.
    reference.GenerateApproximationData(orbit, 0.0, false);
    ASSERT_TRUE(reference.IsValid());
    ASSERT_TRUE(reference.ValidateTables());
    ASSERT_EQ(reference.GetLAStageCount(), 2u);
    const auto &stage = reference.GetLAStages()[0];
    const auto &rows = reference.GetLAs();
    ASSERT_EQ(stage.MacroItCount, 2u);
    ASSERT_EQ(rows[stage.LAIndex].GetLAi().StepLength, rowLength);
    ASSERT_EQ(rows[stage.LAIndex + 1].GetLAi().StepLength, rowLength);

    const auto readOrbit = [samples = orbit.GetOrbitData()](uint32_t index) {
        return FloatComplex<double>{samples[index].x, samples[index].y};
    };
    const LAParametersRuntime<double> parameters{settings};
    LAConstructionEntry<uint32_t, double, double, PerturbExtras::Disable> seed{parameters,
                                                                               readOrbit(rowLength)};
    // Both construction limits must survive into the emitted second row.
    const auto constructed = seed.Step(parameters, readOrbit(rowLength + 1));
    const auto &second = rows[stage.LAIndex + 1];
    ASSERT_TRUE(second.ZCoeff == constructed.ZCoeff);
    ASSERT_TRUE(second.CCoeff == constructed.CCoeff);
    ASSERT_EQ(second.LAThreshold, constructed.LAThreshold);
    ASSERT_EQ(second.LAThresholdC, constructed.LAThresholdC);
    const double rowOffsetLimit = second.LAThresholdC;

    // The exact midpoint of the two construction limits is also used in Lean.
    constexpr double offset = 532660479.0 * 0x1.0p-53;
    ASSERT_EQ(offset, (stage.LAThresholdC + rowOffsetLimit) * 0.5);
    const FloatComplex<double> deltaC{offset, 0};
    ASSERT_TRUE(FractalShark::LA::IsThresholdExceeded(deltaC, rowOffsetLimit));
    ASSERT_FALSE(reference.IsLAStageInvalid(0, deltaC));
    ASSERT_TRUE(reference.IsLAStageInvalid(1, deltaC));

    const FloatComplex<double> firstDelta{(2 * anchor + 1) * offset, 0};
    ASSERT_FALSE(second.Prepare(firstDelta).unusable);
    const auto atLimit =
        reference.getLA(stage.LAIndex, firstDelta, {0, -rowOffsetLimit}, 1, rowLength, referenceEnd);
    ASSERT_TRUE(atLimit.unusable);
    ASSERT_EQ(atLimit.nextStageLAindex, rowLength);
    const auto belowLimit =
        reference.getLA(stage.LAIndex, firstDelta, {0, -rowOffsetLimit / 2}, 1, rowLength, referenceEnd);
    ASSERT_FALSE(belowLimit.unusable);

    struct Observer {
        uint32_t m_RowLength;
        uint32_t m_Count{};
        uint32_t m_End{};

        void
        LaJump(
            uint32_t level, uint32_t slot, uint32_t start, uint32_t length, const FloatComplex<double> &)
        {
            // A jump of slot 1 would mean the row-local gate failed to reject it.
            ASSERT_EQ(level, 0u);
            ASSERT_EQ(slot, 0u);
            ASSERT_EQ(start, m_End);
            ASSERT_EQ(length, m_RowLength);
            ++m_Count;
            m_End = start + length;
        }
    } observer{rowLength};

    uint32_t iterations{};
    uint32_t referenceIteration{};
    FloatComplex<double> deltaZ{};
    FloatComplex<double> pixel{};
    FractalShark::LA::AdvancePixel(reference,
                                   referenceEnd,
                                   deltaC,
                                   referenceEnd,
                                   uint32_t{0},
                                   readOrbit,
                                   iterations,
                                   referenceIteration,
                                   deltaZ,
                                   pixel,
                                   observer);
    ASSERT_EQ(observer.m_Count, 1u);
    ASSERT_EQ(iterations, rowLength);
    ASSERT_EQ(referenceIteration, rowLength);
    ASSERT_TRUE(deltaZ == firstDelta);
    ASSERT_TRUE(pixel == readOrbit(rowLength) + firstDelta);
}

TEST(LAStorage_NativeCacheRoundTripAndRangeValidation)
{
    StorageFiles files;
    const std::wstring rows = files.m_Base.wstring() + L".LAs";
    const std::wstring stages = files.m_Base.wstring() + L".LAStages";
    PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> orbit{
        AddPointOptions::DontSave, 0};
    HDRFloatComplex<float> z{0.0f, 0.0f};
    for (size_t i = 0; i <= 100; ++i) {
        orbit.AddUncompressedIteration({z.getRe(), z.getIm()});
        z = z * z + HDRFloatComplex<float>{-0.12256f, 0.74486f};
        z.Reduce();
    }
    std::vector<LAStageInfo<uint32_t, HDRFloat<float>>> expected;
    std::vector<HDRFloat<float>> expectedRowLimits;
    const auto settings = FractalShark::LAv3::ConstructionParameters(LAParameters{});
    size_t rowCount = 0;
    {
        LAReference<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable> reference{
            settings, true, AddPointOptions::EnableWithSave, rows, stages};
        reference.GenerateApproximationData(orbit, HDRFloat<float>{0.00001f}, false);
        rowCount = reference.GetLAs().GetSize();
        for (size_t row = 0; row < rowCount; ++row) {
            expectedRowLimits.push_back(reference.GetLAs()[row].LAThresholdC);
        }
        for (uint32_t stage = 0; stage < reference.GetLAStageCount(); ++stage) {
            expected.push_back(reference.GetLAStages()[stage]);
        }
        std::ofstream metadata(files.m_Base.string() + ".met");
        ASSERT_TRUE(reference.WriteMetadata(metadata));
        ASSERT_FALSE(std::filesystem::exists(rows + L".construction"));
    }
    ASSERT_EQ(std::filesystem::file_size(rows), rowCount * 60);
    ASSERT_EQ(std::filesystem::file_size(stages), expected.size() * 16);
    LAReference<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable> loaded{
        AddPointOptions::OpenExistingWithSave, rows, stages};
    std::ifstream metadata(files.m_Base.string() + ".met");
    ASSERT_TRUE(loaded.ReadMetadata(metadata));
    ASSERT_TRUE(loaded.MatchesConstruction(settings, true, false));
    ASSERT_FALSE(loaded.MatchesConstruction(settings, false, false));
    ASSERT_FALSE(loaded.MatchesConstruction(settings, true, true));
    ASSERT_FALSE(loaded.MatchesConstruction(LAParameters{}, true, false));
    ASSERT_EQ(loaded.GetLAs().GetSize(), rowCount);
    for (size_t row = 0; row < rowCount; ++row) {
        ASSERT_TRUE(loaded.GetLAs()[row].LAThresholdC == expectedRowLimits[row]);
    }
    ASSERT_EQ(loaded.GetLAStageCount(), expected.size());
    for (size_t stage = 0; stage < expected.size(); ++stage) {
        ASSERT_TRUE(loaded.GetLAStages()[stage].LAThresholdC == expected[stage].LAThresholdC);
        ASSERT_EQ(loaded.GetLAStages()[stage].LAIndex, expected[stage].LAIndex);
        ASSERT_EQ(loaded.GetLAStages()[stage].MacroItCount, expected[stage].MacroItCount);
    }
    ASSERT_FALSE(expected.empty());
    loaded.GetLAStages()[0].MacroItCount = static_cast<uint32_t>(rowCount);
    ASSERT_FALSE(loaded.ValidateTables());
}

TEST(LAStorage_OldNativeVersionRejectedBeforeMapping)
{
    StorageFiles files;
    for (const char *version : {"0.46", "0.47", "0.545", "0.546", "0.547", "0.548", "unknown"}) {
        {
            std::ofstream metadata(files.m_Base.string() + ".met");
            metadata << version << '\n';
        }
        PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> old{
            files.m_Base.wstring(), AddPointOptions::OpenExistingWithSave, 0};
        ASSERT_FALSE(old.ReadMetadata());
        ASSERT_TRUE(old.GetLaReference() == nullptr);
        ASSERT_EQ(old.GetCompressedOrUncompressedOrbitSize(), size_t{0});
    }
}

TEST(LAStorage_LoadEvictsOnlyConfirmedObsoleteCacheBundles)
{
    RenderTests::ScopedDirectory directory("LAStorage_LoadEvictsOnlyConfirmedObsoleteCacheBundles");
    StorageFiles legacy{L"legacy"};
    StorageFiles compact{L"compact"};
    StorageFiles obsolete{L"obsolete"};
    StorageFiles oldFloat{L"oldFloat"};
    StorageFiles oldHdrFloat{L"oldHdrFloat"};
    StorageFiles oldDouble{L"oldDouble"};
    StorageFiles oldPaired{L"oldPaired"};
    StorageFiles unknown{L"unknown"};
    StorageFiles unrelated{L"unrelated"};
    StorageFiles blocked{L"blocked"};
    StorageFiles current{L"current"};
    StorageFiles single{L"single"};

    const auto write = [](const StorageFiles &files, const wchar_t *suffix, std::string_view contents) {
        std::ofstream output(std::filesystem::path(files.m_Base.wstring() + suffix), std::ios::binary);
        output << contents;
        ASSERT_TRUE(output.good());
    };
    // Exercise both sides of the former split between float and double-derived bundles.
    // The invalid binary tables must be removed before a typed load tries to map them.
    constexpr std::string_view oldHeader =
        "0.546\n1\nuint32_t\ndouble\nPerturbExtras::Disable\nPrecisionInBits: 64\n";
    const auto writeHeader =
        [&](const StorageFiles &files, std::string_view version, std::string_view scalar) {
            write(files,
                  L".met",
                  std::string{version} + "\n1\nuint32_t\n" + std::string{scalar} +
                      "\nPerturbExtras::Disable\nPrecisionInBits: 64\n");
        };
    writeHeader(legacy, "0.46", "double");
    writeHeader(compact, "0.545", "float");
    write(obsolete, L".met", oldHeader);
    writeHeader(oldFloat, "0.547", "float");
    writeHeader(oldHdrFloat, "0.547", "HDRFloat<float>");
    write(
        oldDouble,
        L".met",
        "0.548\n1\nuint64_t\nHDRFloat<double>\nPerturbExtras::SimpleCompression\nPrecisionInBits: 64\n");
    writeHeader(oldPaired, "0.548", "CudaDblflt<MattDblflt>");
    const auto retired = {&legacy, &compact, &obsolete, &oldFloat, &oldHdrFloat, &oldDouble, &oldPaired};
    for (const auto *file : retired) {
        for (const auto *suffix : {L".FullOrbit", L".LAs", L".LAStages"}) {
            write(*file, suffix, "old");
        }
    }
    writeHeader(unknown, "unknown", "double");
    write(unknown, L".FullOrbit", "unknown format");
    write(unrelated, L".met", "0.545\nunrelated metadata\n");
    write(unrelated, L".LAs", "unrelated companion");
    {
        PerturbationResults<uint32_t, float, PerturbExtras::Disable> orbit{
            single.m_Base.wstring(), AddPointOptions::EnableWithSave, 0};
        orbit.AddUncompressedIteration({0, 0});
        orbit.WriteMetadata();
    }
    write(blocked, L".met", oldHeader);
    write(blocked, L".FullOrbit", "old");
    // A directory is outside the file-only cleanup contract. Retain the marker for retry.
    std::filesystem::create_directory(blocked.m_Base.wstring() + L".LAs");
    {
        PerturbationResults<uint32_t, double, PerturbExtras::Disable> orbit{
            current.m_Base.wstring(), AddPointOptions::EnableWithSave, 0};
        orbit.AddUncompressedIteration({0, 0});
        orbit.WriteMetadata();
    }
    {
        Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
        fractal.LoadPerturbationOrbits();
    }
    for (const auto *file : retired) {
        for (const auto *suffix : {L".met", L".FullOrbit", L".LAs", L".LAStages"}) {
            ASSERT_FALSE(std::filesystem::exists(file->m_Base.wstring() + suffix));
        }
    }
    ASSERT_TRUE(std::filesystem::exists(unknown.m_Base.wstring() + L".met"));
    ASSERT_TRUE(std::filesystem::exists(unknown.m_Base.wstring() + L".FullOrbit"));
    PerturbationResults<uint32_t, float, PerturbExtras::Disable> unchanged{
        single.m_Base.wstring(), AddPointOptions::OpenExistingWithSave, 0};
    ASSERT_TRUE(unchanged.ReadMetadata());
    ASSERT_EQ(unchanged.GetCountOrbitEntries(), uint32_t{1});
    ASSERT_TRUE(std::filesystem::exists(unrelated.m_Base.wstring() + L".met"));
    ASSERT_TRUE(std::filesystem::exists(unrelated.m_Base.wstring() + L".LAs"));
    ASSERT_TRUE(std::filesystem::exists(blocked.m_Base.wstring() + L".met"));
    ASSERT_TRUE(std::filesystem::exists(blocked.m_Base.wstring() + L".FullOrbit"));
    ASSERT_TRUE(std::filesystem::is_directory(blocked.m_Base.wstring() + L".LAs"));
    PerturbationResults<uint32_t, double, PerturbExtras::Disable> loaded{
        current.m_Base.wstring(), AddPointOptions::OpenExistingWithSave, 0};
    ASSERT_TRUE(loaded.ReadMetadata());
    ASSERT_EQ(loaded.GetCountOrbitEntries(), uint32_t{1});
}

TEST(LAStorage_NativeVersionAndMalformedTables)
{
    StorageFiles files;
    {
        PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> orbit{
            files.m_Base.wstring(), AddPointOptions::EnableWithSave, 0};
        HDRFloatComplex<float> z{0.0f, 0.0f};
        for (size_t i = 0; i <= 100; ++i) {
            orbit.AddUncompressedIteration({z.getRe(), z.getIm()});
            z = z * z + HDRFloatComplex<float>{-0.12256f, 0.74486f};
            z.Reduce();
        }
        auto reference =
            std::make_unique<LAReference<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable>>(
                LAParameters{},
                AddPointOptions::EnableWithSave,
                files.m_Base.wstring() + L".LAs",
                files.m_Base.wstring() + L".LAStages");
        reference->GenerateApproximationData(orbit, HDRFloat<float>{0.00001f}, false);
        ASSERT_TRUE(reference->IsValid());
        orbit.SetLaReference(std::move(reference), 1);
        ASSERT_THROWS(orbit.SetLaReference(nullptr, 1), FractalSharkSeriousException);
        ASSERT_TRUE(orbit.GetLaReference() && orbit.GetUploadGeneration() == 1);
        orbit.WriteMetadata();
    }
    std::string metadata;
    {
        std::ifstream input(files.m_Base.string() + ".met");
        metadata.assign(std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{});
    }
    ASSERT_EQ(metadata.substr(0, metadata.find('\n')), ExpectedNativeVersion);
    {
        PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> loaded{
            files.m_Base.wstring(), AddPointOptions::OpenExistingWithSave, 0};
        ASSERT_TRUE(loaded.ReadMetadata());
        ASSERT_EQ(loaded.GetCountOrbitEntries(), uint32_t{101});
        ASSERT_TRUE(loaded.GetLaReference() != nullptr);
        ASSERT_TRUE(loaded.GetLaReference()->ValidateTables());
    }
    // Reject counts before narrowing to the specialization's iteration type.
    std::string corrupt = metadata;
    const size_t begin = corrupt.find("LAStageCount: ");
    ASSERT_TRUE(begin != std::string::npos);
    corrupt.replace(begin, corrupt.find('\n', begin) - begin, "LAStageCount: 4294967296");
    {
        std::ofstream output(files.m_Base.string() + ".met", std::ios::binary);
        output << corrupt;
    }
    {
        PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> loaded{
            files.m_Base.wstring(), AddPointOptions::OpenExistingWithSave, 0};
        ASSERT_FALSE(loaded.ReadMetadata());
        ASSERT_TRUE(loaded.GetLaReference() == nullptr);
    }
    {
        std::ofstream output(files.m_Base.string() + ".met", std::ios::binary);
        output << metadata;
    }
    const auto rows = files.m_Base.string() + ".LAs";
    std::filesystem::resize_file(rows, std::filesystem::file_size(rows) - 1);
    PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> malformed{
        files.m_Base.wstring(), AddPointOptions::OpenExistingWithSave, 0};
    ASSERT_THROWS(malformed.ReadMetadata(), FractalSharkSeriousException);
}

TEST(LAStorage_EmptyOrbitIsInvalid)
{
    PerturbationResults<uint32_t, double, PerturbExtras::Disable> orbit{AddPointOptions::DontSave, 0};
    LAReference<uint32_t, double, double, PerturbExtras::Disable> reference{
        LAParameters{}, AddPointOptions::DontSave, L"", L""};
    reference.GenerateApproximationData(orbit, 0.00001, false);
    ASSERT_FALSE(reference.IsValid());
    ASSERT_EQ(reference.GetLAStageCount(), uint32_t{0});
    ASSERT_EQ(reference.GetLAs().GetSize(), size_t{0});
}
