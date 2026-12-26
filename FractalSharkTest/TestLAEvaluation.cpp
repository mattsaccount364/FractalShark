#include "../FractalSharkGpuLib/LAv3Step.h"
#include "ATInfo.h"
#include "LAReference.h"
#include "LAstep.h"
#include "TestFramework.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace FractalShark::Tests {

namespace {

template <typename IterType, class Float, class SubType>
ATInfo<IterType, Float, SubType>
MakeInitialization(double referenceReal, IterType stepLength)
{
    ATInfo<IterType, Float, SubType> info;
    info.StepLength = stepLength;
    info.ThresholdC = Float{1000};
    info.SqrEscapeRadius = Float{256};
    info.RefC = {Float{referenceReal}, Float{0}};
    info.ZCoeff = {Float{1}, Float{0}};
    info.CCoeff = {Float{1}, Float{0}};
    info.InvZCoeff = {Float{1}, Float{0}};
    info.CCoeffNormSqr = Float{1};
    info.RefCNormSqr = info.RefC.norm_squared();
    HdrReduce(info.RefCNormSqr);
    return info;
}

template <typename IterType, class Float, class SubType>
void
CheckInitialization()
{
    auto info = MakeInitialization<IterType, Float, SubType>(1, IterType{5});
    auto delta = info.RefC;
    const auto fallbackDelta = decltype(delta){};
    IterType iterations = 99;
    info.InitializePixel(true, IterType{100}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{5});
    ASSERT_EQ(static_cast<SubType>(delta.getRe()), 1.0);
    ASSERT_EQ(static_cast<SubType>(delta.getIm()), 0.0);

    info.RefC = {};
    info.InitializePixel(true, IterType{17}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{15});
    ASSERT_EQ(static_cast<SubType>(delta.getRe()), 0.0);
    info.InitializePixel(true, IterType{4}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{0});
    info.InitializePixel(true, IterType{0}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{0});

    info.RefC = {Float{-1}, Float{0}};
    info.StepLength = 1;
    info.InitializePixel(true, IterType{101}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{101});
    ASSERT_EQ(static_cast<SubType>(delta.getRe()), -1.0);

    info.RefC = {Float{1}, Float{0}};
    info.SqrEscapeRadius = Float{1};
    info.InitializePixel(true, IterType{10}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{1});
    ASSERT_EQ(static_cast<SubType>(delta.getRe()), 1.0);

    info.ThresholdC = Float{1};
    info.SqrEscapeRadius = Float{256};
    info.InitializePixel(true, IterType{1}, {Float{1}, Float{0}}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{0});
    ASSERT_EQ(static_cast<SubType>(delta.getRe()), 0.0);
    info.InitializePixel(true, IterType{10}, {Float{1.25}, Float{0}}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{0});
    ASSERT_EQ(static_cast<SubType>(delta.getRe()), 0.0);
    delta = info.RefC;
    iterations = 99;
    info.InitializePixel(false, IterType{10}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{0});
    ASSERT_EQ(static_cast<SubType>(delta.getRe()), 0.0);
    if constexpr (std::is_same_v<Float, HDRFloat<SubType>>) {
        ASSERT_EQ(delta.getRe().exp, HDRFloat<SubType>::MIN_BIG_EXPONENT());
        ASSERT_EQ(delta.getIm().exp, HDRFloat<SubType>::MIN_BIG_EXPONENT());
        const Float tiny{-1000, SubType{1}};
        const auto sum = delta + decltype(delta){tiny, tiny};
        ASSERT_EQ(sum.getRe().exp, -1000);
        ASSERT_EQ(sum.getIm().exp, -1000);
        ASSERT_EQ(sum.getRe().mantissa, SubType{1});
        ASSERT_EQ(sum.getIm().mantissa, SubType{1});
    }
    info.StepLength = 0;
    info.InitializePixel(true, IterType{10}, {}, fallbackDelta, iterations, delta);
    ASSERT_EQ(iterations, IterType{0});
    ASSERT_EQ(static_cast<SubType>(delta.getIm()), 0.0);
    if constexpr (std::is_same_v<Float, HDRFloat<SubType>>) {
        ASSERT_EQ(delta.getRe().exp, HDRFloat<SubType>::MIN_BIG_EXPONENT());
        ASSERT_EQ(delta.getIm().exp, HDRFloat<SubType>::MIN_BIG_EXPONENT());
    }

    if constexpr (sizeof(IterType) == 8) {
        info.StepLength = IterType{1} << 33;
        info.InitializePixel(true, info.StepLength * 4, {}, fallbackDelta, iterations, delta);
        ASSERT_EQ(iterations, info.StepLength);
        ASSERT_EQ(static_cast<SubType>(delta.getRe()), 1.0);
    }
}

struct EvaluationStep {
    uint64_t step;
    uint64_t nextStageLAindex;
    bool unusable;
    FloatComplex<double> m_Delta;
    FloatComplex<double> m_Reference;

    FloatComplex<double>
    Evaluate(const FloatComplex<double> &deltaC) const
    {
        return m_Delta + deltaC;
    }
    FloatComplex<double>
    getZ(const FloatComplex<double> &deltaZ) const
    {
        return m_Reference + deltaZ;
    }
};

struct EvaluationStage {
    uint64_t m_Index;
    uint64_t m_MacroCount;
    bool m_Invalid;
};

struct EvaluationRequest {
    uint64_t m_LAIndex;
    uint64_t m_Index;
    uint64_t m_Iterations;
    FloatComplex<double> m_Delta;
};

struct EvaluationReference {
    bool m_Valid = true;
    bool m_Initialize = false;
    ATInfo<uint64_t, double, double> m_Initialization =
        MakeInitialization<uint64_t, double, double>(1, 5);
    std::vector<EvaluationStage> m_Stages;
    std::vector<EvaluationStep> m_Steps;
    std::vector<EvaluationRequest> m_Requests;

    bool
    IsValid() const
    {
        return m_Valid;
    }
    uint64_t
    GetLAStageCount() const
    {
        return m_Stages.size();
    }
    void
    InitializePixel(uint64_t maxIterations,
                    const FloatComplex<double> &deltaC,
                    uint64_t &iterations,
                    FloatComplex<double> &deltaZ) const
    {
        m_Initialization.InitializePixel(m_Valid && m_Initialize,
                                         maxIterations,
                                         deltaC,
                                         FloatComplex<double>{0, 0},
                                         iterations,
                                         deltaZ);
    }
    uint64_t
    getLAIndex(uint64_t stage) const
    {
        return m_Stages.at(stage).m_Index;
    }
    uint64_t
    getMacroItCount(uint64_t stage) const
    {
        return m_Stages.at(stage).m_MacroCount;
    }
    bool
    IsLAStageInvalid(uint64_t index, const FloatComplex<double> &) const
    {
        return m_Stages.at(index).m_Invalid;
    }
    EvaluationStep
    getLA(uint64_t index,
          const FloatComplex<double> &deltaZ,
          const FloatComplex<double> &,
          uint64_t j,
          uint64_t iterations,
          uint64_t maxIterations)
    {
        const auto result = m_Steps.at(m_Requests.size());
        m_Requests.push_back({index, j, iterations, deltaZ});
        if (!result.unusable)
            ASSERT_TRUE(result.step <= maxIterations - iterations);
        return result;
    }
};

struct EvaluationOutputs {
    uint64_t m_Iterations = 99;
    uint64_t m_ReferenceIteration = 99;
    FloatComplex<double> m_Delta{99, 99};
    FloatComplex<double> m_Z{99, 99};
};

EvaluationOutputs
EvaluateReference(EvaluationReference &reference,
                  uint64_t maxIterations,
                  FloatComplex<double> deltaC,
                  uint64_t maxRefIteration,
                  uint64_t period,
                  uint64_t &orbitReads)
{
    EvaluationOutputs result;
    const auto readOrbit = [&](uint64_t) {
        ++orbitReads;
        return FloatComplex<double>{7, 0};
    };
    FractalShark::LA::AdvancePixel(reference,
                                   maxIterations,
                                   deltaC,
                                   maxRefIteration,
                                   period,
                                   readOrbit,
                                   result.m_Iterations,
                                   result.m_ReferenceIteration,
                                   result.m_Delta,
                                   result.m_Z);
    return result;
}

template <typename IterType, class SubType>
void
CheckBackendFallbackZeros()
{
    LAReference<IterType, HDRFloat<SubType>, SubType, PerturbExtras::Disable> reference{
        LAParameters{}, AddPointOptions::DontSave, L"", L""};
    ATInfo<IterType, HDRFloat<SubType>, SubType> info;
    HDRFloatComplex<SubType> delta;
    IterType iterations = 99;
    const HDRFloatComplex<SubType> gpuZero{HDRFloat<SubType>{0}, HDRFloat<SubType>{0}};
    const HDRFloatComplex<SubType> tiny{HDRFloat<SubType>{-1000, SubType{1}},
                                        HDRFloat<SubType>{-1000, SubType{-0.5}}};
    for (const IterType budget : {IterType{0}, IterType{10}}) {
        reference.InitializePixel(budget, tiny, iterations, delta);
        ASSERT_EQ(iterations, IterType{0});
        ASSERT_EQ(delta.getRe().exp, HDRFloat<SubType>::MIN_BIG_EXPONENT());
        ASSERT_TRUE(delta + tiny == tiny);

        const HDRFloatComplex<SubType> orbit{SubType{-0.55}, SubType{-0.58}};
        auto nextDelta = delta * (orbit * HDRFloat<SubType>{2} + delta) + tiny;
        HdrReduce(nextDelta);
        ASSERT_TRUE(nextDelta == tiny);
        auto norm = (orbit + nextDelta).norm_squared();
        auto deltaNorm = nextDelta.norm_squared();
        HdrReduce(norm);
        HdrReduce(deltaNorm);
        ASSERT_FALSE(HdrCompareToBothPositiveReducedLT(norm, deltaNorm));
    }
    info.InitializePixel(false, IterType{10}, {}, gpuZero, iterations, delta);
    ASSERT_EQ(iterations, IterType{0});
    ASSERT_EQ(delta.getRe().exp, HDRFloat<SubType>::MIN_BIG_EXPONENT());
    ASSERT_EQ((delta + tiny).getRe().exp, -1000);
    ASSERT_EQ((delta + tiny).getRe().mantissa, SubType{1});
}
} // namespace

TEST(LAInitialization_BoundariesAndArithmeticAcrossTypes)
{
    CheckInitialization<uint32_t, double, double>();
    CheckInitialization<uint64_t, double, double>();
    CheckInitialization<uint32_t, HDRFloat<float>, float>();
    CheckInitialization<uint64_t, HDRFloat<double>, double>();
}

TEST(LAInitialization_ImmediateEscapeAndCoordinateTransforms)
{
    auto info = MakeInitialization<uint64_t, double, double>(100, 1);
    uint64_t iterations = 0;
    FloatComplex<double> delta;
    info.InitializePixel(true, 100, {}, {}, iterations, delta);
    ASSERT_EQ(iterations, uint64_t{0});
    ASSERT_EQ(delta.getRe(), 0.0);
    // Transformed 26 decodes to 13/8, so all four returns fit. Only
    // the transformed domain prevents the next update in this example.
    info.RefC = {1, 0};
    info.InvZCoeff = {1.0 / 16, 0};
    info.InitializePixel(true, 100, {}, {}, iterations, delta);
    ASSERT_EQ(iterations, uint64_t{4});
    ASSERT_EQ(delta.getRe(), 13.0 / 8);
    info.CCoeff = {2, 0};
    info.RefC = {1, 1};
    const auto parameter = info.getC({0.5, 0});
    ASSERT_EQ(parameter.getRe(), 2.0);
    ASSERT_EQ(parameter.getIm(), 1.0);
    info.InvZCoeff = {0.5, 0};
    const auto restored = info.getDZ({4, 6});
    ASSERT_EQ(restored.getRe(), 2.0);
    ASSERT_EQ(restored.getIm(), 3.0);
    ATInfo<uint64_t, double, double> empty;
    empty.InitializePixel(true, 100, {}, {}, iterations, delta);
    ASSERT_EQ(iterations, uint64_t{0});
    ASSERT_EQ(delta.getRe(), 0.0);
}

TEST(LAInitialization_PrecisionConversionPreservesOutputs)
{
    const auto original = MakeInitialization<uint64_t, HDRFloat<double>, double>(1, 5);
    const ATInfo<uint64_t, HDRFloat<float>, float> converted(original);
    uint64_t iterations = 0;
    HDRFloatComplex<float> delta;
    converted.InitializePixel(true, 100, {}, {}, iterations, delta);
    ASSERT_EQ(iterations, uint64_t{5});
    ASSERT_EQ(static_cast<float>(delta.getRe()), 1.0);
}

TEST(LAInitialization_MetadataRoundTripKeepsLegacyFields)
{
    const auto path = std::filesystem::temp_directory_path() / "fractalshark-la-initialization.meta";
    auto original = MakeInitialization<uint64_t, HDRFloat<double>, double>(1, 5);
    original.CCoeffSqrInvZCoeff = {3, 4};
    original.CCoeffInvZCoeff = {5, 6};
    {
        std::ofstream stream(path);
        ASSERT_TRUE(original.WriteMetadata(stream));
    }
    ATInfo<uint64_t, HDRFloat<double>, double> restored;
    {
        std::ifstream stream(path);
        ASSERT_TRUE(restored.ReadMetadata(stream));
        ASSERT_FALSE(stream.fail());
    }
    ASSERT_EQ(restored.StepLength, original.StepLength);
    ASSERT_EQ(static_cast<double>(restored.CCoeffSqrInvZCoeff.getRe()), 3.0);
    ASSERT_EQ(static_cast<double>(restored.CCoeffInvZCoeff.getIm()), 6.0);
    ASSERT_EQ(static_cast<double>(restored.factor), 4294967296.0);
    uint64_t iterations = 0;
    HDRFloatComplex<double> delta;
    restored.InitializePixel(true, 100, {}, {}, iterations, delta);
    ASSERT_EQ(iterations, uint64_t{5});
    ASSERT_EQ(static_cast<double>(delta.getRe()), 1.0);
    std::filesystem::remove(path);
}

TEST(LAEvaluation_InvalidReferenceResetsAllOutputs)
{
    EvaluationReference reference;
    reference.m_Valid = false;
    reference.m_Initialize = true;
    reference.m_Stages = {{10, 4, false}};
    uint64_t reads = 0;
    const auto result = EvaluateReference(reference, 100, {1, 2}, 8, 0, reads);
    ASSERT_EQ(result.m_Iterations, uint64_t{0});
    ASSERT_EQ(result.m_ReferenceIteration, uint64_t{0});
    ASSERT_EQ(result.m_Delta.getRe(), 0.0);
    ASSERT_EQ(result.m_Z.getRe(), 1.0);
    ASSERT_EQ(result.m_Z.getIm(), 2.0);
    ASSERT_TRUE(reference.m_Requests.empty());
    ASSERT_EQ(reads, uint64_t{0});
}

TEST(LAEvaluation_InitializationRestoresAbsoluteValueAndPeriodFallback)
{
    for (uint64_t maxReference : {uint64_t{0}, uint64_t{8}}) {
        EvaluationReference reference;
        reference.m_Initialize = true;
        uint64_t reads = 0;
        const auto result = EvaluateReference(reference, 12, {}, maxReference, 7, reads);
        ASSERT_EQ(result.m_Iterations, uint64_t{5});
        ASSERT_EQ(result.m_ReferenceIteration, uint64_t{0});
        ASSERT_EQ(result.m_Delta.getRe(), 1.0);
        ASSERT_EQ(result.m_Z.getRe(), 8.0);
        ASSERT_EQ(reads, uint64_t{1});
    }
}

TEST(LAEvaluation_UnusableStepMapsIntoFinerStage)
{
    EvaluationReference reference;
    reference.m_Stages = {{10, 10, false}, {20, 10, false}};
    reference.m_Steps = {
        {0, 3, true, {}, {}}, {2, 0, false, {0.5, 0.25}, {0.75, -0.25}}, {0, 7, true, {}, {}}};
    uint64_t reads = 0;
    const auto result = EvaluateReference(reference, 100, {}, 8, 0, reads);
    ASSERT_EQ(reference.m_Requests.size(), size_t{3});
    ASSERT_EQ(reference.m_Requests[0].m_LAIndex, uint64_t{20});
    ASSERT_EQ(reference.m_Requests[1].m_LAIndex, uint64_t{10});
    ASSERT_EQ(reference.m_Requests[1].m_Index, uint64_t{3});
    ASSERT_EQ(reference.m_Requests[2].m_Index, uint64_t{4});
    ASSERT_EQ(reference.m_Requests[2].m_Iterations, uint64_t{2});
    ASSERT_EQ(result.m_Iterations, uint64_t{2});
    ASSERT_EQ(result.m_ReferenceIteration, uint64_t{7});
    ASSERT_EQ(result.m_Delta.getRe(), 0.5);
    ASSERT_EQ(result.m_Delta.getIm(), 0.25);
    ASSERT_EQ(result.m_Z.getRe(), 1.25);
    ASSERT_EQ(result.m_Z.getIm(), 0.0);
    ASSERT_EQ(reads, uint64_t{0});
}

TEST(LAEvaluation_InvalidStageFallsBackAndBudgetStopsDescent)
{
    EvaluationReference reference;
    reference.m_Stages = {{10, 10, false}, {20, 10, true}};
    reference.m_Steps = {{2, 0, false, {1, 0}, {0.5, 0}}};
    uint64_t reads = 0;
    const auto result = EvaluateReference(reference, 2, {}, 8, 0, reads);
    ASSERT_EQ(reference.m_Requests.size(), size_t{1});
    ASSERT_EQ(reference.m_Requests[0].m_LAIndex, uint64_t{10});
    ASSERT_EQ(result.m_Iterations, uint64_t{2});
    ASSERT_EQ(result.m_ReferenceIteration, uint64_t{0});
    ASSERT_EQ(result.m_Delta.getRe(), 1.0);
    ASSERT_EQ(result.m_Z.getRe(), 1.5);

    reference.m_Requests.clear();
    reference.m_Stages[1].m_Invalid = false;
    EvaluateReference(reference, 2, {}, 8, 0, reads);
    ASSERT_EQ(reference.m_Requests.size(), size_t{1});
    ASSERT_EQ(reference.m_Requests[0].m_LAIndex, uint64_t{20});
}

TEST(LAEvaluation_BoundaryFallsBackBeforeCommit)
{
    EvaluationReference reference;
    reference.m_Stages = {{10, 10, false}, {20, 10, false}};
    // The coarse proposal lands at +2. Retry the original state in the finer stage.
    reference.m_Steps = {
        {2, 3, false, {1, 0}, {1, 0}}, {1, 0, false, {0.5, 0}, {0.5, 0}}, {0, 7, true, {}, {}}};
    uint64_t reads = 0;
    const auto result = EvaluateReference(reference, 2, {}, 8, 0, reads);
    ASSERT_EQ(reference.m_Requests.size(), size_t{3});
    ASSERT_EQ(reference.m_Requests[1].m_Index, uint64_t{3});
    ASSERT_EQ(reference.m_Requests[1].m_Iterations, uint64_t{0});
    ASSERT_EQ(reference.m_Requests[1].m_Delta.getRe(), 0.0);
    ASSERT_EQ(result.m_Iterations, uint64_t{1});
    ASSERT_EQ(result.m_Z.getRe(), 1.0);
}

TEST(LAEvaluation_RebasesOnMagnitudeAndStageEnd)
{
    for (const bool stageEnd : {false, true}) {
        EvaluationReference reference;
        reference.m_Stages = {{10, stageEnd ? uint64_t{1} : uint64_t{10}, false}};
        reference.m_Steps = {{2, 0, false, {1, 0}, {stageEnd ? 0.75 : -0.75, 0}}, {0, 2, true, {}, {}}};
        uint64_t reads = 0;
        const auto result = EvaluateReference(reference, 100, {}, 8, 0, reads);
        const double expected = stageEnd ? 1.75 : 0.25;
        ASSERT_EQ(reference.m_Requests.size(), size_t{2});
        ASSERT_EQ(reference.m_Requests[1].m_Index, uint64_t{0});
        ASSERT_EQ(reference.m_Requests[1].m_Delta.getRe(), expected);
        ASSERT_EQ(result.m_Iterations, uint64_t{2});
        ASSERT_EQ(result.m_ReferenceIteration, uint64_t{2});
        ASSERT_EQ(result.m_Delta.getRe(), expected);
        ASSERT_EQ(result.m_Z.getRe(), expected);
    }
}

TEST(LAEvaluation_ZeroBudgetDoesNotReadSteps)
{
    EvaluationReference reference;
    reference.m_Stages = {{10, 4, false}};
    uint64_t reads = 0;
    const auto result = EvaluateReference(reference, 0, {0.25, -0.5}, 8, 0, reads);
    ASSERT_TRUE(reference.m_Requests.empty());
    ASSERT_EQ(reads, uint64_t{0});
    ASSERT_EQ(result.m_Iterations, uint64_t{0});
    ASSERT_EQ(result.m_Delta.getRe(), 0.0);
    ASSERT_EQ(result.m_Z.getRe(), 0.25);
    ASSERT_EQ(result.m_Z.getIm(), -0.5);
}

TEST(LAEvaluation_CpuStrictBailoutBoundary)
{
    const auto check = []<class Mantissa>() {
        constexpr Mantissa radius = 2;
        const auto escapes = [](Mantissa real) {
            const HDRFloatComplex<Mantissa> value{HDRFloat<Mantissa>{real}, HDRFloat<Mantissa>{0}};
            auto squared = value.norm_squared();
            HdrReduce(squared);
            return !WithinPixelBailout(squared);
        };
        ASSERT_FALSE(escapes(std::nextafter(radius, Mantissa{0})));
        ASSERT_TRUE(escapes(radius));
        ASSERT_TRUE(escapes(std::nextafter(radius, std::numeric_limits<Mantissa>::infinity())));
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

TEST(LAInitialization_FallbackPreservesTinyOffsets)
{
    CheckBackendFallbackZeros<uint32_t, float>();
    CheckBackendFallbackZeros<uint64_t, float>();
    CheckBackendFallbackZeros<uint32_t, double>();
    CheckBackendFallbackZeros<uint64_t, double>();
}

namespace {
// One row per stage, followed by a reference-zero endpoint. Identity
// coefficients make the repeated terminal reset easy to verify by hand.
struct DescentRow {
    uint64_t StepLength = 2;
    uint64_t NextStageLAIndex = 0;
    double LAThresholdC = 1;
    double LAThreshold = 1;
    const DescentRow &
    GetLAi() const
    {
        return *this;
    }
    struct Prepared {
        bool unusable;
        FloatComplex<double> newDzDeep;
    };
    Prepared
    Prepare(const FloatComplex<double> &d) const
    {
        return FractalShark::LA::Prepare<Prepared>(FloatComplex<double>{0, 0}, d, LAThreshold);
    }
    FloatComplex<double>
    Evaluate(const FloatComplex<double> &d, const FloatComplex<double> &dc) const
    {
        return d + dc;
    }
    FloatComplex<double>
    getRef() const
    {
        return {0, 0};
    }
};
struct DescentTable {
    EvaluationReference source;
    DescentRow row;
    const DescentRow &
    Row(uint64_t, uint64_t slot) const
    {
        ASSERT_TRUE(slot <= 2);
        return row;
    }
};
} // namespace

TEST(LAv3_OneWayDescent)
{
    DescentTable table;
    uint64_t count = 3, cursor = 0;
    FloatComplex<double> delta{0.5, 0};
    const auto descend = [&](uint64_t limit, double offset) {
        FractalShark::LAv3::Traverse(
            table, limit, FloatComplex<double>{offset, 0}, count, cursor, delta);
    };
    // An AT prefix survives rejection. A Stage 0 failure supplies the
    // scalar cursor without attempting any more LA work.
    table.row.NextStageLAIndex = 42;
    table.source.m_Stages = {{0, 1, false}};
    descend(4, 0);
    ASSERT_EQ(cursor, 42ULL);
    descend(8, 1);
    ASSERT_EQ(cursor, 42ULL);
    table.row.LAThreshold = 0.25;
    descend(8, 0);
    ASSERT_EQ(cursor, 42ULL);
    ASSERT_EQ(count, 3ULL);
    ASSERT_EQ(delta.getRe(), 0.5);

    // Empty upper stages do not limit initial descent. Each terminal
    // row resets to slot zero until one remaining update forces fallback.
    table.source.m_Stages = {{0, 1, false}, {0, 1, true}, {0, 1, true}, {0, 1, true}};
    table.row.LAThreshold = 1;
    descend(8, 0);
    ASSERT_EQ(count, 7ULL);
    ASSERT_EQ(delta.getRe(), 0.0625);
    ASSERT_EQ(cursor, 42ULL);
    count = UINT64_MAX - 1;
    descend(UINT64_MAX, 0);
    ASSERT_EQ(count, UINT64_MAX - 1);
    ASSERT_EQ(cursor, 42ULL);
}

TEST(LAv3_ResetCycle)
{
    const auto check = []<class I>() {
        using Complex = FloatComplex<double>;
        FractalShark::LAv3::ResetCycle<I, Complex> cycle{};
        constexpr I cap = std::numeric_limits<I>::max();
        I count = 4;
        cycle.Observe(count, cap, Complex{0., 1.});
        count = 11;
        cycle.Observe(count, cap, Complex{-0., 1.});
        ASSERT_FALSE(cycle.Taken);
        count = 14;
        cycle.Observe(count, cap, Complex{0., 1.});
        count = 18;
        // The fourth event must compare against the second before saving.
        cycle.Observe(count, cap, Complex{-0., 1.});
        ASSERT_TRUE(cycle.Taken);
        ASSERT_EQ(count, cap - (cap - 18) % 7);
        FractalShark::LAv3::ResetCycle<I, Complex> invalid{};
        for (I i = 1; i <= 3; ++i)
            invalid.Observe(i, cap, Complex{std::numeric_limits<double>::infinity(), 0.});
        ASSERT_FALSE(invalid.Taken);
    };
    check.template operator()<uint32_t>();
    check.template operator()<uint64_t>();

    DescentTable table;
    table.source.m_Stages = {{0, 2, false}, {0, 1, true}};
    table.row.NextStageLAIndex = 42;
    // Include exact exhaustion midway through a pair and a short residual.
    for (uint64_t cap = 1; cap < 160; ++cap) {
        uint64_t a = 0, b = 0, ca = 0, cb = 0;
        FloatComplex<double> x{0., 0.}, y{0., 0.}, dc{0., 0.};
        FractalShark::LAv3::Traverse(table, cap, dc, a, ca, x);
        FractalShark::LAv3::Traverse<FractalShark::LAv3::ResetCarryPolicy>(table, cap, dc, b, cb, y);
        ASSERT_EQ(a, b);
        ASSERT_EQ(ca, cb);
        ASSERT_TRUE(FractalShark::LAv3::SameFinite(x.getRe(), y.getRe()));
        ASSERT_TRUE(FractalShark::LAv3::SameFinite(x.getIm(), y.getIm()));
    }
}

} // namespace FractalShark::Tests
