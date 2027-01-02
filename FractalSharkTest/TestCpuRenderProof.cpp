#include "stdafx.h"

#include "CpuRenderTrace.h"
#include "Fractal.h"
#include "RefOrbit/RefOrbitDetails.h"
#include "RenderTestSupport.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace FractalShark::Tests {

namespace {

template <class Range, class Writer>
void
WriteArray(std::ostream &out, const Range &entries, Writer write)
{
    out << '[';
    bool first = true;
    for (const auto &entry : entries) {
        if (!first) {
            out << ',';
        }
        write(out, entry);
        first = false;
    }
    out << ']';
}

void
WriteNumber(std::ostream &out, const FractalShark::CpuTraceNumber &number)
{
    if (!number.m_Finite) {
        out << "null";
        return;
    }
    out << "{\"exponent\":" << number.m_Exponent << ",\"negative\":" << number.m_Negative
        << ",\"limbs\":";
    WriteArray(out, number.m_Limbs, [](std::ostream &stream, uint64_t limb) { stream << limb; });
    out << '}';
}

void
WritePoint(std::ostream &out, const FractalShark::CpuTraceComplex &point)
{
    out << "{\"real\":";
    WriteNumber(out, point.m_Real);
    out << ",\"imag\":";
    WriteNumber(out, point.m_Imag);
    out << '}';
}

void
WriteRow(std::ostream &out, const FractalShark::CpuTraceRow &row)
{
    out << "{\"length\":" << row.m_Length << ",\"fallback\":" << row.m_Fallback << ",\"reference\":";
    WritePoint(out, row.m_Reference);
    out << ",\"zCoeff\":";
    WritePoint(out, row.m_ZCoeff);
    out << ",\"cCoeff\":";
    WritePoint(out, row.m_CCoeff);
    out << ",\"threshold\":";
    WriteNumber(out, row.m_Threshold);
    out << ",\"offsetThreshold\":";
    WriteNumber(out, row.m_OffsetThreshold);
    out << '}';
}

void
WriteStage(std::ostream &out, const FractalShark::CpuTraceStage &stage)
{
    out << "{\"threshold\":";
    WriteNumber(out, stage.m_Threshold);
    out << ",\"rows\":";
    WriteArray(out, stage.m_Rows, WriteRow);
    out << '}';
}

void
WriteEvent(std::ostream &out, const FractalShark::CpuTraceEvent &event)
{
    out << "{\"kind\":" << static_cast<int>(event.m_Kind) << ",\"begin\":" << event.m_Begin
        << ",\"length\":" << event.m_Length << ",\"reference\":" << event.m_Reference
        << ",\"stage\":" << event.m_Stage << ",\"slot\":" << event.m_Slot << ",\"value\":";
    WritePoint(out, event.m_Value);
    if (event.m_La) {
        const auto &state = *event.m_La;
        out << ",\"incoming\":";
        WritePoint(out, state.m_Incoming);
        out << ",\"prepared\":";
        WritePoint(out, state.m_Prepared);
        out << ",\"output\":";
        WritePoint(out, state.m_Output);
        out << ",\"carried\":";
        WritePoint(out, state.m_Carried);
        out << ",\"reset\":" << state.m_Reset;
    }
    out << ",\"magnitude\":";
    WriteNumber(out, event.m_Magnitude);
    out << ",\"hasMagnitude\":" << event.m_HasMagnitude << ",\"escaped\":" << event.m_Escaped << '}';
}

void
WritePixel(std::ostream &out, const FractalShark::CpuTracePixel &pixel)
{
    out << "{\"count\":" << pixel.m_Count << ",\"escaped\":" << pixel.m_Escaped
        << ",\"complete\":" << pixel.m_Complete << ",\"offset\":";
    WritePoint(out, pixel.m_Offset);
    out << ",\"events\":";
    WriteArray(out, pixel.m_Events, WriteEvent);
    out << '}';
}

void
WriteImport(std::ostream &out, const FractalShark::CpuTraceImport &import)
{
    out << "{\"waypoints\":";
    WriteArray(out, import.m_Waypoints, [](std::ostream &stream, const auto &waypoint) {
        stream << "{\"index\":" << waypoint.m_Index << ",\"rebase\":" << waypoint.m_Rebase << '}';
    });
    out << ",\"rebases\":";
    WriteArray(out, import.m_Rebases, [](std::ostream &stream, uint64_t index) { stream << index; });
    out << ",\"reads\":";
    WriteArray(out, import.m_Reads, [](std::ostream &stream, const auto &reference) {
        if (reference) {
            stream << *reference;
        } else {
            stream << "null";
        }
    });
    out << ",\"denominators\":";
    WriteArray(out, import.m_CorrectionDenominators, WriteNumber);
    out << ",\"finalSamples\":";
    WriteArray(out, import.m_FinalSamples, WritePoint);
    out << '}';
}

void
Export(std::string_view name, const FractalShark::CpuRenderTrace &trace)
{
    const auto path = RenderTests::OutputDirectory() / (std::string(name) + ".json");
    std::ofstream out(path);
    out << std::boolalpha << "{\"version\":2,\"columns\":" << trace.m_Columns
        << ",\"rows\":" << trace.m_Rows << ",\"limit\":" << trace.m_Limit << ",\"min\":";
    WritePoint(out, trace.m_Min);
    out << ",\"max\":";
    WritePoint(out, trace.m_Max);
    out << ",\"anchor\":";
    WritePoint(out, trace.m_Anchor);
    out << ",\"reference\":";
    WriteArray(out, trace.m_Reference, WritePoint);
    out << ",\"stages\":";
    WriteArray(out, trace.m_Stages, WriteStage);
    out << ",\"pixels\":";
    WriteArray(out, trace.m_Pixels, WritePixel);
    if (trace.m_Import) {
        out << ",\"imagina\":";
        WriteImport(out, *trace.m_Import);
    }
    out << "}\n";
    out.close();
    ASSERT_TRUE(out.good());
}

HighPrecision
PeriodEightCenter(size_t bisections)
{
    // The eighth critical iterate changes sign over this real bracket.
    // Use guard precision beyond the requested bisection depth.
    MPIRPrecision precision(bisections + 256);
    auto low = HighPrecision{-177} / HighPrecision{128};
    auto high = HighPrecision{-707} / HighPrecision{512};
    const HighPrecision two{2};
    for (size_t i = 0; i < bisections; ++i) {
        auto trial = (low + high) / two;
        HighPrecision z{0};
        for (size_t n = 0; n < 8; ++n) {
            z = z * z + trial;
        }
        if (mpf_sgn(z.backend()) > 0) {
            low = std::move(trial);
        } else {
            high = std::move(trial);
        }
    }
    return (low + high) / two;
}

HighPrecision
BinaryRadius(size_t shift)
{
    HighPrecision value{1};
    mpf_div_2exp(value.backend(), value.backend(), shift);
    return value;
}

PointZoomBBConverter
MakeView(const HighPrecision &centerX, const HighPrecision &centerY, const HighPrecision &radius)
{
    return {centerX - radius,
            centerY - radius,
            centerX + radius,
            centerY + radius,
            PointZoomBBConverter::TestMode::Enabled};
}

PointZoomBBConverter
MakeView(const HighPrecision &center, const HighPrecision &radius)
{
    return MakeView(center, HighPrecision{0}, radius);
}

// A deliberately independent MPIR loop uses the full pixel coordinate and
// neither the reduced reference nor a linear approximation.
void
CompareWithDirect(const Fractal &fractal, const FractalShark::CpuRenderTrace &trace)
{
    const auto &view = fractal.GetPtz();
    const auto dx = (view.GetMaxX() - view.GetMinX()) / HighPrecision{trace.m_Columns};
    const auto dy = (view.GetMaxY() - view.GetMinY()) / HighPrecision{trace.m_Rows};
    const HighPrecision bailout{4};
    const HighPrecision two{2};
    const auto &buffer = fractal.GetCurIters();
    for (uint64_t y = 0; y < trace.m_Rows; ++y) {
        for (uint64_t x = 0; x < trace.m_Columns; ++x) {
            const auto cx = view.GetMinX() + dx * HighPrecision{x};
            const auto cy = view.GetMaxY() - dy * HighPrecision{y};
            HighPrecision xValue{0}, yValue{0};
            uint64_t count = 0;
            for (; count < trace.m_Limit; ++count) {
                auto nextX = xValue * xValue - yValue * yValue + cx;
                yValue = two * xValue * yValue + cy;
                xValue = std::move(nextX);
                if (xValue * xValue + yValue * yValue >= bailout) {
                    break;
                }
            }
            const auto &pixel = trace.m_Pixels[y * trace.m_Columns + x];
            ASSERT_TRUE(pixel.m_Complete);
            ASSERT_EQ(pixel.m_Count, buffer.GetItersArrayValSlow(x, y));
            ASSERT_EQ(pixel.m_Count, count);
            ASSERT_EQ(pixel.m_Escaped, count < trace.m_Limit);
        }
    }
}

bool
HasJump(const FractalShark::CpuRenderTrace &trace, FractalShark::CpuTraceEvent::Kind kind)
{
    return std::ranges::any_of(trace.m_Pixels, [kind](const auto &pixel) {
        return std::ranges::any_of(pixel.m_Events, [kind](const auto &event) {
            return event.m_Kind == kind && event.m_Length > 1;
        });
    });
}

FractalShark::CpuRenderTrace
Render(Fractal &fractal, std::string_view name, std::optional<FractalShark::CpuTraceImport> imported)
{
    fractal.GetRenderPool()->Drain();
    FractalShark::CpuRenderTrace trace;
    {
        FractalShark::ScopedCpuRenderTrace capture{trace};
        fractal.CalcFractal(true);
    }
    ASSERT_TRUE(!trace.m_Pixels.empty());
    trace.m_Import = std::move(imported);
    CompareWithDirect(fractal, trace);
    const auto basename = std::filesystem::path(name);
    ASSERT_EQ(fractal.SaveCurrentFractal(basename.wstring(), false, SaveOverwritePolicy::SkipExisting),
              0);
    fractal.CleanupThreads(true);
    if (TestFramework::CurrentOptions().ExportCpuProofTraces) {
        Export(name, trace);
    }
    return trace;
}

FractalShark::CpuRenderTrace
Render(Fractal &fractal, std::string_view name)
{
    return Render(fractal, name, std::nullopt);
}

void
Configure(Fractal &fractal, RenderAlgorithmEnum algorithm, const PointZoomBBConverter &view)
{
    fractal.GetRenderPool()->Drain();
    fractal.SetIterType(IterTypeEnum::Bits64);
    fractal.SetNumIterations<uint64_t>(99);
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::ST);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    fractal.GetRenderPool()->Drain();
    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
}

} // namespace

TEST(CpuProof_NativeLaATAndBla)
{
    RenderTests::ScopedDirectory directory("CpuProof_NativeLaATAndBla");
    MPIRPrecision precision(1024);
    const auto center = PeriodEightCenter(768);
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &parameters = fractal.GetLAParameters();
    parameters.SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
    const auto view = MakeView(center, BinaryRadius(160));
    Configure(fractal, RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR, view);
    const auto standard = Render(fractal, "cpu-proof-la64");
    ASSERT_TRUE(HasJump(standard, FractalShark::CpuTraceEvent::Kind::LA));
    ASSERT_FALSE(HasJump(standard, FractalShark::CpuTraceEvent::Kind::AT));

    parameters.AdjustLAThresholdScaleExponent(2 - parameters.GetLAThresholdScaleExp());
    Configure(fractal, RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR, view);
    ASSERT_TRUE(HasJump(Render(fractal, "cpu-proof-at64"), FractalShark::CpuTraceEvent::Kind::AT));

    Configure(fractal, RenderAlgorithmEnum::Cpu32PerturbedBLAV2HDR, view);
    Render(fractal, "cpu-proof-la32");
    Configure(fractal, RenderAlgorithmEnum::Cpu64PerturbedBLA, MakeView(center, BinaryRadius(80)));
    ASSERT_TRUE(HasJump(Render(fractal, "cpu-proof-bla64"), FractalShark::CpuTraceEvent::Kind::BLA));

    // Equality rejects -2 immediately. Nearby points to the right can reach the cap.
    Configure(fractal,
              RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR,
              MakeView(HighPrecision{-2}, BinaryRadius(12)));
    fractal.SetNumIterations<uint64_t>(25);
    const auto mixed = Render(fractal, "cpu-proof-la-bailout");
    ASSERT_TRUE(std::ranges::any_of(mixed.m_Pixels, [](const auto &pixel) { return pixel.m_Escaped; }));
    ASSERT_TRUE(std::ranges::any_of(mixed.m_Pixels, [](const auto &pixel) { return !pixel.m_Escaped; }));
}

TEST(CpuProof_LaTransfer)
{
    RenderTests::ScopedDirectory directory("CpuProof_LaTransfer");
    MPIRPrecision precision(1024);
    const auto exercise = [](const PointZoomBBConverter &view, std::string_view name, bool expectReset) {
        Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
        fractal.GetLAParameters().SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
        Configure(fractal, RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR, view);
        // Cross the 64-update partition cutoff on the two expanding orbits.
        fractal.SetNumIterations<uint64_t>(65);
        const auto trace = Render(fractal, name);
        bool covered = false;
        for (const auto &pixel : trace.m_Pixels) {
            if (pixel.m_Offset.m_Real.m_Limbs.empty() && pixel.m_Offset.m_Imag.m_Limbs.empty()) {
                continue;
            }
            size_t consecutive = 0;
            bool afterReset = false;
            for (const auto &event : pixel.m_Events) {
                if (!event.m_La) {
                    consecutive = 0;
                    afterReset = false;
                    continue;
                }
                ++consecutive;
                covered |= expectReset ? afterReset : consecutive >= 4;
                // A reset before the terminal row must have come from the magnitude test.
                afterReset = event.m_La->m_Reset &&
                             event.m_Slot + 2 < trace.m_Stages[event.m_Stage].m_Rows.size();
            }
        }
        ASSERT_TRUE(covered);
    };
    // Small nonzero offsets reject the coarse row while retaining several fine jumps.
    // Use an expanding real orbit with enough margin for the trace enclosure.
    exercise(MakeView(HighPrecision{-1.5}, BinaryRadius(45)), "cpu-proof-la-expand", false);
    exercise(
        MakeView(HighPrecision{0}, HighPrecision{1}, BinaryRadius(90)), "cpu-proof-la-rotate", false);
    // The grid straddles the period-two center, allowing cancellation at a return.
    exercise(
        MakeView(HighPrecision{-1} + BinaryRadius(80), BinaryRadius(79)), "cpu-proof-la-reset", true);
}

TEST(CpuProof_AutoReuse)
{
    RenderTests::ScopedDirectory directory("CpuProof_AutoReuse");
    MPIRPrecision precision(4608);
    const auto center = PeriodEightCenter(4352);
    const auto radius = BinaryRadius(4096);
    // Keep the short return within the view radius and both coordinates nonzero.
    // MT3 loads exact zeros with exponent zero in the HDR comparison path.
    const auto imaginary = BinaryRadius(4200);
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    const auto view = MakeView(center, imaginary, radius);
    Configure(fractal, RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR, view);
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    ASSERT_TRUE(fractal.GetPerturbationAlg() == RefOrbitBackend::MTPeriodicity3);

    // Auto uses plain MT3 at this depth. The two proof traces below require
    // the intermediate anchor, so explicitly request reuse and recalculate
    // the coordinate precision with the reuse padding before the first render.
    fractal.SetPerturbationAlg(RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed3);
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    ASSERT_TRUE(fractal.GetPerturbationAlg() == RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed3);
    Render(fractal, "cpu-proof-reuse-source");
    RefOrbitDetails reference;
    fractal.GetSomeDetails(reference);
    ASSERT_TRUE(reference.CompressedIntermediateIters > 0);
    ASSERT_TRUE(reference.InternalPeriodMaybeZero >= 5);

    const auto moved = center + radius / HighPrecision{2};
    ASSERT_TRUE(fractal.RecenterViewCalc(MakeView(moved, imaginary, radius / HighPrecision{4})));
    Render(fractal, "cpu-proof-reuse-medium");
    RefOrbitDetails regenerated;
    fractal.GetSomeDetails(regenerated);
    ASSERT_TRUE(regenerated.ExtraIntermediatePrecision > 0);
}

TEST(CpuProof_ImaginaImport)
{
    RenderTests::ScopedDirectory directory("CpuProof_ImaginaImport");
    MPIRPrecision precision(768);
    const auto center = PeriodEightCenter(512);
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    Configure(fractal, RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR, MakeView(center, BinaryRadius(160)));
    Render(fractal, "cpu-proof-imagina-source");
    const auto format = CompressToDisk::MaxCompressionImagina;
    fractal.SaveRefOrbit(format, L"cpu-proof-imagina.orbit");
    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    FractalShark::CpuRenderTrace importTrace;
    {
        FractalShark::ScopedCpuRenderTrace capture{importTrace};
        fractal.LoadRefOrbit(
            nullptr, format, ImaginaSettings::ConvertToCurrent, L"cpu-proof-imagina.orbit");
    }
    ASSERT_TRUE(importTrace.m_Import.has_value());
    fractal.ForceRecalc();
    Render(fractal, "cpu-proof-imagina-import", std::move(importTrace.m_Import));
}

} // namespace FractalShark::Tests
