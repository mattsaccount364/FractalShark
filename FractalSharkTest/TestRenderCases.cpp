#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "CustomFormula.h"
#include "CustomFormulaMpir.h"
#include "Environment.h"
#include "Exceptions.h"
#include "MenuState.h"
#include "MenuTree.h"
#include "PixelEscape.h"
#include "RenderTestCatalog.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace FractalShark::Tests {

TEST(CustomFormula_FileReload)
{
    RenderTests::ScopedDirectory directory("CustomFormula_FileReload");
    const std::filesystem::path path = "formula.txt";
    ASSERT_THROWS(Formula::ReadFileText(path), FractalSharkSeriousException);
    const auto write = [&](std::string_view text) {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output << text;
        output.close();
        ASSERT_TRUE(output.good());
    };
    // A Windows text editor may include a byte-order mark and CRLF.
    write("\xef\xbb\xbf; Julia\r\nz=pixel:\r\nz^2+(-0.8,0.156)\r\n");
    ASSERT_EQ(Formula::Parse(Formula::ReadFileText(path)).Init.size(), 1u);
    write("z*z+c");
    ASSERT_TRUE(Formula::ReadFileText(path) == "z*z+c");
    write(std::string("z\0+c", 4));
    ASSERT_THROWS(Formula::ReadFileText(path), FractalSharkSeriousException);
    write(std::string(Formula::MaxSourceBytes + 1, 'x'));
    ASSERT_THROWS(Formula::ReadFileText(path), FractalSharkSeriousException);
}

TEST(PixelEscape_Boundary)
{
    ASSERT_TRUE(WithinPixelBailout(std::nextafter(4., 0.)));
    ASSERT_FALSE(WithinPixelBailout(4.));
    ASSERT_FALSE(WithinPixelBailout(std::nextafter(4., 5.)));
    ASSERT_FALSE(WithinPixelBailout(std::numeric_limits<float>::infinity()));
    ASSERT_FALSE(WithinPixelBailout(std::numeric_limits<double>::quiet_NaN()));
    ASSERT_TRUE(WithinPixelBailout(4.f, -0x1p-22f));
    ASSERT_FALSE(WithinPixelBailout(4.f, 0x1p-22f));
    ASSERT_FALSE(WithinPixelBailout(HDRFloat<float>{4.f}));
    ASSERT_TRUE(WithinPixelBailout(HDRFloat<float>{40, 0.f}));
    ASSERT_FALSE(WithinPixelBailout(HDRFloat<double>{5.}));
}

TEST(CustomFormula_Language)
{
    ASSERT_TRUE(Formula::Parse(Formula::ExampleText(0)).DefaultContinuation);
    ASSERT_TRUE(Formula::Parse("dz=dc", Formula::Section::Delta).DefaultContinuation);
    ASSERT_FALSE(Formula::Parse("z=c\n|z|<=256").DefaultContinuation);
    for (size_t index = 0; index < Formula::Examples().size(); ++index) {
        const auto program = Formula::Parse(Formula::ExampleText(index));
        ASSERT_FALSE(program.Step.empty());
        const auto single = Formula::GeneratePtx<float>(program, false);
        const auto wide = Formula::GeneratePtx<double>(program, false);
        ASSERT_TRUE(single.contains(".entry formula32") && single.contains(".entry formula64"));
        ASSERT_FALSE(single.contains(".f64"));
        ASSERT_FALSE(wide.contains(".f32"));
        ASSERT_TRUE(wide.contains("cvt.rn.f64.u32"));
    }
    const auto parsed = Formula::Parse("Z = 0: // comment\n -z^2 + PIXEL ; comment\n |z| <= 4");
    ASSERT_EQ(parsed.Init.size(), 1u);
    ASSERT_EQ(parsed.Step.size(), 1u);
    ASSERT_TRUE(parsed.Step[0].Value.Args[0].Op == "neg");
    ASSERT_TRUE(parsed.Step[0].Value.Args[0].Args[0].Op == "pow");
    ASSERT_TRUE(parsed.Continue.Op == "<=");
    const auto large = Formula::Parse("z = (1e100,0)");
    ASSERT_THROWS(Formula::GeneratePtx<float>(large, false), FractalSharkSeriousException);
    ASSERT_FALSE(Formula::GeneratePtx<double>(large, false).empty());
    const auto grouped = Formula::Parse("2^3^2");
    ASSERT_TRUE(grouped.Step[0].Value.Args[1].Op == "pow");
    for (const auto *bad : {"",
                            "z=",
                            "z=bad",
                            "c=1",
                            "z=c:",
                            "z^2\n|z|<4\nz=c",
                            "sin(z)",
                            "z^2.5",
                            "1.0e9999",
                            "sqrt(1,2)",
                            "if (n<1)\nz=c",
                            "z = z + ; missing operand",
                            "z=1\n@%p bra step",
                            "z=z\nz<4",
                            "z=cos(z)",
                            "z=c:\nz=0:",
                            "if (n<1)\nt=c\nendif\nz=t"}) {
        ASSERT_THROWS(Formula::Parse(bad), FractalSharkSeriousException);
    }
    ASSERT_THROWS(Formula::Parse(std::string(Formula::MaxSourceBytes + 1, 'x')),
                  FractalSharkSeriousException);
    ASSERT_THROWS(Formula::Parse(std::string(100, '-') + "c"), FractalSharkSeriousException);
}

TEST(CustomFormula_Sections)
{
    Formula::Editor draft;
    const auto source = draft.Source;
    draft.Perturbation = true;
    ASSERT_FALSE(draft.Reference.empty());
    ASSERT_FALSE(draft.Delta.empty());
    draft.Perturbation = false;
    ASSERT_EQ(draft.Source, source);
    draft.Perturbation = true;
    draft.Load("; file\r\n[direct]\r\nz^3+c\r\n[reference]\r\nz^3+c\r\n[delta]\r\ndz=dc");
    ASSERT_TRUE(draft.Perturbation);
    ASSERT_EQ(draft.Delta, "dz=dc");
    for (auto invalid : {"[delta]\ndz=0",
                         "[direct]\nz\n[reference]\nz",
                         "[direct]\nz\n[direct]\nz",
                         "[bogus]",
                         "z\n[direct]\nz"})
        ASSERT_THROWS(draft.Load(invalid), FractalSharkSeriousException);
    ASSERT_EQ(draft.Delta, "dz=dc");
    draft.Load("z*z+c");
    ASSERT_FALSE(draft.Perturbation);
    ASSERT_TRUE(draft.Reference.empty() && draft.Delta.empty());
    draft.Perturbation = true;
    ASSERT_THROWS(Formula::Compile(draft), FractalSharkSeriousException);
    for (auto invalid :
         {"ref=dz", "refnext=dz", "z=0", "dc=0", "dz=c", "dz=refnext:\ndz=dc", "dz=real()"})
        ASSERT_THROWS(Formula::Parse(invalid, Formula::Section::Delta), FractalSharkSeriousException);
    for (auto invalid : {"sin(real(z))", "z^2.5", "pow(real(z),c)", "z=dc", "z=diffabs(z,z)"})
        ASSERT_THROWS(Formula::Parse(invalid, Formula::Section::Reference),
                      FractalSharkSeriousException);
    ASSERT_FALSE(Formula::Parse("t=0:\nt=t+1\ndz=dz+t", Formula::Section::Delta).Rebasable);
    ASSERT_FALSE(Formula::Parse("z=z+n", Formula::Section::Reference).Rebasable);
    ASSERT_TRUE(Formula::Parse("dz=dz+dc\nn<3", Formula::Section::Delta).Rebasable);
    size_t paired = 0;
    for (size_t index = 0; index < Formula::Examples().size(); ++index) {
        draft.SelectExample(index);
        if (draft.Delta.empty())
            continue;
        ++paired;
        ASSERT_TRUE(Formula::Parse(draft.Reference, Formula::Section::Reference).Rebasable);
        auto program = Formula::Parse(draft.Delta, Formula::Section::Delta);
        ASSERT_TRUE(program.Rebasable);
        ASSERT_TRUE(Formula::GeneratePtx<float>(program, false).contains("ld.global.v2.f32"));
        ASSERT_TRUE(Formula::GeneratePtx<double>(program, false).contains("ld.global.v2.f64"));
    }
    ASSERT_EQ(paired, 8u);
}

TEST(CustomFormula_Precision)
{
    MPIRPrecision precision(512);
    auto select = [](Formula::Selection options, int power) {
        HighPrecision zoom{1};
        mpf_mul_2exp(zoom.backend(), zoom.backend(), power);
        PointZoomBBConverter view{
            HighPrecision{-1}, HighPrecision{0}, zoom, PointZoomBBConverter::TestMode::Enabled};
        return Formula::SelectPrecision(options, view, 1920, 1080, 1);
    };
    ASSERT_TRUE(Formula::Editor{}.Requested == Formula::Precision::Auto);
    for (auto choice : Formula::Choices)
        ASSERT_TRUE(Formula::FromAlgorithm(Formula::Algorithm(choice)) == choice);
    Formula::Selection options{true, true, false, 64};
    ASSERT_TRUE(select(options, 0) == Formula::Precision::Float);
    ASSERT_TRUE(select(options, 24) == Formula::Precision::DoubleFloat);
    ASSERT_TRUE(select(options, 41) == Formula::Precision::Double);
    ASSERT_THROWS(select(options, 80), FractalSharkSeriousException);
    options.SingleToDoubleRatio = 2;
    ASSERT_TRUE(select(options, 24) == Formula::Precision::Double);
    options.SingleToDoubleRatio = 64;
    options.PairAvailable = false;
    ASSERT_TRUE(select(options, 24) == Formula::Precision::Double);
    options.Perturbation = true;
    options.PairAvailable = true;
    ASSERT_TRUE(select(options, 100) == Formula::Precision::Float);
    ASSERT_TRUE(select(options, 126) == Formula::Precision::Double);
    options.FloatAvailable = false;
    ASSERT_TRUE(select(options, 0) == Formula::Precision::Double);

    for (auto bad : {"sin(real(z))", "tan(1)", "log2(3)", "exp(2)", "pow(2,0.5)", "real(z)^n"}) {
        auto program = Formula::Parse(bad);
        ASSERT_TRUE(program.PairError.contains("Line 1"));
        ASSERT_THROWS(Formula::GeneratePtx<MattDblflt>(program, false), FractalSharkSeriousException);
    }
    auto pair = Formula::GeneratePtx<MattDblflt>(Formula::Parse("z=sqrt(z^3+c)"), true);
    ASSERT_TRUE(pair.contains("enable_smem_spilling") && pair.contains(".maxntid 16,8,1"));
    ASSERT_TRUE(pair.contains("fma.rn.f32") && !pair.contains(".f64"));
    // A binary64 intermediary would lose this exact residual.
    HighPrecision tail{1}, scratch{0};
    mpf_div_2exp(tail.backend(), tail.backend(), 64);
    auto parts = Formula::ProjectPair(HighPrecision{1} + tail, scratch);
    ASSERT_EQ(parts.head(), 1.0f);
    ASSERT_EQ(parts.tail(), 0x1p-64f);
}

TEST(CustomFormula_PtxFile)
{
    RenderTests::ScopedDirectory directory("CustomFormula_PtxFile");
    for (bool perturb : {false, true}) {
        Formula::Editor draft;
        draft.SelectExample(4);
        draft.Perturbation = perturb;
        draft.Source += "\n// test\n//-\n";
        draft.Generate(Formula::Precision::DoubleFloat);
        draft.Ptx->Narrow += "// }\n";
        draft.Ptx->Wide += "/* { */\n";
        auto module = draft.Ptx->Module();
        ASSERT_FALSE(module.contains(".f64"));
        if (perturb)
            ASSERT_TRUE(module.contains("ld.global.v4.f32"));
        draft.Ptx->Save("edited.ptx");
        Formula::Editor restored;
        restored.OpenPtx("edited.ptx");
        ASSERT_FALSE(restored.Override);
        ASSERT_TRUE(restored.Ptx->Module() == module);
        ASSERT_TRUE(static_cast<const Formula::Sources &>(restored) == draft.Ptx->Original);
        restored.UsePtx();
        ASSERT_TRUE(restored.Override && restored.Requested == Formula::Precision::DoubleFloat);
        restored.Source += "\n";
        ASSERT_TRUE(restored.Stale());
        ASSERT_THROWS(restored.UsePtx(), FractalSharkSeriousException);
        ASSERT_TRUE(restored.Ptx->Module() == module);
        restored.Generate(Formula::Precision::Float);
        ASSERT_FALSE(restored.Stale() || restored.Override);
        restored.Ptx->Narrow += "}\n";
        ASSERT_THROWS(restored.Ptx->Module(), FractalSharkSeriousException);
        // Reject a changed launch parameter even if the text would assemble.
        draft.Ptx->Prefix.replace(draft.Ptx->Prefix.find("u32 width"), 3, "u64");
        draft.Ptx->Save("incompatible.ptx");
        ASSERT_THROWS(restored.OpenPtx("incompatible.ptx"), FractalSharkSeriousException);
    }
}

TEST(CustomFormula_Mpir)
{
    MPIRPrecision precision(512);
    const PointZoomBBConverter view{
        HighPrecision{0}, HighPrecision{0}, HighPrecision{1}, PointZoomBBConverter::TestMode::Enabled};
    Formula::MpirRefOrbitCalc calc(UINT64_MAX);
    auto evaluate = [&](std::string source) {
        Formula::ReferenceProgram program{source, Formula::Parse(source, Formula::Section::Reference)};
        Formula::OrbitRequest request{program, view, 1, 256, AddPointOptions::DontSave, nullptr};
        return calc.GetAndCreateUsefulPerturbationResults<double>(request)->Samples[1];
    };
    ASSERT_NEAR(evaluate("(1.00000000000000000000000001-1)*1e26").x, 1.0, 1e-13);
    ASSERT_NEAR(evaluate("1e400*1e-400").x, 1.0, 1e-14);
    auto root = evaluate("sqrt((-3,-4))");
    ASSERT_NEAR(root.x, 1.0, 1e-14);
    ASSERT_NEAR(root.y, -2.0, 1e-14);
    auto inverse = evaluate("conj((2,1))^-1");
    ASSERT_NEAR(inverse.x, 0.4, 1e-14);
    ASSERT_NEAR(inverse.y, 0.2, 1e-14);
    auto fold = evaluate("z=(-1,-2):\nz=abs(z)^2 + flip(3)");
    ASSERT_EQ(fold.x, -3.0);
    ASSERT_EQ(fold.y, 7.0);
    // Neither the false branch nor the short-circuited terms may evaluate 1/0.
    auto value = evaluate("if (n<0 && 1/0<1)\nz=1/0\nelseif (n==0 || 1/0<1)\nif "
                          "(|z|==0)\nz=(3,4)\nendif\nelse\nz=sqrt(-1)\nendif");
    ASSERT_EQ(value.x, 3.0);
    ASSERT_EQ(value.y, 4.0);
    ASSERT_THROWS(evaluate("z=1/z"), FractalSharkSeriousException);
    ASSERT_THROWS(evaluate("sqrt(-1)"), FractalSharkSeriousException);
}

TEST(CustomFormula_Cache)
{
    RenderTests::ScopedDirectory directory("CustomFormula_Cache");
    MPIRPrecision precision(512);
    const PointZoomBBConverter view{HighPrecision{-1},
                                    HighPrecision{-1},
                                    HighPrecision{1},
                                    HighPrecision{1},
                                    PointZoomBBConverter::TestMode::Enabled};
    const auto edge = view.Panned(HighPrecision{1}, HighPrecision{0});
    const auto outside = view.Panned(HighPrecision{2}, HighPrecision{0});
    Formula::MpirRefOrbitCalc calc(UINT64_MAX);
    std::string source = "t=0:\nt=t+1\nz=z+t+n";
    Formula::ReferenceProgram program{source, Formula::Parse(source, Formula::Section::Reference)};
    Formula::OrbitRequest request{program, view, 4, 256, AddPointOptions::EnableWithSave, nullptr};
    const auto *orbit = calc.GetAndCreateUsefulPerturbationResults<float>(request);
    auto generation = orbit->Generation;
    ASSERT_TRUE(calc.GetSomeDetails().contains("temporary mapped file"));
    ASSERT_EQ(orbit->Samples.size(), 5u);
    ASSERT_EQ(orbit->Samples[4].x, 16.0f);
    ASSERT_FALSE(calc.GetUsefulPerturbationResults<double>(request));
    Formula::OrbitRequest moved{program, edge, 2, 256, request.Storage, nullptr};
    ASSERT_EQ(calc.GetAndCreateUsefulPerturbationResults<float>(moved)->Generation, generation);
    ASSERT_TRUE(calc.GetSomeDetails().contains("reused"));
    moved.Limit = 7;
    {
        AbortMonitor abort(false);
        abort.SetStopCalculating(true);
        ASSERT_FALSE(calc.GetAndCreateUsefulPerturbationResults<float>(moved));
        ASSERT_EQ(calc.GetUsefulPerturbationResults<float>(request)->Generation, generation);
        abort.ResetStopCalculating();
    }
    orbit = calc.GetAndCreateUsefulPerturbationResults<float>(moved);
    ASSERT_TRUE(orbit->Generation > generation);
    ASSERT_EQ(orbit->Samples[7].x, 49.0f);
    ASSERT_EQ(orbit->X, HighPrecision{0});
    ASSERT_TRUE(calc.GetSomeDetails().contains("extended"));
    // Cross a mapping growth boundary. The old prefix is still intact.
    moved.Limit = 1u << 17;
    orbit = calc.GetAndCreateUsefulPerturbationResults<float>(moved);
    ASSERT_EQ(orbit->Samples[4].x, 16.0f);
    ASSERT_EQ(orbit->Samples.back().x, static_cast<float>(moved.Limit * moved.Limit));
    Formula::OrbitRequest miss{program, outside, 1, 256, request.Storage, nullptr};
    ASSERT_FALSE(calc.GetUsefulPerturbationResults<float>(miss));
    request.OverrideBits = 320;
    ASSERT_FALSE(calc.GetUsefulPerturbationResults<float>(request));
    request.Storage = AddPointOptions::DontSave;
    generation = calc.GetAndCreateUsefulPerturbationResults<float>(request)->Generation;
    ASSERT_TRUE(calc.GetSomeDetails().contains("RAM"));
    calc.ClearPerturbationResults();
    ASSERT_TRUE(calc.GetSomeDetails().empty());
    ASSERT_TRUE(calc.GetAndCreateUsefulPerturbationResults<float>(request)->Generation > generation);
    // A failed extension leaves the last complete prefix and checkpoint intact.
    source = "z=z+1/(5-n)";
    program = {source, Formula::Parse(source, Formula::Section::Reference)};
    ASSERT_FALSE(calc.GetUsefulPerturbationResults<float>(request));
    generation = calc.GetAndCreateUsefulPerturbationResults<float>(request)->Generation;
    request.Limit = 6;
    ASSERT_THROWS(calc.GetAndCreateUsefulPerturbationResults<float>(request),
                  FractalSharkSeriousException);
    request.Limit = 4;
    ASSERT_EQ(calc.GetAndCreateUsefulPerturbationResults<float>(request)->Generation, generation);
    request.Limit = 5;
    ASSERT_NEAR(
        calc.GetAndCreateUsefulPerturbationResults<float>(request)->Samples[5].x, 137.0 / 60, 1e-6);
}

namespace RenderTests {
namespace {
// An exactly representable square view makes the reference independent of
// coordinate rounding. Keep the intermediate products rounded separately,
// matching the explicit .rn instructions rather than the built-in directed FMAs.
template <typename T>
uint64_t
ReferenceCount(size_t x, size_t y, size_t side, uint64_t limit)
{
    const auto a = T(4) * T(x) / T(side) - T(2);
    const auto b = T(4) * T(side - 1 - y) / T(side) - T(2);
    T u = 0, v = 0;
    for (uint64_t n = 1; n <= limit; ++n) {
        const volatile T xx = u * u, yy = v * v, xy = u * v;
        u = (xx - yy) + a;
        v = (xy + xy) + b;
        const volatile T u2 = u * u, v2 = v * v;
        if (!(u2 + v2 < T(4)))
            return n - 1;
    }
    return limit;
}

void
CheckFormula(Formula::Precision precisionMode, IterTypeEnum bits, const std::string &name)
{
    const bool wide = precisionMode == Formula::Precision::Double;
    const bool pair = precisionMode == Formula::Precision::DoubleFloat;
    ScopedDirectory directory(name);
    MPIRPrecision precision(1024);
    constexpr size_t side = 32;
    constexpr uint64_t cap = 48;
    Fractal f(side, side, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    f.GetRenderPool()->Drain();
    f.View(0, false);
    f.ResetDimensions(side, side, 1);
    f.SetIterType(bits);
    f.SetNumIterations<uint64_t>(cap);
    f.SetResultsAutosave(AddPointOptions::DontSave);
    int frame = 0;
    const auto render = [&](const auto &source, auto check) {
        f.GetRenderPool()->Drain();
        if constexpr (std::is_same_v<std::decay_t<decltype(source)>, RenderAlgorithmEnum>) {
            ASSERT_TRUE(f.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(source)));
            f.ForceRecalc();
        } else if constexpr (std::is_same_v<std::decay_t<decltype(source)>, Formula::Editor>)
            f.InstallFormula(Formula::Compile(source));
        else
            f.InstallFormula(Formula::Compile(source, precisionMode));
        f.CalcFractal(true);
        check(f.GetCurIters());
        const auto file = std::to_wstring(++frame) + L".png";
        ASSERT_EQ(f.SaveCurrentFractal(file, true, SaveOverwritePolicy::SkipExisting), 0);
        f.CleanupThreads(true);
        ASSERT_TRUE(std::filesystem::file_size(file) > 0);
    };
    render("z^2+c", [&](const auto &pixels) {
        for (size_t y = 0; y < side; ++y)
            for (size_t x = 0; x < side; ++x)
                ASSERT_EQ(pixels.GetItersArrayValSlow(x, y),
                          (wide || pair) ? ReferenceCount<double>(x, y, side, cap)
                                         : ReferenceCount<float>(x, y, side, cap));
    });
    render("z=17", [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 0u); });
    render("z=17\n|z|<=256",
           [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 1u); });
    render("z=2", [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 0u); });
    render("z=1", [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 48u); });
    const auto active = f.GetRenderAlgorithm();
    const MenuState menu(f);
    ASSERT_EQ(menu.GetRadioSelection(RadioGroup::RenderAlgorithm),
              static_cast<uint32_t>(FractalCommand::CustomFormula));
    ASSERT_FALSE(menu.CommandEnabled(static_cast<uint32_t>(FractalCommand::FeatureFinderDirect)));
    const auto incompatible =
        wide ? RenderAlgorithmEnum::Gpu1x32Custom : RenderAlgorithmEnum::Gpu1x64Custom;
    ASSERT_FALSE(f.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(incompatible)));
    ASSERT_THROWS(f.InstallFormula(Formula::Compile("bad!", precisionMode)),
                  FractalSharkSeriousException);
    ASSERT_TRUE(f.GetRenderAlgorithm() == active);
    // Exercise branch joins, short circuits, carried state, and both
    // precision paths using a count determined by an independent identity.
    const auto count = [&](const auto &pixels) {
        ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), uint64_t{4});
    };
    // Applying manual PTX must run the edited instructions for the selected
    // counter width. Rejected edits must leave the previous library installed.
    Formula::Editor tuned;
    tuned.Requested = precisionMode;
    tuned.Source = "z=c\nn<3";
    tuned.Generate(precisionMode);
    for (auto *body : {&tuned.Ptx->Narrow, &tuned.Ptx->Wide}) {
        auto pos = body->find("done:\n");
        ASSERT_NE(pos, std::string::npos);
        body->insert(pos + 6,
                     body == &tuned.Ptx->Narrow ? "mov.u32 %count,7;\n" : "mov.u64 %count,8;\n");
    }
    tuned.UsePtx();
    auto diagnostics = Formula::CheckPtx(tuned);
    ASSERT_TRUE(diagnostics.contains("registers/thread") && diagnostics.contains("formula64"));
    render(tuned, [&](const auto &pixels) {
        ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), bits == IterTypeEnum::Bits32 ? 7u : 8u);
    });
    tuned.Ptx->Wide += "not_an_instruction;\n";
    ASSERT_THROWS(Formula::Compile(tuned), FractalSharkSeriousException);
    ASSERT_TRUE(f.GetRenderAlgorithm() == active);
    if (pair) {
        // Both coordinates have head 1. The residual alone decides the branch.
        render("z=(1+1e-10,1-1e-10)\nif (real(z)>1 && imag(z)<1)\nz=flip(z)\nendif\nreal(z)<1 && "
               "imag(z)>1 && n<3",
               count);
        render("z=(1/3,sqrt(2))\nabs(3*real(z)-1)<1e-12 && abs(imag(z)^2-2)<1e-12 && n<3", count);
        render("z=(floor(1-1e-10),round(2.5+1e-10))\nreal(z)==0 && imag(z)==3 && n<3", count);
        ASSERT_THROWS(Formula::Compile("sin(real(z))", precisionMode), FractalSharkSeriousException);
    }
    render("w=0:\nif (n == 0)\nz=(2,3)\nelseif (n == "
           "1)\nz=flip(z)\nelse\nz=z+1\nendif\nw=w+1\n(real(z)<5 && w<6) || n<1",
           count);
    render("z = sqrt((-3,4))\nreal(z)==1 && imag(z)==2 && n<3", count);
    render(wide ? "z=sqrt((1e308,0))\nreal(z)>1e153 && n<3" : "z=sqrt((2e38,0))\nreal(z)>1e19 && n<3",
           count);
    render("z = sqrt(-1)\nn < 3",
           [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 1u); });
    const std::string tol = wide ? "1e-12" : "1e-5";
    if (!pair)
        render("x = real(c)+2.5\nz = exp(log(x)) + pow(x,0.5) - sqrt(x)\nabs(real(z)-x)<" + tol +
                   " && abs(sin(x)^2+cos(x)^2-1)<" + tol + " && abs(tan(x)-0.5463024898437905)<" + tol +
                   " && n<3",
               count);
    render("z = (floor(1.2)+ceil(0.1)+round(2.6),clamp(4,1,2))\nreal(z)==5 && imag(z)==2 && n<3", count);
    render("z = (1+1e-12)-1\nreal(z)>0 && n<3", [&](const auto &pixels) {
        ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), wide || pair ? 4u : 1u);
    });
    // Compare paired presets on a short dyadic grid before roundoff can
    // dominate trajectories. All six precision/counter combinations use it.
    f.SetNumIterations<uint64_t>(5);
    Formula::Editor draft;
    draft.Requested = precisionMode;
    // Both calculators can issue generation one. Exercise the same renderer
    // with a zero Mandelbrot reference and a constant nonzero custom orbit.
    f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::ST);
    const auto builtin =
        wide ? RenderAlgorithmEnum::Gpu1x64PerturbedLAv2PO : RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO;
    const auto checkCenter = [](const auto &pixels) {
        ASSERT_EQ(pixels.GetItersArrayValSlow(side / 2, side / 2 - 1), 5u);
    };
    render(builtin, checkCenter);
    draft.Perturbation = true;
    draft.Reference = "z=1:\nz=1";
    draft.Delta = "dz=0\nreal(z)<1";
    render(draft, [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 1u); });
    render(builtin, checkCenter);
    for (size_t i = 0; i < Formula::Examples().size(); ++i) {
        draft.SelectExample(i);
        if (draft.Delta.empty())
            continue;
        std::vector<uint64_t> expected;
        draft.Perturbation = false;
        render(draft, [&](const auto &pixels) {
            for (size_t y = 0; y < side; ++y)
                for (size_t x = 0; x < side; ++x)
                    expected.push_back(pixels.GetItersArrayValSlow(x, y));
        });
        draft.Perturbation = true;
        render(draft, [&](const auto &pixels) {
            size_t differences = 0;
            for (size_t y = 0; y < side; ++y)
                for (size_t x = 0; x < side; ++x)
                    differences += pixels.GetItersArrayValSlow(x, y) != expected[y * side + x];
            // Allow single-precision boundary pixels.
            ASSERT_TRUE(differences <= 2);
        });
    }
    // One reference step, repeated rebases, and a nonzero initial orbit.
    draft.Perturbation = true;
    draft.Reference = "z=1:\nz=z+1\nreal(z)<2";
    draft.Delta = "dz=0:\ndz=dz\nreal(z)<5";
    render(draft, count);
    // Reopening a tuned perturbation module must restore the reference and
    // its rebase rules along with the device program.
    auto edited = draft;
    edited.Generate(precisionMode);
    edited.Ptx->Save("perturbation.ptx");
    Formula::Editor reopened;
    reopened.OpenPtx("perturbation.ptx");
    reopened.UsePtx();
    render(reopened, count);
    draft.Delta = "t=0:\nt=t+1\ndz=dz+t\nn<4";
    f.InstallFormula(Formula::Compile(draft));
    ASSERT_THROWS(f.CalcFractal(true), FractalSharkSeriousException);
    // A short orbit with state is fine when the first pixel test terminates.
    draft.Delta = "t=0:\nt=t+1\ndz=dz+t\nn<0";
    render(draft, [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 1u); });

    std::string summary, details;
    f.GetRenderDetails(summary, details, false);
    ASSERT_TRUE(summary.contains("Custom reference = reused"));
    f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    render(draft, [](const auto &pixels) { ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 1u); });
    f.GetRenderDetails(summary, details, false);
    ASSERT_TRUE(summary.contains("Custom reference = generated"));

    // Below binary64 pixel spacing around -2, use an independent MPIR
    // recurrence. A radius-16 test permits the tiny delta to grow before
    // comparing the reconstructed pixel, avoiding equality at radius two.
    f.SetNumIterations<uint64_t>(60);
    HighPrecision radius{1};
    mpf_div_2exp(radius.backend(), radius.backend(), 72);
    f.SetOfflineView(PointZoomBBConverter{HighPrecision{-2} - radius,
                                          -radius,
                                          HighPrecision{-2} + radius,
                                          radius,
                                          PointZoomBBConverter::TestMode::Enabled});
    draft.Reference = "z^2+c";
    draft.Delta = "dz=dz*(2*ref+dz)+dc\n|z|<=256";
    render(draft, [&](const auto &pixels) {
        const auto &view = f.GetPtz();
        for (size_t x = 0; x < side; ++x) {
            auto c = view.GetMinX() + view.GetDeltaX(side, 1) * HighPrecision{x};
            HighPrecision z{0};
            uint64_t steps = 0;
            while (steps < 60 && z * z <= HighPrecision{256}) {
                z = z * z + c;
                ++steps;
            }
            ASSERT_EQ(pixels.GetItersArrayValSlow(x, side / 2 - 1), steps);
        }
    });
    // A selected native format cannot represent every viewport. Reject it
    // before starting the reference, and leave the last rendered counts intact.
    const auto retained = f.GetCurIters().GetItersArrayValSlow(0, 0);
    HighPrecision tiny{1};
    mpf_div_2exp(tiny.backend(), tiny.backend(), wide ? 1100 : 160);
    f.SetOfflineView(
        PointZoomBBConverter{-tiny, -tiny, tiny, tiny, PointZoomBBConverter::TestMode::Enabled});
    ASSERT_THROWS(f.CalcFractal(true), FractalSharkSeriousException);
    ASSERT_EQ(f.GetCurIters().GetItersArrayValSlow(0, 0), retained);
    if (pair) {
        // Keep one Auto library installed across navigation. This pitch cannot
        // survive in FP32, even as a delta. Returning to view zero restores it.
        Formula::Editor automatic;
        automatic.Perturbation = true;
        auto checkPrecision = [&](const char *expected) {
            f.GetRenderDetails(summary, details, false);
            ASSERT_TRUE(summary.contains(std::string("Auto -> ") + expected));
        };
        render(automatic, [&](const auto &pixels) {
            ASSERT_EQ(pixels.GetItersArrayValSlow(0, 0), 60u);
            checkPrecision("FP64");
        });
        f.View(0, false);
        f.SetNumIterations<uint64_t>(60); // The built-in view also restores its iteration limit.
        render(RenderAlgorithmEnum::GpuAutoCustom, [&](const auto &pixels) {
            ASSERT_EQ(pixels.GetItersArrayValSlow(side / 2, side / 2 - 1), 60u);
            checkPrecision("FP32");
        });
        // At an intermediate zoom the unsupported transcendental excludes
        // double-float regardless of the device throughput ratio.
        HighPrecision zoom{1};
        mpf_mul_2exp(zoom.backend(), zoom.backend(), 26);
        f.SetOfflineView(PointZoomBBConverter{
            HighPrecision{-1}, HighPrecision{0}, zoom, PointZoomBBConverter::TestMode::Enabled});
        automatic.Perturbation = false;
        automatic.Source = "z=sin(real(pixel))\nn<3";
        render(automatic, [&](const auto &pixels) {
            count(pixels);
            checkPrecision("FP64");
        });
        // Expanding many complex powers exceeds the 2x32 emitter budget.
        // Auto still has a native backend for the same formula.
        if (bits == IterTypeEnum::Bits32) {
            automatic.Source.clear();
            for (int i = 0; i < 32; ++i)
                automatic.Source += "z=z^64+c\n";
            ASSERT_THROWS(Formula::GeneratePtx<MattDblflt>(Formula::Parse(automatic.Source), false),
                          Formula::PtxExpansionLimit);
            auto fallback = Formula::Compile(automatic);
            ASSERT_TRUE(fallback->Resolve(f.GetPtz(), side, side, 1) == Formula::Precision::Double);
        }
    }
    f.View(0, false);
    f.SetNumIterations<uint64_t>(cap);
    f.ResetDimensions(19, 13, 2);
    for (size_t i = 1; i < Formula::Examples().size(); ++i)
        if (!pair || Formula::Parse(Formula::ExampleText(i)).PairError.empty())
            render(Formula::ExampleText(i), [&](const auto &pixels) {
                const auto value = pixels.GetItersArrayValSlow(37, 25);
                // A default rule may reject the very first candidate.
                ASSERT_TRUE(value <= cap);
                if (!Formula::Parse(Formula::ExampleText(i)).DefaultContinuation)
                    ASSERT_TRUE(value > 0);
                if (Formula::Examples()[i].Name == "Blaschke Beast Julia") {
                    // The inner basin settles quickly. The other takes longer
                    // than this short render's cap, even at single precision.
                    bool settled = false, stillMoving = false;
                    for (size_t y = 0; y < 26; ++y) {
                        for (size_t x = 0; x < 38; ++x) {
                            const auto count = pixels.GetItersArrayValSlow(x, y);
                            settled |= count > 1 && count < cap;
                            stillMoving |= count == cap;
                        }
                    }
                    ASSERT_TRUE(settled && stillMoving);
                }
            });
    // A reference arithmetic error is recoverable at the worker boundary.
    // It must neither replace the last frame nor stop the next queued edit.
    const auto previous = f.GetCurIters().GetItersArrayValSlow(0, 0);
    draft.Reference = "z=1/z";
    draft.Delta = "dz=dc";
    f.EnqueueFormula(Formula::Compile(draft)).Wait();
    f.GetRenderPool()->Drain();
    ASSERT_EQ(f.GetCurIters().GetItersArrayValSlow(0, 0), previous);
    f.EnqueueFormula(Formula::Compile("z=c\nn < 2", precisionMode)).Wait();
    f.GetRenderPool()->Drain();
    ASSERT_EQ(f.GetCurIters().GetItersArrayValSlow(0, 0), 3u);
}

// Optional steady-state comparison. Exclude compilation, first-use allocation
// and PNG encoding from both medians. Time full renders including readback.
void
BenchmarkFormula()
{
    ScopedDirectory directory("CustomFormula_Benchmark");
    MPIRPrecision precision(1024);
    constexpr size_t side = 512;
    constexpr uint32_t cap = 4096;
    constexpr size_t samples = 9;
    Fractal fractal(side, side, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    fractal.ResetDimensions(side, side, 1);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetIterationPrecision(1);
    fractal.SetNumIterations<uint32_t>(cap);
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    const auto compileStart = std::chrono::steady_clock::now();
    fractal.InstallFormula(Formula::Compile("z^2+c", Formula::Precision::Float));
    const auto compileMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compileStart)
            .count();
    const auto render = [&](RenderAlgorithmEnum algorithm) {
        fractal.GetRenderPool()->Drain();
        ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
        fractal.ForceRecalc();
        const auto start = std::chrono::steady_clock::now();
        fractal.CalcFractal(true);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        ASSERT_EQ(fractal.GetCurIters().GetItersArrayValSlow(side / 2, side / 2 - 1), cap);
        return std::chrono::duration<double, std::milli>(elapsed).count();
    };
    std::vector<double> builtin, custom;
    for (size_t i = 0; i < samples + 2; ++i) {
        const auto a = render(RenderAlgorithmEnum::Gpu1x32);
        const auto b = render(RenderAlgorithmEnum::Gpu1x32Custom);
        if (i >= 2) {
            builtin.push_back(a);
            custom.push_back(b);
        }
    }
    std::sort(builtin.begin(), builtin.end());
    std::sort(custom.begin(), custom.end());
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Formula compile " << compileMs << " ms, median Gpu1x32 " << builtin[samples / 2]
        << " ms, custom " << custom[samples / 2] << " ms";
    // Measure each arithmetic backend against its own unconstrained results.
    // JIT changes may affect scheduling and spills, never the iteration counts.
    for (bool perturb : {false, true}) {
        for (auto choice :
             {Formula::Precision::Float, Formula::Precision::DoubleFloat, Formula::Precision::Double}) {
            Formula::Editor draft;
            draft.Perturbation = perturb;
            draft.Requested = choice;
            std::vector<uint64_t> baseline;
            for (auto config : {Formula::JitOptions{false, 0},
                                Formula::JitOptions{true, 0},
                                Formula::JitOptions{true, 40},
                                Formula::JitOptions{true, 48},
                                Formula::JitOptions{true, 64}}) {
                auto kernel = Formula::Compile(draft, config);
                auto stats = kernel->Details(choice, false);
                fractal.GetRenderPool()->Drain();
                fractal.InstallFormula(std::move(kernel));
                std::vector<double> times;
                for (size_t i = 0; i < samples + 2; ++i) {
                    double elapsed = render(Formula::Algorithm(choice));
                    if (i >= 2)
                        times.push_back(elapsed);
                }
                std::sort(times.begin(), times.end());
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "Formula bench " << Formula::Name(choice) << (perturb ? " delta" : " direct")
                    << " spill=" << config.AllowSharedSpills << " cap=" << config.RegisterLimit
                    << " median=" << times[samples / 2] << " ms, " << stats;
                const auto &pixels = fractal.GetCurIters();
                for (size_t y = 0; y < side; ++y)
                    for (size_t x = 0; x < side; ++x) {
                        auto actual = pixels.GetItersArrayValSlow(x, y);
                        if (!config.AllowSharedSpills)
                            baseline.push_back(actual);
                        else
                            ASSERT_EQ(actual, baseline[y * side + x]);
                    }
            }
        }
    }
    ASSERT_EQ(fractal.SaveCurrentFractal(L"benchmark.png", true, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CleanupThreads(true);
    ASSERT_TRUE(std::filesystem::file_size("benchmark.png") > 0);
}

const bool formulaRegistered = [] {
    if (Platform::EnvironmentVariable("FRACTALSHARK_FORMULA_BENCHMARK") == "1")
        TestFramework::RegisterCase("CustomFormula_Benchmark", BenchmarkFormula, true, "", false);
    for (auto precisionMode :
         {Formula::Precision::Float, Formula::Precision::Double, Formula::Precision::DoubleFloat})
        for (auto bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
            auto name = std::string("CustomFormula_Render_") +
                        (precisionMode == Formula::Precision::Double  ? "Double"
                         : precisionMode == Formula::Precision::Float ? "Float"
                                                                      : "DoubleFloat") +
                        (bits == IterTypeEnum::Bits32 ? "_Bits32" : "_Bits64");
            TestFramework::RegisterCase(
                name, [=] { CheckFormula(precisionMode, bits, name); }, true, "", false);
        }
    return true;
}();
// Independent direct iteration on the real axis. Use the high-precision
// viewport so the input retains even offsets below binary64 precision at -2.
uint64_t
RealAxisCount(const HighPrecision &c, uint64_t limit)
{
    HighPrecision z{0};
    for (uint64_t count = 0; count < limit; ++count) {
        z = z * z + c;
        if (z * z >= HighPrecision{4})
            return count;
    }
    return limit;
}

// Integer samples give exact boundary cases in every working format. Direct
// CUDA maps its bottom-up sample to the opposite output row from the CPU.
void
CheckEscapeCounts(RenderAlgorithmEnum algorithm, bool gpu, bool chunked, const std::string &name)
{
    ScopedDirectory directory{name};
    MPIRPrecision precision(512);
    constexpr size_t side = 64;
    Fractal f(side, side, nullptr, false, UINT64_MAX, true, gpu ? GpuMode::Auto : GpuMode::Disabled);
    f.GetRenderPool()->Drain();
    f.ResetDimensions(side, side, 1);
    f.SetResultsAutosave(AddPointOptions::DontSave);
    f.SetOfflineView(PointZoomBBConverter{HighPrecision{-32},
                                          HighPrecision{-32},
                                          HighPrecision{32},
                                          HighPrecision{32},
                                          PointZoomBBConverter::TestMode::Enabled});
    ASSERT_TRUE(f.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    const bool bla = GetRenderAlgorithmTupleEntry(algorithm).RequiresReferencePoints;
    if (bla)
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::ST);
    unsigned frame = 0;
    for (auto bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        for (unsigned k : {1u, 4u, 8u, 16u}) {
            if (k != 1 && !chunked)
                continue;
            for (unsigned limit : {1u, 4u, 10u}) {
                f.GetRenderPool()->Drain();
                if (bla)
                    f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                f.SetIterType(bits);
                f.SetIterationPrecision(k);
                f.SetNumIterations<uint64_t>(limit);
                f.ForceRecalc();
                f.CalcFractal(true);
                ASSERT_FALSE(f.GetStopCalculating());
                ASSERT_TRUE(f.GetRenderAlgorithm().Algorithm == algorithm);
                const auto &pixels = f.GetCurIters();
                for (int c : {-2, 0, 1, 2, 16, 17}) {
                    auto expected = RealAxisCount(HighPrecision{c}, limit);
                    if (k > 1) {
                        // The first failed candidate belongs to the counted group.
                        const auto attempted = expected < limit ? expected + 1 : limit;
                        expected = (attempted + k - 1) / k * k;
                    }
                    ASSERT_EQ(pixels.GetItersArrayValSlow(c + 32, gpu && !bla ? 31 : 32), expected);
                }
                const auto file = L"direct-" + std::to_wstring(frame++) + L".png";
                ASSERT_EQ(f.SaveCurrentFractal(file, false, SaveOverwritePolicy::SkipExisting), 0);
                f.CleanupThreads(true);
                ASSERT_TRUE(std::filesystem::is_regular_file(file));
            }
        }
    }
}

const bool pixelEscapeRegistered = [] {
    for (auto algorithm : {RenderAlgorithmEnum::CpuHigh,
                           RenderAlgorithmEnum::Cpu64,
                           RenderAlgorithmEnum::CpuHDR32,
                           RenderAlgorithmEnum::CpuHDR64,
                           RenderAlgorithmEnum::Gpu1x32,
                           RenderAlgorithmEnum::Gpu1x64,
                           RenderAlgorithmEnum::Gpu2x32,
                           RenderAlgorithmEnum::Gpu2x64,
                           RenderAlgorithmEnum::Gpu4x32,
                           RenderAlgorithmEnum::Gpu4x64,
                           RenderAlgorithmEnum::GpuHDRx32,
                           RenderAlgorithmEnum::Cpu64PerturbedBLA,
                           RenderAlgorithmEnum::Cpu32PerturbedBLAHDR,
                           RenderAlgorithmEnum::Cpu64PerturbedBLAHDR,
                           RenderAlgorithmEnum::Gpu1x64PerturbedBLA,
                           RenderAlgorithmEnum::GpuHDRx32PerturbedBLA,
                           RenderAlgorithmEnum::GpuHDRx64PerturbedBLA}) {
        const auto entry = GetRenderAlgorithmTupleEntry(algorithm);
        const bool gpu = entry.Gpu == RequiresGpu::Yes;
        const bool chunked =
            algorithm == RenderAlgorithmEnum::Gpu1x32 || algorithm == RenderAlgorithmEnum::Gpu1x64 ||
            algorithm == RenderAlgorithmEnum::Gpu2x32 || algorithm == RenderAlgorithmEnum::GpuHDRx32;
        const auto name = std::string{"PixelEscape_"} + entry.AlgorithmStr;
        TestFramework::RegisterCase(
            name, [=] { CheckEscapeCounts(algorithm, gpu, chunked, name); }, gpu, "", false);
    }
    return true;
}();

void
CheckScaledCounts(RenderAlgorithmEnum algorithm, IterTypeEnum bits, const std::string &name)
{
    ScopedDirectory directory{name};
    MPIRPrecision precision(1024);
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::ST);
    unsigned frame = 0;
    const auto check = [&](size_t side, uint64_t limit, bool wholeFrame) {
        fractal.GetRenderPool()->Drain();
        fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        fractal.SetIterType(bits);
        fractal.SetNumIterations<uint64_t>(limit);
        fractal.ForceRecalc();
        fractal.CalcFractal(true);
        ASSERT_FALSE(fractal.GetStopCalculating());
        ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == algorithm);
        const auto &counts = fractal.GetCurIters();
        if (wholeFrame) {
            // Each sample in these fixtures remains inside through the cap.
            for (size_t y = 0; y < side; ++y)
                for (size_t x = 0; x < side; ++x)
                    ASSERT_EQ(counts.GetItersArrayValSlow(x, y), limit);
        } else {
            const auto &view = fractal.GetPtz();
            const auto pitch = view.GetDeltaX(side, 1);
            for (size_t x = 0; x < side; ++x) {
                const auto c = view.GetMinX() + pitch * HighPrecision{x};
                const auto im = (view.GetMinY() + view.GetMaxY()) / HighPrecision{2};
                HighPrecision zx{0}, zy{0};
                uint64_t accepted = 0;
                while (accepted < limit) {
                    const HighPrecision next = zx * zx - zy * zy + c;
                    zy = HighPrecision{2} * zx * zy + im;
                    zx = next;
                    if (zx * zx + zy * zy >= HighPrecision{4})
                        break;
                    ++accepted;
                }
                ASSERT_EQ(counts.GetItersArrayValSlow(x, side / 2), accepted);
            }
        }
        const auto filename = L"scaled-" + std::to_wstring(frame++) + L".png";
        ASSERT_EQ(fractal.SaveCurrentFractal(filename, false, SaveOverwritePolicy::SkipExisting), 0);
        fractal.CleanupThreads(true);
        ASSERT_TRUE(std::filesystem::is_regular_file(filename));
    };
    const auto setView = [&](size_t side, int center, const HighPrecision &radius) {
        fractal.GetRenderPool()->Drain();
        fractal.ResetDimensions(side, side, 1);
        fractal.SetOfflineView(PointZoomBBConverter{HighPrecision{center} - radius,
                                                    -radius,
                                                    HighPrecision{center} + radius,
                                                    radius,
                                                    PointZoomBBConverter::TestMode::Enabled});
    };

    // Includes a stationary reference pixel with identically zero displacement.
    setView(8, 0, HighPrecision{1} / HighPrecision{32});
    check(8, 12, true);
    // With anchor +1 the sample -17 escapes despite |-17| < |-18|.
    // Both signs of 2 stop at equality. The sample 0 rebases to zero.
    setView(40, 1, HighPrecision{20});
    check(40, 2, false);
    // Z[1] = 1 has a zero imaginary part and selects the wide fallback.
    setView(8, 1, HighPrecision{1} / HighPrecision{2});
    check(8, 2, false);
    // View 7 used to lose a square of offsets whose squares round to zero.
    fractal.GetRenderPool()->Drain();
    fractal.View(7, false);
    fractal.ResetDimensions(40, 40, 1);
    check(40, 1, true);

    // At c=i the critical orbit enters a two-cycle strictly inside radius
    // two. At pitch 2^-600 the two neighbors escape after 482 accepted steps.
    // Losing a tiny displacement would instead exhaust the budget.
    {
        MPIRPrecision deepPrecision(1024);
        HighPrecision radius{1};
        mpf_div_2exp(radius.backend(), radius.backend(), 599);
        fractal.GetRenderPool()->Drain();
        fractal.ResetDimensions(4, 4, 1);
        fractal.SetOfflineView(PointZoomBBConverter{-radius,
                                                    HighPrecision{1} - radius,
                                                    radius,
                                                    HighPrecision{1} + radius,
                                                    PointZoomBBConverter::TestMode::Enabled});
        check(4, 600, false);
    }

    if (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedScaled) {
        // Adjacent fixtures have the same binary32 head. The residual in
        // the squared norm determines which side of the bailout they occupy.
        const auto gap = HighPrecision{1} / HighPrecision{1 << 24};
        for (int sign : {-1, 1}) {
            setView(4, 0, HighPrecision{2} * (HighPrecision{2} + HighPrecision{sign} * gap));
            check(4, 2, false);
        }
    }
}

// Run the numerical checks in Debug too, independently of PNG checksum generation.
const bool scaledRegistered = [] {
    for (const auto algorithm : {RenderAlgorithmEnum::Gpu1x32PerturbedScaled,
                                 RenderAlgorithmEnum::Gpu2x32PerturbedScaled,
                                 RenderAlgorithmEnum::GpuHDRx32PerturbedScaled}) {
        for (const auto bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
            const auto name = std::string{"RenderCounts_"} +
                              GetRenderAlgorithmTupleEntry(algorithm).AlgorithmStr +
                              (bits == IterTypeEnum::Bits32 ? "_Bits32" : "_Bits64");
            TestFramework::RegisterCase(
                name, [=] { CheckScaledCounts(algorithm, bits, name); }, true, "", false);
        }
    }
    return true;
}();

void
Configure(Fractal &fractal, const RenderCase &test, size_t view)
{
    fractal.GetRenderPool()->Drain();
    fractal.View(view, false);
    fractal.SetIterType(test.Bits);
    if (test.IterationLimit != 0) {
        fractal.SetNumIterations<uint64_t>(test.IterationLimit);
    }
    fractal.ResetDimensions(MatrixDimension(), MatrixDimension(), test.Antialiasing);
    fractal.SetIterationPrecision(test.Step);
    fractal.SetCompressionErrorExp(Fractal::CompressionError::Low, test.Compression);
    fractal.SetResultsAutosave(test.Storage);
    auto &settings = fractal.GetLAParameters();
    settings = LAParameters{};
    if (test.LA == decltype(test.LA)::Relaxed)
        settings.SetAcceptance(LAParameters::Acceptance::Relaxed);
    if (test.LA == decltype(test.LA)::AdjustedDetector) {
        // Keep the original pixel oracle for the manual +3 detector adjustment.
        settings.AdjustStage0PeriodDetectionThreshold2Exponent(3);
        settings.AdjustPeriodDetectionThreshold2Exponent(3);
    }
    fractal.GetLAParameters().SetThreading(test.Threading);
    fractal.SetPerturbationAlg(test.Reference);
    if (IsCustomFormula(test.Algorithm.Algorithm))
        fractal.InstallFormula(
            Formula::Compile(Formula::ExampleText(0), Formula::FromAlgorithm(test.Algorithm.Algorithm)));
    ASSERT_TRUE(fractal.SetRenderAlgorithm(test.Algorithm));
    ASSERT_TRUE(fractal.GetIterType() == test.Bits);
    ASSERT_EQ(fractal.GetGpuAntialiasing(), test.Antialiasing);
    ASSERT_EQ(fractal.GetIterationPrecision(), test.Step);
    ASSERT_EQ(fractal.GetCompressionErrorExp(Fractal::CompressionError::Low), test.Compression);
    if (test.Algorithm.Algorithm != RenderAlgorithmEnum::AUTO) {
        ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == test.Algorithm.Algorithm);
    } else {
        const auto zoom = fractal.GetZoomFactor();
        const auto expected =
            test.AutoGpu ? (zoom < HighPrecision{1e4}    ? RenderAlgorithmEnum::Gpu1x32
                            : zoom < HighPrecision{1e9}  ? RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO
                            : zoom < HighPrecision{1e34} ? RenderAlgorithmEnum::Gpu1x32PerturbedLAv3
                                                         : RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)
                         : (zoom < HighPrecision{1e9}    ? RenderAlgorithmEnum::Cpu64
                            : zoom < HighPrecision{1e34} ? RenderAlgorithmEnum::Cpu64PerturbedBLA
                                                         : RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
        ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == expected);
    }
    fractal.ForceRecalc();
}

void
Calculate(Fractal &fractal, const RenderCase &test)
{
    fractal.GetRenderPool()->Drain();
    fractal.CalcFractal(true);
    ASSERT_FALSE(fractal.GetStopCalculating());
    if (test.Algorithm.Algorithm == RenderAlgorithmEnum::AUTO) {
        const auto algorithm = fractal.GetRenderAlgorithm().Algorithm;
        const auto construction = algorithm == RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR
                                      ? "LA construction = v2"
                                  : IsLAv3(algorithm) ? "LA construction = v3"
                                                      : "LA construction = none";
        std::string summary;
        std::string details;
        fractal.GetRenderDetails(summary, details, false);
        ASSERT_TRUE(summary.contains(construction));
    }
    if (test.Kind == Scenario::Basic && test.View == 0 && test.Antialiasing == 1 &&
        test.Algorithm.Algorithm == RenderAlgorithmEnum::GpuHDRx32) {
        // The HDR direct kernel represents each mantissa with two floats.
        // View 0 spans [-2,2]^2, with device row y stored at height-1-y.
        // For c=i, the exact orbit is i, -1+i, -i, -1+i, ... . Its
        // conjugate is also bounded. A fabricated tail on a zero component
        // can make either one escape. Check counts before palette mapping.
        const auto side = MatrixDimension();
        ASSERT_EQ(side % 4, 0u);
        const auto &counts = fractal.GetCurIters();
        const uint64_t limit = fractal.GetNumIterations<uint64_t>();
        for (const auto y : {side / 4, 3 * side / 4}) {
            const auto count = counts.GetItersArrayValSlow(side / 2, side - 1 - y);
            ASSERT_TRUE(count >= limit);
            ASSERT_TRUE(count - limit < test.Step);
        }
    }
    if (test.Kind == Scenario::ReferenceBackend && test.View == 5 &&
        test.Algorithm.Algorithm == RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR &&
        (test.Reference == RefOrbitCalc::PerturbationAlg::ST ||
         test.Reference == RefOrbitCalc::PerturbationAlg::MT)) {
        const auto &iters = fractal.GetCurIters();
        ASSERT_EQ(iters.GetItersArrayValSlow(0, 0), uint64_t{77'494});
        ASSERT_NE(iters.GetItersArrayValSlow(0, 0),
                  iters.GetItersArrayValSlow(MatrixDimension() / 2, MatrixDimension() / 2));
    }
}

bool
Render(Fractal &fractal, const RenderCase &test, std::string_view id)
{
    Calculate(fractal, test);
    return SaveAndCheck(fractal, id);
}

std::vector<uint64_t>
CaptureIterations(const Fractal &fractal)
{
    const auto &pixels = fractal.GetCurIters();
    const auto width = fractal.GetRenderWidth();
    const auto height = fractal.GetRenderHeight();
    std::vector<uint64_t> counts;
    counts.reserve(width * height);
    for (size_t y = 0; y < height; ++y)
        for (size_t x = 0; x < width; ++x)
            counts.push_back(pixels.GetItersArrayValSlow(x, y));
    return counts;
}

void
ReferenceRoundtrip(Fractal &fractal, const RenderCase &test)
{
    const bool originalHasDetail = Render(fractal, test, test.Name + "_Original");
    const auto expectedIterations = fractal.GetNumIterations<uint64_t>();
    const auto save = [&](CompressToDisk compression, std::string_view suffix) {
        const auto path = std::filesystem::current_path() / ("orbit-" + std::string{suffix});
        fractal.SaveRefOrbit(compression, path.wstring());
        ASSERT_TRUE(std::filesystem::is_regular_file(path));
        ASSERT_TRUE(std::filesystem::file_size(path) != 0);
        return path;
    };
    if (test.View == 5) {
        save(CompressToDisk::Disable, "plain.txt");
        if (std::string_view{test.Algorithm.AlgorithmStr}.find("2x32") == std::string_view::npos) {
            save(CompressToDisk::SimpleCompression, "simple.txt");
        }
    }
    save(CompressToDisk::MaxCompression, "max.txt");
    const auto saved = save(CompressToDisk::MaxCompressionImagina, "max.im");

    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    Configure(fractal, test, 0);
    Render(fractal, test, test.Name + "_Reset");
    if (test.LoadSettings == ImaginaSettings::UseSaved) {
        ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO)));
    }
    fractal.LoadRefOrbit(
        nullptr, CompressToDisk::MaxCompressionImagina, test.LoadSettings, saved.wstring());
    ASSERT_EQ(fractal.GetNumIterations<uint64_t>(), expectedIterations);
    if (test.LoadSettings == ImaginaSettings::UseSaved) {
        const auto savedWidth = expectedIterations <= Fractal::GetMaxIterations<uint32_t>()
                                    ? IterTypeEnum::Bits32
                                    : IterTypeEnum::Bits64;
        ASSERT_TRUE(fractal.GetIterType() == savedWidth);
        if (test.Algorithm.Gpu == RequiresGpu::Yes)
            ASSERT_TRUE(IsLAv3(fractal.GetRenderAlgorithm().Algorithm));
    }
    if (test.Algorithm.Gpu == RequiresGpu::No) {
        ASSERT_TRUE(fractal.SetRenderAlgorithm(test.Algorithm));
    }
    // Exercise the original counter width even when the loader recommended a
    // narrower one. A cache miss must regenerate at the loaded center, not View 0.
    const bool counterChanged = fractal.GetIterType() != test.Bits;
    fractal.SetIterType(test.Bits);
    fractal.ResetDimensions(MatrixDimension(), MatrixDimension(), test.Antialiasing);
    fractal.ForceRecalc();
    Calculate(fractal, test);
    // SaveAndCheck transfers ownership of the iteration buffer to the PNG writer.
    const auto loaded = counterChanged ? CaptureIterations(fractal) : std::vector<uint64_t>{};
    const bool loadedHasDetail = SaveAndCheck(fractal, test.Name + "_Decompressed");
    // The deliberately lossy sweep includes settings that erase detail.
    // SaveAndCheck still checks the decoded pixel checksum for each setting.
    constexpr auto normal =
        Fractal::DefaultCompressionExp[static_cast<size_t>(Fractal::CompressionError::Low)];
    if (test.Kind != Scenario::Compression || test.Compression == normal)
        ASSERT_TRUE(!originalHasDetail || loadedHasDetail);
    if (counterChanged) {
        // Recompute independently at the restored bounds. A preset can have a
        // different radius after conversion through the file's HRReal format.
        // Compare every raw count so palette collisions cannot hide a bad guess.
        const auto selected = fractal.GetRenderAlgorithm();
        fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        ASSERT_TRUE(fractal.SetRenderAlgorithm(selected));
        fractal.ForceRecalc();
        Calculate(fractal, test);
        ASSERT_EQ(fractal.SaveCurrentFractal(L"fresh.png", true, SaveOverwritePolicy::SkipExisting), 0);
        fractal.CleanupThreads(true);
        ASSERT_TRUE(loaded == CaptureIterations(fractal));
    }
}

void
Imagina(Fractal &fractal, const RenderCase &test)
{
    const auto fixture = FractalShark::Platform::FindEmbeddedImaginaFixture(test.Fixture);
    ASSERT_TRUE(fixture.has_value());
    const auto path = std::filesystem::current_path() / "fixture.im";
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char *>(fixture->bytes.data()), fixture->bytes.size());
        ASSERT_TRUE(output.good());
    }
    bool hasPreset = false;
    for (const auto &info : FractalShark::Platform::GetEmbeddedImaginaFixtureInfos()) {
        if (info.name == test.Fixture) {
            hasPreset = info.presetView.has_value();
        }
    }
    if (hasPreset) {
        Render(fractal, test, test.Name + "_Original");
    }
    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO)));
    fractal.LoadRefOrbit(
        nullptr, CompressToDisk::MaxCompressionImagina, ImaginaSettings::UseSaved, path.wstring());
    // Pin rendering independently of GPU availability, while checking the saved location and orbit.
    ASSERT_TRUE(fractal.SetRenderAlgorithm(test.Algorithm));
    fractal.SetIterType(test.Bits);
    fractal.ResetDimensions(MatrixDimension(), MatrixDimension(), test.Antialiasing);
    fractal.ForceRecalc();
    Render(fractal, test, test.Name + "_Imagina");
}
} // namespace

void
Execute(const RenderCase &test)
{
    ASSERT_TRUE(test.DisabledReason.empty());
    ScopedDirectory directory{test.Name};
    const bool useGpu = test.AutoGpu ||
                        (test.Algorithm.Algorithm != RenderAlgorithmEnum::AUTO &&
                         test.Algorithm.Gpu == RequiresGpu::Yes) ||
                        FractalShark::RefOrbitBackendPolicy::IsGpu(test.Reference);
    Fractal fractal{static_cast<int>(MatrixDimension()),
                    static_cast<int>(MatrixDimension()),
                    nullptr,
                    false,
                    UINT64_MAX,
                    true,
                    useGpu ? GpuMode::Auto : GpuMode::Disabled};
    ASSERT_FALSE(useGpu && fractal.GpuBypassed());
    fractal.GetRenderPool()->Drain();
    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    Configure(fractal, test, test.View);
    switch (test.Kind) {
        case Scenario::ReferenceSave:
        case Scenario::Compression:
            ReferenceRoundtrip(fractal, test);
            break;
        case Scenario::Imagina:
            Imagina(fractal, test);
            break;
        case Scenario::Reuse:
            // The second camera is much deeper. A replay that overestimates its
            // source precision can yield a uniform frame. Reject that outcome
            // even when generating replacement checksums.
            if (test.Algorithm.Algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedLAv2 ||
                test.Algorithm.Algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2) {
                // Both deep views exceed the range of these two original non-HDR selections.
                // Check the explicit renderer's range guard, then exercise reuse with its HDR variant.
                ASSERT_THROWS(fractal.CalcFractal(true), std::range_error);
                auto hdrTest = test;
                hdrTest.Algorithm = GetRenderAlgorithmTupleEntry(
                    test.Algorithm.RequiresCompression ? RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2
                                                       : RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2);
                Configure(fractal, hdrTest, test.View);
                ASSERT_TRUE(Render(fractal, hdrTest, test.Name + "_HdrOriginal"));
                Configure(fractal, hdrTest, 12);
                ASSERT_TRUE(Render(fractal, hdrTest, test.Name + "_HdrPerturbed"));
                break;
            }
            ASSERT_TRUE(Render(fractal, test, test.Name + "_Original"));
            Configure(fractal, test, 12);
            ASSERT_TRUE(Render(fractal, test, test.Name + "_Perturbed"));
            break;
        default:
            Render(fractal, test, test.Name);
            if (test.Kind == Scenario::ReferenceBackend &&
                test.Reference >= RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed &&
                test.Reference <= RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3) {
                RefOrbitDetails originalDetails;
                fractal.GetSomeDetails(originalDetails);
                ASSERT_TRUE(originalDetails.CompressedIntermediateIters > 0);
                const auto originalZoom = fractal.GetZoomFactor();
                fractal.PanByFraction(0.25, 0.25);
                // ZoomAtCenter uses additive edge scaling: -0.375 shrinks the box by four.
                fractal.ZoomAtCenter(-0.375);
                ASSERT_TRUE(fractal.GetZoomFactor() > originalZoom);
                // Bound this additional reuse probe; the original preset is rendered above in full.
                fractal.SetNumIterations<uint64_t>(500'000);
                fractal.ForceRecalc();
                ASSERT_TRUE(Render(fractal, test, test.Name + "_ReusedAfterZoom"));
                RefOrbitDetails reusedDetails;
                fractal.GetSomeDetails(reusedDetails);
                ASSERT_TRUE(reusedDetails.ExtraIntermediatePrecision > 0);
            }
            if (test.Storage == AddPointOptions::EnableWithoutSave) {
                fractal.SavePerturbationOrbits();
            }
            break;
    }
}
} // namespace RenderTests

} // namespace FractalShark::Tests
