#include "Fractal.h"
#include "LAStudy.h"
#include "LAv3Construction.h"
#include "PerturbationResults.h"
#include "PointZoomBBConverter.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <vector>

namespace FractalShark::Tests {

namespace LAStudy {
namespace {
// Reconstruct a fixed span tree on the CPU. Products and sums are exact
// dyadics until a *complex* result is trimmed toward zero. MSVC's long
// double cannot supply the required 64 significant bits.
class Dyadic {
    mpz_t m_Value;
    int m_Exponent{};

public:
    Dyadic() { mpz_init(m_Value); }
    explicit Dyadic(int n) { mpz_init_set_si(m_Value, n); }
    Dyadic(const Dyadic &v) : m_Exponent(v.m_Exponent) { mpz_init_set(m_Value, v.m_Value); }
    Dyadic(Dyadic &&v) noexcept : Dyadic() { swap(v); }
    ~Dyadic() { mpz_clear(m_Value); }
    void
    swap(Dyadic &v) noexcept
    {
        mpz_swap(m_Value, v.m_Value);
        std::swap(m_Exponent, v.m_Exponent);
    }
    Dyadic &
    operator=(Dyadic v) noexcept
    {
        swap(v);
        return *this;
    }

    // Only two leading MPIR limbs are needed, even when the top limb
    // contains just one bit. Lower limbs cannot affect truncation.
    static Dyadic
    Read(mpf_srcptr x, int width)
    {
        static_assert(GMP_NUMB_BITS == 64);
        const auto size = std::abs(x->_mp_size);
        const auto take = std::min<size_t>(size, 2);
        Dyadic value;
        if (take) {
            mpz_import(value.m_Value, take, -1, sizeof(mp_limb_t), 0, 0, x->_mp_d + size - take);
            if (x->_mp_size < 0)
                mpz_neg(value.m_Value, value.m_Value);
            value.m_Exponent = (int(x->_mp_exp) - int(take)) * GMP_NUMB_BITS;
            value.Trim(width);
        }
        return value;
    }
    void
    Trim(int width)
    {
        const int discard = int(mpz_sizeinbase(m_Value, 2)) - width;
        if (discard > 0) {
            mpz_tdiv_q_2exp(m_Value, m_Value, discard);
            m_Exponent += discard;
        }
    }

    friend Dyadic
    operator*(const Dyadic &a, const Dyadic &b)
    {
        Dyadic v;
        v.m_Exponent = a.m_Exponent + b.m_Exponent;
        mpz_mul(v.m_Value, a.m_Value, b.m_Value);
        return v;
    }
    static Dyadic
    Sum(const Dyadic &a, const Dyadic &b, bool subtract)
    {
        Dyadic v, r;
        v.m_Exponent = std::min(a.m_Exponent, b.m_Exponent);
        mpz_mul_2exp(v.m_Value, a.m_Value, a.m_Exponent - v.m_Exponent);
        mpz_mul_2exp(r.m_Value, b.m_Value, b.m_Exponent - v.m_Exponent);
        if (subtract)
            mpz_sub(v.m_Value, v.m_Value, r.m_Value);
        else
            mpz_add(v.m_Value, v.m_Value, r.m_Value);
        v.Trim(64);
        return v;
    }
    Dyadic
    Twice() const
    {
        Dyadic v{*this};
        ++v.m_Exponent;
        return v;
    }
    HDRFloat<double>
    Publish() const
    {
        if (!mpz_sgn(m_Value))
            return HDRFloat<double>{0.0};
        // Match the reference path's final extraction toward zero.
        const int width = int(mpz_sizeinbase(m_Value, 2));
        return {m_Exponent + width, std::ldexp(mpz_get_d(m_Value), -width)};
    }
    int32_t
    Pack() const
    {
        if (!mpz_sgn(m_Value))
            return 0;
        Dyadic q{*this};
        q.Trim(8);
        const int width = int(mpz_sizeinbase(q.m_Value, 2));
        const int exponent = q.m_Exponent + width - 1;
        constexpr int range = 1 << 22;
        ASSERT_TRUE(exponent >= -range && exponent < range);
        const auto head = uint32_t(mpz_get_ui(q.m_Value)) << (8 - width);
        const auto code = (uint32_t(exponent) << 9) | (uint32_t(mpz_sgn(q.m_Value) < 0) << 8) | head;
        return std::bit_cast<int32_t>(code);
    }
};

struct Wide {
    Dyadic X, Y;
    Wide
    Twice() const
    {
        return {X.Twice(), Y.Twice()};
    }
    HDRFloatComplex<double>
    Publish() const
    {
        return {X.Publish(), Y.Publish()};
    }
    friend Wide
    operator+(const Wide &a, const Wide &b)
    {
        return {Dyadic::Sum(a.X, b.X, false), Dyadic::Sum(a.Y, b.Y, false)};
    }
    friend Wide
    operator*(const Wide &a, const Wide &b)
    {
        return {Dyadic::Sum(a.X * b.X, a.Y * b.Y, true), Dyadic::Sum(a.X * b.Y, a.Y * b.X, false)};
    }
};

struct Coefficients {
    Wide A, B, Q;
};

// Prepare has already applied the first nonlinear step. A span of
// length n has n-1 interior multipliers. A binary join consumes the
// missing boundary reference once (LAv3.Rebuild.equivalent).
Coefficients
Reconstruct(
    const std::vector<Wide> &reference, unsigned start, unsigned length, unsigned leaf, bool quadratic)
{
    if (leaf && length > leaf) {
        const auto mid = length / 2;
        const auto l = Reconstruct(reference, start, mid, leaf, quadratic);
        const auto r = Reconstruct(reference, start + mid, length - mid, leaf, quadratic);
        const auto twice = reference[start + mid].Twice();
        const auto a = twice * l.A;
        Wide q{};
        if (quadratic)
            q = r.A * (twice * l.Q + l.A * l.A) + r.Q * (a * a);
        return {r.A * a, r.A * (twice * l.B) + r.B, std::move(q)};
    }
    const Wide one{Dyadic{1}, Dyadic{}};
    Coefficients v{one, one, {}};
    for (unsigned i = 1; i < length; ++i) {
        const auto twice = reference[start + i].Twice();
        if (quadratic)
            v.Q = twice * v.Q + v.A * v.A;
        v.B = twice * v.B + one;
        v.A = twice * v.A;
    }
    return v;
}

using Reference = PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable>;

std::vector<Wide>
ReadOrbit(const Reference &orbit, int bits)
{
    const auto size = orbit.GetCountOrbitEntries();
    ASSERT_TRUE(orbit.GetReuseSize() >= size);
    std::vector<Wide> values;
    values.reserve(size);
    for (uint32_t i = 0; i < size; ++i) {
        const mpf_t *x{}, *y{};
        orbit.GetUncompressedReuseEntries(i, x, y);
        values.push_back({Dyadic::Read(*x, bits), Dyadic::Read(*y, bits)});
        // Verify the high-precision and uploaded streams have identical
        // cursor numbering, signs and leading significands.
        const auto &point = orbit.GetOrbitData()[i];
        const auto same = [](const Dyadic &full, HDRFloat<double> stored) {
            auto value = full.Publish();
            HdrReduce(value);
            HdrReduce(stored);
            if (value.getMantissa() == 0)
                return stored.getMantissa() == 0;
            return value.getExp() == stored.getExp() &&
                   std::abs(value.getMantissa() - stored.getMantissa()) <= 0x1p-50;
        };
        ASSERT_TRUE(same(values.back().X, point.x));
        ASSERT_TRUE(same(values.back().Y, point.y));
    }
    return values;
}

std::unique_ptr<NativeTable>
Rebuild(const NativeTable &source,
        const std::vector<Wide> &reference,
        unsigned leaf,
        std::vector<PackedSquare> *square)
{
    auto table = std::make_unique<NativeTable>(AddPointOptions::DontSave, L"", L"");
    table->CopyLAReference(source);
    if (square)
        square->resize(table->GetLAs().GetSize());
    for (unsigned stage = 0; stage < table->GetLAStageCount(); ++stage) {
        unsigned cursor = 0;
        const auto &desc = table->GetLAStages()[stage];
        for (unsigned slot = 0; slot < desc.MacroItCount; ++slot) {
            const auto index = desc.LAIndex + slot;
            auto &row = table->GetLAs()[index];
            const auto length = row.LAi.StepLength;
            ASSERT_TRUE(length && length <= reference.size() - cursor);
            const auto value = Reconstruct(reference, cursor, length, leaf, square != nullptr);
            row.ZCoeff = value.A.Publish();
            row.CCoeff = value.B.Publish();
            if (square)
                (*square)[index] = {value.Q.X.Pack(), value.Q.Y.Pack()};
            cursor += length;
        }
    }
    return table;
}

// Retain the View 11 direct-iteration labels and the View 14
// high-precision safe-prefix replay labels from the geometry audit.
// These archived radius-16 scores never reach the kernel and cannot validate
// current radius-two counts. Use LA_HostDirectControls for live witnesses.
std::vector<Probe>
Held(unsigned view)
{
    if (view == 11)
        return {{185, 10, 490099},  {96, 61, 515592},   {185, 245, 492389}, {96, 194, 528596},
                {0, 0, 484125},     {167, 41, 502260},  {19, 42, 492383},   {78, 79, 524159},
                {161, 83, 519330},  {110, 91, 542166},  {232, 102, 495722}, {160, 111, 533739},
                {115, 113, 599900}, {18, 126, 504068},  {233, 126, 496402}, {250, 141, 491417},
                {247, 156, 491764}, {158, 172, 529899}, {150, 182, 529210}, {18, 202, 496601},
                {45, 219, 501535},  {32, 64, 502166},   {96, 64, 517038},   {160, 64, 509142},
                {224, 64, 492688},  {32, 192, 503013},  {96, 192, 528820},  {160, 192, 515997},
                {224, 192, 494871}};
    if (view == 14)
        return {{154, 149, 2147483646},
                {112, 103, 29647634},
                {86, 152, 30372203},
                {82, 133, 17169057},
                {138, 158, 45988376},
                {123, 159, 15058505}};
    return {};
}
} // namespace

void
PrepareRebuilt(unsigned view, const std::filesystem::path &directory)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    const auto probes = Held(view);
    const bool raster = probes.empty();
    // A 256-pixel projection identifies the archived audit coordinates.
    // Timings are collected only on native 3840-by-2160 frames.
    const unsigned w = raster ? Width : 256, h = raster ? Height : 256;
    Fractal camera(w, h, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(view, false);
    camera.ResetDimensions(w, h, 1);
    camera.SetIterType(IterTypeEnum::Bits32);
    if (!raster)
        camera.GetLAParameters() = LAParameters{};
    const auto &box = camera.GetPtz();
    RefOrbitCalc calculator(camera, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1);
    calculator.ResetGuess((box.GetMinX() + box.GetMaxX()) / HighPrecision{2},
                          (box.GetMinY() + box.GetMaxY()) / HighPrecision{2});
    std::ofstream costs(directory / ("construct-" + std::to_string(view) + ".txt"));
    auto start = std::chrono::steady_clock::now();
    const auto record = [&](const char *name) {
        const auto end = std::chrono::steady_clock::now();
        if (raster)
            costs << name << ' '
                  << std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() << '\n';
        costs.flush();
        ASSERT_TRUE(costs.good());
        start = std::chrono::steady_clock::now();
    };
    const auto *orbit =
        calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                         HDRFloat<double>,
                                                         double,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::None>(box);
    ASSERT_TRUE(orbit && orbit->GetCountOrbitEntries() > 1);
    record("mpir");
    costs << "entries " << orbit->GetCountOrbitEntries() << " reuse " << orbit->GetReuseSize() << '\n';
    costs.flush();
    NativeTable second(camera.GetLAParameters(), false, AddPointOptions::DontSave, L"", L"");
    second.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
    record("second");
    NativeTable native(FractalShark::LAv3::ConstructionParameters(camera.GetLAParameters()),
                       true,
                       AddPointOptions::DontSave,
                       L"",
                       L"");
    native.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
    ASSERT_TRUE(native.IsValid() && second.IsValid());
    record("native");
    const auto full = ReadOrbit(*orbit, 64);
    record("input64");
    const auto rounded = ReadOrbit(*orbit, 53);
    record("input53");
    auto serial = Rebuild(native, full, 0, nullptr);
    record("serial");
    constexpr unsigned leaf = 64;
    auto narrowed = Rebuild(native, rounded, leaf, nullptr);
    record("rounded");
    auto linear = Rebuild(native, full, leaf, nullptr);
    record("balanced");
    std::vector<PackedSquare> square;
    auto balanced = Rebuild(native, full, leaf, &square);
    record("square");
    // The sidecar must leave both linear coefficients unchanged.
    for (size_t i = 0; i < square.size(); ++i) {
        const auto &a = linear->GetLAs()[i];
        const auto &b = balanced->GetLAs()[i];
        const auto same = [](const auto &x, const auto &y) {
            return x.getExp() == y.getExp() &&
                   std::bit_cast<uint64_t>(x.getMantissa()) == std::bit_cast<uint64_t>(y.getMantissa());
        };
        ASSERT_TRUE(same(a.ZCoeff.getRe(), b.ZCoeff.getRe()) &&
                    same(a.ZCoeff.getIm(), b.ZCoeff.getIm()));
        ASSERT_TRUE(same(a.CCoeff.getRe(), b.CCoeff.getRe()) &&
                    same(a.CCoeff.getIm(), b.CCoeff.getIm()));
    }
    const NativePanel panel{native,
                            orbit->GetOrbitData(),
                            orbit->GetCountOrbitEntries(),
                            orbit->GetPeriodMaybeZero(),
                            orbit->GetOrbitXLow(),
                            orbit->GetOrbitYLow(),
                            HDRFloat<double>(box.GetDeltaX(w, 1)),
                            HDRFloat<double>(box.GetDeltaY(h, 1)),
                            HDRFloat<double>(orbit->GetHiX() - box.GetMinX()),
                            HDRFloat<double>(orbit->GetHiY() - box.GetMaxY()),
                            w,
                            h,
                            camera.GetNumIterations<uint32_t>(),
                            raster};
    RunRebuilt(panel,
               second,
               {*serial, *balanced, *narrowed, square, probes},
               directory / ("rebuilt-" + std::to_string(view) + ".txt"));
}
} // namespace LAStudy

} // namespace FractalShark::Tests
