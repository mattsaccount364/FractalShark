#include "stdafx.h"

#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "KernelInvoke.h"
#include "KernelInvokeFeatureFinder.h"
#include "KernelInvokeReferenceSetup.h"
#include "ReferencePackingStudy.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

namespace HpShark::DirectConvolution {
namespace {
struct Evidence {
    std::vector<uint64_t> Data;
    uint64_t Completed{};
    bool Stopped{};

    template <class P>
    void
    Append(const Endpoint<P> &state)
    {
        const auto operand = [&](const HpSharkFloat<P> &v) {
            Data.push_back(v.Exponent);
            Data.push_back(v.GetNegative());
            Data.insert(Data.end(), std::begin(v.Digits), std::end(v.Digits));
        };
        const auto hdr = [&](const auto &v) {
            Data.push_back(v.getExp());
            // A paired mantissa has two independently rounded floats.
            // Compare each representation, including the sign of zero.
            if constexpr (requires {
                              v.getMantissa().head();
                              v.getMantissa().tail();
                          }) {
                Data.push_back(std::bit_cast<uint32_t>(v.getMantissa().head()));
                Data.push_back(std::bit_cast<uint32_t>(v.getMantissa().tail()));
            } else if constexpr (sizeof(v.getMantissa()) == sizeof(float)) {
                Data.push_back(std::bit_cast<uint32_t>(v.getMantissa()));
            } else {
                Data.push_back(std::bit_cast<uint64_t>(v.getMantissa()));
            }
        };
        operand(state.ZReal);
        operand(state.ZImag);
        if constexpr (P::EnableFeatureFinder) {
            ASSERT_TRUE(state.Status == FeatureFinderPlanStatus::Ready);
            operand(state.DzdcReal);
            operand(state.DzdcImag);
            hdr(state.D2Real);
            hdr(state.D2Imag);
        } else {
            ASSERT_TRUE(state.PeriodicityStatus != PeriodicityResult::Unknown);
            Data.push_back(static_cast<uint64_t>(state.PeriodicityStatus));
            Stopped = state.PeriodicityStatus != PeriodicityResult::Continue;
            hdr(state.DzdcX);
            hdr(state.DzdcY);
            ASSERT_TRUE(state.OutputIterCount <= state.MaxOutputIters);
            for (size_t i = 0; i < state.OutputIterCount; ++i) {
                hdr(state.OutputIters[i].x);
                hdr(state.OutputIters[i].y);
            }
        }
        Data.push_back(state.OutputIterCount);
        ASSERT_TRUE(state.OutputIterCount > 0);
        Completed += state.OutputIterCount;
    }

    bool operator==(const Evidence &) const = default;
};

enum class Method { Ntt, Direct, StagedFeatureFinder };

// Only the Newton comparison can request the staged kernel. The same
// default session exercises the production path in both studies.
template <class P>
typename Session<P>::Plan
DirectPlan(uint32_t active, uint64_t limit, Method method)
{
    if constexpr (P::EnableFeatureFinder) {
        if (method == Method::StagedFeatureFinder)
            return Session<P>::SelectStagedFeatureFinder(active);
    }
    ASSERT_TRUE(method == Method::Direct);
    return Session<P>::Select(active, limit, OrbitTables::Fresh, OrbitProduct::Complete);
}

// Both engines get identical converted inputs. A new allocation
// for each trial exposes the cost of planning and preparing the real NTT.
// The comparison interval also includes synchronous checkpoint readback.
template <class P>
Evidence
Measure(const FractalShark::Tests::ReferencePackingStudy::Request &r,
        const HpSharkFloat<P> &x,
        const HpSharkFloat<P> &y,
        int trial,
        std::ofstream &out,
        uint64_t limit,
        Method method)
{
    Evidence evidence;
    const auto begin = std::chrono::steady_clock::now();
    auto setup = begin;
    std::chrono::steady_clock::duration execution{};
    const auto next = [&] {
        // The warm-up also exercises one-step and odd-length checkpoints.
        const uint64_t chunk =
            trial == 0 && evidence.Completed < 8 ? (evidence.Completed == 0 ? 1 : 7) : 1024;
        return int(std::min(chunk, limit - evidence.Completed));
    };
    if (method == Method::Ntt) {
        const HpShark::LaunchParams launch{0, 0};
        auto tables = HpShark::NTT::PrepareHpSharkReferenceTables<P>(launch, x, y, r.Active);
        auto session = [&] {
            if constexpr (P::EnableFeatureFinder)
                return HpShark::NTT::GpuFeatureFinderSession<P>{launch, x, y, *tables};
            else
                return HpShark::NTT::GpuOrbitSession<P>{launch, r.Radius, x, y, *tables, nullptr};
        }();
        setup = std::chrono::steady_clock::now();
        while (evidence.Completed < limit && !evidence.Stopped) {
            const auto start = std::chrono::steady_clock::now();
            session.InvokeChunk(next());
            execution += std::chrono::steady_clock::now() - start;
            evidence.Append<P>(session.GetResults());
        }
    } else {
        const HpShark::LaunchParams launch{0, 0};
        const auto plan = DirectPlan<P>(r.Active, limit, method);
        Session<P> session(launch, typename P::Float{r.Radius}, x, y, plan);
        setup = std::chrono::steady_clock::now();
        while (evidence.Completed < limit && !evidence.Stopped) {
            const auto start = std::chrono::steady_clock::now();
            const auto complete = session.Advance(next());
            execution += std::chrono::steady_clock::now() - start;
            evidence.Append<P>(session.GetResults());
            ASSERT_TRUE(complete || evidence.Stopped);
        }
    }
    const auto ns = [](auto dt) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
    };
    out << r.View << ' ' << P::EnableFeatureFinder << ' ' << P::GlobalNumUint32 << ' ' << r.Active << ' '
        << limit << ' ' << trial << ' ' << int(method) << ' ' << ns(setup - begin) << ' '
        << ns(execution) << ' ' << evidence.Completed << ' ' << evidence.Stopped << '\n';
    out.flush();
    ASSERT_TRUE(out.good());
    return evidence;
}

template <class P>
void
Compare(const FractalShark::Tests::ReferencePackingStudy::Request &r,
        std::ofstream &out,
        Method alternative)
{
    auto x = std::make_unique<HpSharkFloat<P>>();
    auto y = std::make_unique<HpSharkFloat<P>>();
    x->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(r.X), InjectNoiseInLowOrder::Disable);
    y->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(r.Y), InjectNoiseInLowOrder::Disable);
    constexpr int methods = 2;
    ASSERT_EQ(r.Repeats % methods, 0u);
    Evidence oracle;
    for (unsigned trial = 0; trial <= r.Repeats; ++trial) {
        const auto limit = trial ? r.Limit : std::min<uint64_t>(257, r.Limit);
        for (int rank = 0; rank < methods; ++rank) {
            // Rotate the starting method. The first run at each length
            // supplies the exact endpoint and publication oracle for all others.
            const bool useAlternative = (rank + (trial ? trial - 1 : 0)) % methods == 0;
            const auto method = useAlternative ? alternative : Method::Direct;
            auto result = Measure<P>(r, *x, *y, trial, out, limit, method);
            if (trial <= 1 && !rank) {
                if (trial && r.ExpectedPeriod && !P::EnableFeatureFinder) {
                    ASSERT_TRUE(result.Stopped);
                    ASSERT_EQ(result.Completed, r.ExpectedPeriod);
                } else {
                    ASSERT_EQ(result.Completed, limit);
                }
                oracle = std::move(result);
            } else {
                ASSERT_EQ(result.Completed, oracle.Completed);
                ASSERT_EQ(result.Data.size(), oracle.Data.size());
                const auto mismatch =
                    std::mismatch(result.Data.begin(), result.Data.end(), oracle.Data.begin());
                if (mismatch.first != result.Data.end()) {
                    out << "mismatch " << (mismatch.first - result.Data.begin()) << ' '
                        << *mismatch.first << ' ' << *mismatch.second << std::endl;
                }
                ASSERT_TRUE(result == oracle);
            }
        }
    }
}

template <class R, class N>
void
Pair(const FractalShark::Tests::ReferencePackingStudy::Request &r, std::ofstream &out)
{
    ASSERT_TRUE(r.Active > R::GlobalNumUint32 / 2 && r.Active <= R::GlobalNumUint32);
    Compare<R>(r, out, Method::Ntt);
    Compare<N>(r, out, Method::Ntt);
}
} // namespace

void
Run(const FractalShark::Tests::ReferencePackingStudy::Request &r, std::ofstream &out)
{
    if (r.Active <= SharkParams1::GlobalNumUint32)
        Pair<SharkParams1, SharkParamsFeatureFinder1>(r, out);
    else if (r.Active <= SharkParams2::GlobalNumUint32)
        Pair<SharkParams2, SharkParamsFeatureFinder2>(r, out);
    else if (r.Active <= SharkParams3::GlobalNumUint32)
        Pair<SharkParams3, SharkParamsFeatureFinder3>(r, out);
    else if (r.Active <= SharkParams4::GlobalNumUint32)
        Pair<SharkParams4, SharkParamsFeatureFinder4>(r, out);
    else
        Pair<SharkParams5, SharkParamsFeatureFinder5>(r, out);
}

void
RunFeatureFinderComparison(const FractalShark::Tests::ReferencePackingStudy::Request &r,
                           std::ofstream &out)
{
    const auto storage = HpShark::RoundToSupportedLimbCount(r.Active);
    ASSERT_TRUE(r.Active >= HpShark::MinimumEffectiveLimbs(storage) && r.Active <= MaxActive);
    HpShark::DispatchByLimbCount<HpShark::SharkParamsFeatureFinderFamily>(storage, [&]<class P>() {
        if constexpr (P::GlobalNumUint32 <= MaxActive)
            Compare<P>(r, out, Method::StagedFeatureFinder);
    });
}

namespace {
// Independent integer oracle. Encode every active operand at the same
// exact dyadic scale and normalize just once, after signed addition.
// The largest gap below exceeds both common-mode padding and the
// retained checkpoint. NTT planning need not support these inputs.
struct Exact {
    mpz_t Value;
    Exact() { mpz_init(Value); }
    ~Exact() { mpz_clear(Value); }
    Exact(const Exact &) = delete;
    Exact &operator=(const Exact &) = delete;
};

template <class Parameters>
void
CheckWide(int active, int gap, unsigned variant, Method method)
{
    constexpr int words = Parameters::GlobalNumUint32;
    constexpr int bits = 32 * words;
    constexpr int scale = 4 * bits + bits;
    // Fractional scale covers every negative shift, including C and
    // sub-word displacements on the slope. Alternate exact powers
    // of two and signed random normalized inputs with nonzero suffixes.
    std::mt19937 generator(0x95e4u + gap + 17 * variant);
    const auto make = [&](HpSharkFloat<Parameters> &v, int exponent, bool negative) {
        for (auto &digit : v.Digits)
            digit = variant == 4 ? UINT32_MAX : (variant >= 2 ? generator() : 0);
        v.Digits[words - 1] |= 0x80000000u;
        v.SetNegative(negative);
        v.Exponent = 1 - bits + exponent;
    };
    HpSharkFloat<Parameters> cx{}, cy{};
    make(cx, variant == 1 ? -gap : -1, (variant & 1) != 0);
    make(cy, variant == 2 ? -gap : -2, variant != 1);
    const HpShark::LaunchParams launch{0, 0};
    const auto plan = DirectPlan<Parameters>(active, 1, method);
    Session<Parameters> columns{launch, FractalShark::HDRFloat<float>{0}, cx, cy, plan};
    auto &state = columns.GetResults();
    make(state.ZReal, variant == 3 ? -gap : -1, variant == 0);
    make(state.ZImag, variant == 3 ? -2 : -gap, variant == 2);
    make(state.DzdcReal, -gap - 13, variant != 1);
    make(state.DzdcImag, variant == 2 ? -gap - 7 : 1, variant == 3);
    // x² - y² + C includes a borrow across a contracted gap. In a
    // separate case cancel x² exactly to expose the small negative y².
    if (variant == 1)
        make(state.CReal, -2, true);
    const auto encode = [&](Exact &integer, const HpSharkFloat<Parameters> &v) {
        mpz_import(integer.Value, active, -1, sizeof(uint32_t), 0, 0, v.Digits + words - active);
        const int shift = scale + v.Exponent + (words - active) * 32;
        ASSERT_TRUE(shift >= 0);
        mpz_mul_2exp(integer.Value, integer.Value, shift);
        if (v.GetNegative())
            mpz_neg(integer.Value, integer.Value);
    };
    Exact x, y, dx, dy, real, imag, sx, sy, c, tmp;
    encode(x, state.ZReal);
    encode(y, state.ZImag);
    encode(dx, state.DzdcReal);
    encode(dy, state.DzdcImag);
    const auto linear = [&](Exact &result, const HpSharkFloat<Parameters> &value) {
        encode(c, value);
        mpz_mul_2exp(tmp.Value, c.Value, scale);
        mpz_add(result.Value, result.Value, tmp.Value);
    };
    mpz_mul(real.Value, x.Value, x.Value);
    mpz_submul(real.Value, y.Value, y.Value);
    linear(real, state.CReal);
    mpz_mul(imag.Value, x.Value, y.Value);
    mpz_mul_2exp(imag.Value, imag.Value, 1);
    linear(imag, state.CImag);
    mpz_mul(sx.Value, x.Value, dx.Value);
    mpz_submul(sx.Value, y.Value, dy.Value);
    mpz_mul_2exp(sx.Value, sx.Value, 1);
    linear(sx, state.One);
    mpz_mul(sy.Value, x.Value, dy.Value);
    mpz_addmul(sy.Value, y.Value, dx.Value);
    mpz_mul_2exp(sy.Value, sy.Value, 1);
    ASSERT_EQ(cudaMemcpy(state.DeviceResults, &state, sizeof(state), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(columns.Advance(1));
    const auto check = [&](Exact &expected, const HpSharkFloat<Parameters> &actual) {
        const auto sign = mpz_sgn(expected.Value);
        ASSERT_EQ(actual.GetNegative(), sign < 0);
        mpz_abs(expected.Value, expected.Value);
        const int offset = int(mpz_sizeinbase(expected.Value, 2)) - bits;
        ASSERT_EQ(actual.Exponent, sign ? offset - 2 * scale : -100'000'000);
        if (offset >= 0)
            mpz_fdiv_q_2exp(expected.Value, expected.Value, offset);
        else
            mpz_mul_2exp(expected.Value, expected.Value, -offset);
        mpz_import(tmp.Value, words, -1, sizeof(uint32_t), 0, 0, actual.Digits);
        ASSERT_EQ(mpz_cmp(expected.Value, tmp.Value), 0);
    };
    check(real, state.ZReal);
    check(imag, state.ZImag);
    check(sx, state.DzdcReal);
    check(sy, state.DzdcImag);
}

// At the alignment limit a single extra bit changes eligibility. Start
// from the same signed coordinates, then check a second chunk after
// the separated sum to catch a stale period probe, derivative or scratch pointer.
template <class P>
void
CheckGap(int active, int gap)
{
    HpSharkFloat<P> x{}, y{};
    x.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{-2, -1.0f});
    y.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{-2 - gap, 1.0f});
    const HpShark::LaunchParams launch{0, 0};
    const FractalShark::HDRFloat<float> radius{-1000, 1.0f};
    auto tables = HpShark::NTT::PrepareHpSharkReferenceTables<P>(launch, x, y, active);
    const auto open = [&] {
        if constexpr (P::EnableFeatureFinder)
            return HpShark::NTT::GpuFeatureFinderSession<P>{launch, x, y, *tables};
        else
            return HpShark::NTT::GpuOrbitSession<P>{launch, radius, x, y, *tables, nullptr};
    };
    // Three differently sized chunks exercise the first step and both
    // snapshot slots across a chunk boundary.
    constexpr unsigned first = 1, second = 7, third = 33;
    auto ntt = open();
    Evidence reference;
    for (const unsigned steps : {first, second, third}) {
        ntt.InvokeChunk(steps);
        reference.Append<P>(ntt.GetResults());
    }
    const auto check = [&](const typename Session<P>::Plan &plan) {
        Session<P> columns{launch, radius, x, y, plan};
        Evidence actual;
        for (const unsigned steps : {first, second, third}) {
            ASSERT_TRUE(columns.Advance(steps));
            actual.Append<P>(columns.GetResults());
        }
        ASSERT_TRUE(actual == reference);
    };
    check(
        Session<P>::Select(active, first + second + third, OrbitTables::Fresh, OrbitProduct::Complete));
    if constexpr (P::EnableFeatureFinder)
        check(Session<P>::SelectStagedFeatureFinder(active));
}

// Report the actual per-SM capacity before the launch caps it at useful
// column work. Register and shared-memory limits depend on the device.
int
BlocksPerSm(const auto &plan)
{
    int blocks = 0;
    ASSERT_EQ(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, plan.Kernel, Threads, plan.Shared),
              cudaSuccess);
    ASSERT_TRUE(blocks > 0);
    return blocks;
}

// Reopen a completed endpoint in a fresh staged session and ensure that
// the next chunk resumes both derivatives from the uploaded values.
template <class P>
void
CheckFeatureFinderResume(int active)
{
    const HpShark::LaunchParams launch{0, 0};
    HpSharkFloat<P> x{}, y{};
    x.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{-2, -1.375f});
    y.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{-4, 1.25f});
    const auto original = Session<P>::Select(active, 5, OrbitTables::Fresh, OrbitProduct::Complete);
    const auto staged = Session<P>::SelectStagedFeatureFinder(active);
    ASSERT_TRUE(staged.Kernel != original.Kernel);
    ASSERT_TRUE(staged.Blocks >= FeatureFinderRoles && staged.Shared == original.Shared);
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Direct Newton active=" << active << " blocks per SM: Default=" << BlocksPerSm(original)
        << " Staged=" << BlocksPerSm(staged);
    const auto automatic = Session<P>::Select(active, 5, OrbitTables::Fresh, OrbitProduct::Automatic);
    ASSERT_TRUE(automatic.Kernel == original.Kernel);
    Session<P> baseline{launch, typename P::Float{0}, x, y, original};
    ASSERT_TRUE(baseline.Advance(5));
    Session<P> resume{launch, typename P::Float{0}, x, y, staged};
    const auto &source = baseline.GetResults();
    auto &target = resume.GetResults();
    target.ZReal = source.ZReal;
    target.ZImag = source.ZImag;
    target.DzdcReal = source.DzdcReal;
    target.DzdcImag = source.DzdcImag;
    target.D2Real = source.D2Real;
    target.D2Imag = source.D2Imag;
    ASSERT_EQ(cudaMemcpy(target.DeviceResults, &target, sizeof(target), cudaMemcpyHostToDevice),
              cudaSuccess);
    for (const int count : {1, 2, 5}) {
        ASSERT_TRUE(baseline.Advance(count));
        ASSERT_TRUE(resume.Advance(count));
        Evidence expected, actual;
        expected.Append<P>(source);
        actual.Append<P>(target);
        ASSERT_TRUE(actual == expected);
    }
}

// Check the actual device plans at the two ends of each storage bucket.
// The reported residency is capacity before the column-count cap, so a
// short orbit with little independent work need not fill the device.
template <class P>
void
CheckRenderPlans()
{
    constexpr int storage = P::GlobalNumUint32;
    for (int active : {storage / 2 + 1, storage}) {
        const auto direct = Session<P>::Select(active, 1, OrbitTables::Fresh, OrbitProduct::Complete);
        ASSERT_TRUE(direct.Kernel && direct.Blocks >= 2);
        ASSERT_TRUE(direct.Blocks <= (ColumnCount(active) + Warps - 1) / Warps);
        // A single step with fresh tables is inside the Direct budget
        // even at the maximum supported width.
        const auto automatic =
            Session<P>::Select(active, 1, OrbitTables::Fresh, OrbitProduct::Automatic);
        ASSERT_TRUE(automatic.Kernel == direct.Kernel);
        ASSERT_EQ(automatic.Blocks, direct.Blocks);
        ASSERT_EQ(automatic.Shared, direct.Shared);
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Direct active=" << active << " blocks per SM=" << BlocksPerSm(direct);
    }
}

// The stop probe can select either saved bank. Large exponent gaps also
// exercise the separate X^2 and -Y^2 streams during checkpoint completion.
template <class P>
void
CheckRenderStop(uint32_t active, bool period, int gap)
{
    HpSharkFloat<P> x{}, y{};
    if (period) {
        // c = -1 returns to zero on the second probe.
        x.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{-1.0f});
        y.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{0.0f});
    } else {
        // A coordinate near 2 escapes on the third probe. Use dense low
        // words so stale suffixes cannot agree just because both are zero.
        x.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{2.0f});
        y.template FromHDRFloat<float>(FractalShark::HDRFloat<float>{-2 - gap, -1.0f});
        std::mt19937 generator(19);
        for (int i = 0; i < P::GlobalNumUint32 - 2; ++i) {
            x.Digits[i] = generator();
            y.Digits[i] = generator();
        }
    }
    const HpShark::LaunchParams launch{0, 0};
    const typename P::Float radius{0.001f};
    constexpr int limit = 8;
    HpShark::NTT::GpuOrbitSession<P> ntt{launch, radius, x, y, active, nullptr};
    ntt.InvokeChunk(limit);
    Evidence reference;
    reference.Append<P>(ntt.GetResults());
    ASSERT_EQ(reference.Completed, period ? 2u : 3u);
    ASSERT_TRUE(ntt.GetResults().PeriodicityStatus ==
                (period ? PeriodicityResult::PeriodFound : PeriodicityResult::Escaped));
    const auto plan = Session<P>::Select(active, limit, OrbitTables::Fresh, OrbitProduct::Complete);
    Session<P> columns{launch, radius, x, y, plan};
    ASSERT_FALSE(columns.Advance(limit));
    Evidence actual;
    actual.Append<P>(columns.GetResults());
    ASSERT_TRUE(actual == reference);
}
} // namespace

TEST(CudaReference_ColumnSeparateExponents)
{
    for (const auto method : {Method::Direct, Method::StagedFeatureFinder}) {
        for (int gap : {289, 1023, 4129, 8192, 12288, 16385, 32767})
            for (unsigned variant = 0; variant != 4; ++variant)
                CheckWide<SharkParamsFeatureFinder1>(129, gap, variant, method);
    }
}

TEST(CudaReference_ColumnCarryBoundaries)
{
    // A common-origin tile holds 256 pairs, ten more than the active
    // width. Cross the exact boundary with random and maximal products.
    for (const auto method : {Method::Direct, Method::StagedFeatureFinder}) {
        for (int active : {245, 246, 247, 256}) {
            CheckWide<SharkParamsFeatureFinder1>(active, 1, 4, method);
            CheckWide<SharkParamsFeatureFinder1>(active, 32, 3, method);
        }
        CheckWide<SharkParamsFeatureFinder5>(4096, 1, 4, method);
        CheckWide<SharkParamsFeatureFinder5>(4095, 1023, 2, method);
    }
}

TEST(CudaReference_ColumnAlignment)
{
    for (int gap : {0, 1, 31, 32, 255, 256, 257}) {
        CheckGap<SharkParams1>(129, gap);
        CheckGap<SharkParamsFeatureFinder1>(129, gap);
    }
    CheckGap<SharkParams3>(1014, 31);
    CheckGap<SharkParams5>(4096, 257);
    CheckGap<SharkParamsFeatureFinder3>(1015, 256);
}

TEST(CudaReference_ColumnNewtonResume)
{
    CheckFeatureFinderResume<SharkParamsFeatureFinder1>(129);
    CheckFeatureFinderResume<SharkParamsFeatureFinder2>(512);
    CheckFeatureFinderResume<SharkParamsFeatureFinder3>(513);
    CheckFeatureFinderResume<SharkParamsFeatureFinder4>(2048);
    CheckFeatureFinderResume<SharkParamsFeatureFinder5>(4096);
    ASSERT_THROWS(Session<SharkParamsFeatureFinder1>::SelectStagedFeatureFinder(257),
                  FractalShark::FractalSharkSeriousException);
}

TEST(CudaReference_ColumnRenderStop)
{
    for (int active : {129, 256}) {
        CheckRenderStop<SharkParams1>(active, true, 0);
        for (int gap : {0, 300}) {
            CheckRenderStop<SharkParams1>(active, false, gap);
            CheckRenderStop<SharkParamsDbl1>(active, false, gap);
            CheckRenderStop<SharkParamsDbf1>(active, false, gap);
        }
    }
}

TEST(CudaReference_ColumnRenderPlans)
{
    CheckRenderPlans<SharkParams1>();
    CheckRenderPlans<SharkParams2>();
    CheckRenderPlans<SharkParams3>();
    CheckRenderPlans<SharkParams4>();
    CheckRenderPlans<SharkParams5>();
    CheckRenderPlans<SharkParamsDbl1>();
    CheckRenderPlans<SharkParamsDbl2>();
    CheckRenderPlans<SharkParamsDbl3>();
    CheckRenderPlans<SharkParamsDbl4>();
    CheckRenderPlans<SharkParamsDbl5>();
    CheckRenderPlans<SharkParamsDbf1>();
    CheckRenderPlans<SharkParamsDbf2>();
    CheckRenderPlans<SharkParamsDbf3>();
    CheckRenderPlans<SharkParamsDbf4>();
    CheckRenderPlans<SharkParamsDbf5>();
}

} // namespace HpShark::DirectConvolution
