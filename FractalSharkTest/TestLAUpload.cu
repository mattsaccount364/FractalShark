#include "stdafx.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "../FractalSharkGpuLib/GPU_LAv3Reference.h"
#include "../FractalSharkGpuLib/LAv3Step.h"
#include "GPU_LAReference.h"
#include "GPU_ReferenceIter.h"
#include "KernelInvoke.h"
#include "KernelInvokeReferenceSetup.h"
#include "LAReference.h"
#include "LAStudy.h"
#include "PerturbationResultsHelpers.h"
#include "QuadraticStudy.h"
#include "TestFramework.h"

// Perturb.cuh consumes the orbit descriptor and type traits above.
#include "../FractalSharkGpuLib/Perturb.cuh"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

struct UploadResult {
    double Value;
    double Z;
    uint64_t Step;
    uint64_t Descent;
    bool BelowThreshold;
    bool AtThreshold;
    bool BudgetRejected;
    bool RowRejected;
    uint64_t RowFallback;
};

class TestStream {
public:
    cudaStream_t m_Stream{};
    TestStream() { ASSERT_EQ(cudaStreamCreate(&m_Stream), cudaSuccess); }
    ~TestStream() { cudaStreamDestroy(m_Stream); }
};

template <class T> class TestDeviceBuffer {
public:
    T *m_Data{};
    TestDeviceBuffer() { ASSERT_EQ(cudaMalloc(&m_Data, sizeof(T)), cudaSuccess); }
    ~TestDeviceBuffer() { cudaFree(m_Data); }
};

template <typename IterType, class Float, class SubType>
__global__ void
InspectUploaded(const GPU_LAReference<IterType, Float, SubType> *reference,
                IterType index,
                UploadResult *output)
{
    const auto step =
        reference->getLA(0, {Float{0.125}, Float{0}}, {Float{0.0625}, Float{0}}, index, 0, 100);
    const auto value = step.Evaluate({Float{0.0625}, Float{0}});
    if constexpr (GPU_LAInfoDeep<IterType, Float, SubType>::IsHDR) {
        output->Value = value.getRe().toDouble();
        output->Z = step.getZ(value).getRe().toDouble();
    } else {
        output->Value = static_cast<double>(value.getRe());
        output->Z = static_cast<double>(step.getZ(value).getRe());
    }
    output->Step = step.step;
    output->Descent = step.nextStageLAindex;
    output->BelowThreshold = reference->IsLAStageInvalid(0, {Float{0.03125}, Float{0}});
    output->AtThreshold = reference->IsLAStageInvalid(0, {Float{0.0625}, Float{0}});
    output->BudgetRejected = reference->getLA(0, {}, {}, index, 0, 1).unusable;
    const auto rejected = reference->getLA(0, {}, {Float{0}, Float{-0.125}}, index, 0, 100);
    output->RowRejected = rejected.unusable;
    output->RowFallback = rejected.nextStageLAindex;
}

template <typename IterType, class SourceFloat, class SourceSubType, class Float, class SubType>
void
CheckUpload(size_t rows, FractalShark::LA::StorageLocation location)
{
    LAReference<IterType, SourceFloat, SourceSubType, PerturbExtras::Disable> source{
        AddPointOptions::DontSave, L"", L""};
    source.GetLAs().MutableResize(rows + 1);
    source.GetLAStages().MutableResize(1);
    source.GetLAStages()[0] =
        LAStageInfo<IterType, SourceFloat>{0, static_cast<IterType>(rows), SourceFloat{0.0625}};
    for (size_t i = 0; i <= rows; ++i) {
        auto &row = source.GetLAs()[i];
        row.Ref = {SourceFloat{i == rows ? 7.0f : 1.0f}, SourceFloat{0}};
        row.ZCoeff = {SourceFloat{2}, SourceFloat{0}};
        row.CCoeff = {SourceFloat{3}, SourceFloat{0}};
        row.LAThreshold = SourceFloat{100};
        row.LAThresholdC = SourceFloat{0.125};
        row.LAi = LAInfoI<IterType>{2, 17};
    }
    TestStream stream;
    GPU_LAReference<IterType, Float, SubType> reference{source, stream.m_Stream, location};
    ASSERT_EQ(reference.CheckValid(), static_cast<uint32_t>(cudaSuccess));
    TestDeviceBuffer<GPU_LAReference<IterType, Float, SubType>> descriptor;
    TestDeviceBuffer<UploadResult> output;
    ASSERT_EQ(
        cudaMemcpyAsync(
            descriptor.m_Data, &reference, sizeof(reference), cudaMemcpyHostToDevice, stream.m_Stream),
        cudaSuccess);
    InspectUploaded<<<1, 1, 0, stream.m_Stream>>>(
        descriptor.m_Data, static_cast<IterType>(rows - 1), output.m_Data);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    UploadResult result{};
    ASSERT_EQ(
        cudaMemcpyAsync(&result, output.m_Data, sizeof(result), cudaMemcpyDeviceToHost, stream.m_Stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.m_Stream), cudaSuccess);
    ASSERT_NEAR(result.Value, 0.71875, 0.0);
    ASSERT_NEAR(result.Z, 7.71875, 0.0);
    ASSERT_EQ(result.Step, uint64_t{2});
    ASSERT_EQ(result.Descent, uint64_t{17});
    ASSERT_FALSE(result.BelowThreshold);
    ASSERT_TRUE(result.AtThreshold);
    ASSERT_TRUE(result.BudgetRejected);
    ASSERT_TRUE(result.RowRejected);
    ASSERT_EQ(result.RowFallback, uint64_t{17});
}

} // namespace

TEST(CudaLAUpload_MatchingLayouts)
{
    CheckUpload<uint32_t, HDRFloat<float>, float, HDRFloat<float>, float>(
        3, FractalShark::LA::StorageLocation::DevicePreferred);
    CheckUpload<uint64_t, HDRFloat<double>, double, HDRFloat<double>, double>(
        3, FractalShark::LA::StorageLocation::DevicePreferred);
    CheckUpload<uint32_t, float, float, float, float>(
        3, FractalShark::LA::StorageLocation::DevicePreferred);
}

TEST(CudaLAUpload_ConvertedChunks)
{
    CheckUpload<uint32_t, HDRFloat<double>, double, HDRFloat<float>, float>(
        170000, FractalShark::LA::StorageLocation::DevicePreferred);
}

TEST(CudaLAUpload_HostFallback)
{
    CheckUpload<uint32_t, HDRFloat<float>, float, HDRFloat<float>, float>(
        3, FractalShark::LA::StorageLocation::Host);
    CheckUpload<uint32_t, HDRFloat<double>, double, HDRFloat<float>, float>(
        3, FractalShark::LA::StorageLocation::Host);
}

namespace {
// Runtime operands keep the compiler from constant-folding the aligned
// products. A float FMA would erase the double residual entirely.
template <typename T>
__global__ void
CheckPerturbKernel(T low, int exponent, int *passed)
{
    using Scalar = HDRFloat<T>;
    const Scalar one{0, T{1}};
    const Scalar wide{0, T{1} + low};
    const Scalar tiny{exponent, T{-1.5}};
    const Scalar zero{0, T{0}};
    Scalar real;
    Scalar imag;
    Scalar::custom_perturb2(real, imag, wide, one, one, one, zero, zero);
    const auto residual = Scalar::template custom_perturb1<false>(wide, one, one, one, zero);
    bool ok = real.toDouble() == static_cast<double>(low) && real.toDouble() == residual.toDouble();
    Scalar::custom_perturb2(real, imag, one, one, one, one, tiny, zero);
    ok = ok && real.getMantissa() == T{-1.5} && real.getExp() == exponent && imag.toDouble() == 2.0;
    Scalar::custom_perturb2(real, imag, one, one, one, Scalar{0, T{-1}}, zero, tiny);
    ok = ok && imag.getMantissa() == T{-1.5} && imag.getExp() == exponent && real.toDouble() == 2.0;

    // Double-float must retain a nonzero tail through multiplication by unity.
    using Pair = CudaDblflt<dblflt>;
    using Extended = HDRFloat<Pair>;
    const Pair lower{1.0f}, big{2.0f}, boundary{256.0f};
    const Pair below{256.0f, -0x1p-20f}, above{256.0f, 0x1p-20f};
    ok = ok && lower <= big && !(big <= lower) && boundary <= boundary && below <= boundary &&
         !(above <= boundary) && Pair{-2.0f} <= Pair{-1.0f};
    const Extended x{0, Pair{1.0f, 0x1p-30f}};
    const Extended unity{0, Pair{1.0f, 0.0f}};
    Extended re;
    Extended im;
    Extended::custom_perturb3(re, im, x, unity, Extended{}, unity, Extended{}, Extended{});
    *passed = ok && re.getMantissa().d.tail == 0x1p-30f && im.getMantissa().d.tail == 0x1p-30f;
}

template <typename T>
void
CheckPerturbDevice(T low, int exponent)
{
    TestStream stream;
    TestDeviceBuffer<int> output;
    CheckPerturbKernel<<<1, 1, 0, stream.m_Stream>>>(low, exponent, output.m_Data);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    int passed = 0;
    ASSERT_EQ(
        cudaMemcpyAsync(&passed, output.m_Data, sizeof(int), cudaMemcpyDeviceToHost, stream.m_Stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.m_Stream), cudaSuccess);
    ASSERT_EQ(passed, 1);
}
} // namespace

TEST(CudaLA_CustomPerturb)
{
    CheckPerturbDevice<float>(0x1p-20f, -200);
    CheckPerturbDevice<double>(0x1p-40, -1200);
}

namespace {

// Compare the actual scalar loop with screening disabled and enabled, using
// the same uploaded orbit. Lanes mix hits, cancellation, zeros and escape.
template <typename I, class M, PerturbExtras Extras>
__global__ void
CheckScalarKernel(GPUPerturbSingleResults<I, HDRFloat<M>, Extras> orbit, int *passed)
{
    using T = HDRFloat<M>;
    const unsigned lane = threadIdx.x;
    const T dcX = lane == 0 ? T{32} : lane == 1 ? T{-0.25f} : T{-16, M{1}};
    const T dcY = lane == 1 ? T{-0.125f} : lane == 2 ? T{} : T{-18, M{-1}};
    bool ok = true;
    const T zx{0.25f}, zy{0.125f};
    const bool hit =
        FractalShark::LAv3::Classify(zx, zy, dcX, dcY) == FractalShark::LAv3::Decision::Skip;
    ok = ok && hit == (lane > 2);
    // Every prefix, including the first terminal successor and several
    // rewinds. A nonzero start also exercises random decompressor entry.
    for (I length = 0; length <= 19; ++length) {
        const I limit = length + 7;
        I a = 7, b = 7, i = lane % 3, j = i;
        T x{}, y{}, u{}, v{};
        FractalShark::LAv3::ScalarTail<FractalShark::LAv3::UnscreenedTailPolicy>(
            orbit, limit, dcX, dcY, a, i, x, y);
        FractalShark::LAv3::ScalarTail<FractalShark::LAv3::ClassicPolicy>(
            orbit, limit, dcX, dcY, b, j, u, v);
        ok = ok && a == b && i == j && x.getExp() == u.getExp() && y.getExp() == v.getExp() &&
             x.getMantissa() == u.getMantissa() && y.getMantissa() == v.getMantissa();
        if (lane == 0)
            ok = ok && a == 7;
        if (lane == 3 && length == 1)
            ok = ok && b == 8 && j == 1;
    }
    const int unanimous = __all_sync(0xffffffffu, ok);
    if (lane == 0)
        *passed = unanimous;
}

template <typename I, class M, PerturbExtras Extras>
void
CheckScalarDevice()
{
    using T = HDRFloat<M>;
    // c = 1/4+i/8. The compressed case reconstructs z1 and z2, then
    // loads the final waypoint. The next iteration must rewind first.
    const T cx{0.25f}, cy{0.125f};
    std::vector<GPUReferenceIter<T, Extras>> points;
    T x{}, y{};
    constexpr I last = 3;
    for (I k = 0; k <= last; ++k) {
        if constexpr (Extras == PerturbExtras::Disable)
            points.emplace_back(x, y);
        else if (k == 0 || k == last)
            points.emplace_back(x, y, static_cast<IterTypeFull>(k));
        const T oldX = x;
        x = x * x - y * y + cx;
        y = T{2} * oldX * y + cy;
        HdrReduce(x);
        HdrReduce(y);
    }
    TestStream stream;
    GPUPerturbSingleResults<I, T, Extras> orbit{
        static_cast<I>(points.size()), last + 1, 0, cx, cy, points.data(), stream.m_Stream};
    ASSERT_EQ(orbit.CheckValid(), static_cast<uint32_t>(cudaSuccess));
    TestDeviceBuffer<int> result;
    CheckScalarKernel<I, M, Extras><<<1, 32, 0, stream.m_Stream>>>(orbit, result.m_Data);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    int passed = 0;
    ASSERT_EQ(
        cudaMemcpyAsync(&passed, result.m_Data, sizeof(int), cudaMemcpyDeviceToHost, stream.m_Stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.m_Stream), cudaSuccess);
    ASSERT_EQ(passed, 1);
}

} // namespace

TEST(CudaLA_ScalarScreen)
{
    CheckScalarDevice<uint32_t, float, PerturbExtras::Disable>();
    CheckScalarDevice<uint32_t, double, PerturbExtras::Disable>();
    CheckScalarDevice<uint64_t, float, PerturbExtras::Disable>();
    CheckScalarDevice<uint64_t, double, PerturbExtras::Disable>();
    CheckScalarDevice<uint32_t, float, PerturbExtras::SimpleCompression>();
    CheckScalarDevice<uint32_t, double, PerturbExtras::SimpleCompression>();
    CheckScalarDevice<uint64_t, float, PerturbExtras::SimpleCompression>();
    CheckScalarDevice<uint64_t, double, PerturbExtras::SimpleCompression>();
}

namespace {
// Device-only witnesses compile the same row arithmetic as the host studies.
// Distinct kernel instantiations keep selector flags out of the timed body.
template <class I, class T, class M, FractalShark::QuadraticStudy::Method Method>
__global__ void
CheckQuadraticDevice(int *passed)
{
    using Complex = std::conditional_t<std::is_same_v<T, M>, FloatComplex<M>, HDRFloatComplex<M>>;
    const Complex one{T{1}, T{0}};
    const Complex minus{T{-1}, T{0}};
    const Complex q{T{0.125}, T{0}};
    FractalShark::QuadraticStudy::Jet<Complex> jet{one, one};
    jet.Advance(minus, one);
    const auto correction = jet.Quadratic;
    const auto linear = jet.A * q + jet.B * q;
    auto result = correction.Apply(Method, linear, q, q);
    result.Reduce();
    constexpr bool full = Method == FractalShark::QuadraticStudy::Method::Full;
    constexpr bool parameter = Method == FractalShark::QuadraticStudy::Method::Parameter;
    T expected{full ? -0.3125f : parameter ? -0.359375f : -0.375f};
    T expectedC{0.19140625f};
    HdrReduce(expected);
    HdrReduce(expectedC);
    const auto a = correction.Scale(jet.A, q);
    const auto b = correction.Bias(Complex{}, jet.B, q);
    // The period-two center has A=-2, B=-1, V=2, W=1.
    auto c = a * b;
    c.Reduce();
    ATInfo<I, T, M> at{};
    at.StepLength = 7;
    at.ThresholdC = T{1};
    at.SqrEscapeRadius = T{4};
    HdrReduce(at.ThresholdC);
    HdrReduce(at.SqrEscapeRadius);
    at.RefC = minus;
    at.InvZCoeff = one;
    I n{}, m{};
    Complex old{}, fresh{};
    const I limit = I{8192} + threadIdx.x;
    FractalShark::LAv3::AtCycle<I, Complex> tracker{};
    at.InitializePixel(true, limit, Complex{}, Complex{}, n, old);
    at.InitializePixel(true, limit, Complex{}, Complex{}, m, fresh, tracker);
    const bool ok = n == m && tracker.Saved == limit / at.StepLength &&
                    FractalShark::LAv3::SameFinite(old.getRe(), fresh.getRe()) &&
                    FractalShark::LAv3::SameFinite(old.getIm(), fresh.getIm()) &&
                    result.getRe() == expected && c.getRe() == expectedC;
    const int all = __all_sync(0xffffffff, ok);
    if (threadIdx.x == 0)
        *passed = all;
}
template <class I, class T, class M, FractalShark::QuadraticStudy::Method Method>
void
RunQuadraticDevice()
{
    TestDeviceBuffer<int> result;
    CheckQuadraticDevice<I, T, M, Method><<<1, 32>>>(result.m_Data);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    int passed = 0;
    ASSERT_EQ(cudaMemcpy(&passed, result.m_Data, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(passed, 1);
}
template <class I, class T, class M>
void
QuadraticCases()
{
    RunQuadraticDevice<I, T, M, FractalShark::QuadraticStudy::Method::Linear>();
    RunQuadraticDevice<I, T, M, FractalShark::QuadraticStudy::Method::Full>();
    RunQuadraticDevice<I, T, M, FractalShark::QuadraticStudy::Method::Parameter>();
}
} // namespace
TEST(CudaLA_QuadraticAndCycle)
{
    QuadraticCases<uint32_t, float, float>();
    QuadraticCases<uint64_t, double, double>();
    QuadraticCases<uint32_t, HDRFloat<float>, float>();
    QuadraticCases<uint32_t, HDRFloat<double>, double>();
    QuadraticCases<uint64_t, HDRFloat<float>, float>();
    QuadraticCases<uint64_t, HDRFloat<double>, double>();
}

namespace {
// The two executables must agree on values, never on workspace layout,
// pointers, alignment holes or stale samples outside the returned window.
// Optional test-only paths select the cross-build oracle. Without them the
// ordinary GPU suite still compares two independent sessions on dirty scratch.
std::filesystem::path
OracleDirectory(const char *name)
{
#ifdef _WIN32
    size_t length = 0;
    ASSERT_EQ(getenv_s(&length, nullptr, 0, name), 0);
    if (!length)
        return {};
    std::vector<char> value(length);
    ASSERT_EQ(getenv_s(&length, value.data(), value.size(), name), 0);
    return value.data();
#else
    const char *value = std::getenv(name);
    return value ? value : "";
#endif
}

class OrbitOracle {
    std::ofstream m_Record;
    std::ifstream m_Compare;

public:
    explicit OrbitOracle(const std::string &file)
    {
        const auto record = OracleDirectory("FS_REFERENCE_RECORD");
        const auto compare = OracleDirectory("FS_REFERENCE_COMPARE");
        ASSERT_TRUE(record.empty() || compare.empty());
        if (!record.empty()) {
            std::filesystem::create_directories(record);
            ASSERT_TRUE(!std::filesystem::exists(record / file));
            m_Record.open(record / file, std::ios::binary);
            ASSERT_TRUE(m_Record.good());
        } else if (!compare.empty()) {
            m_Compare.open(compare / file, std::ios::binary);
            ASSERT_TRUE(m_Compare.good());
        }
    }

    template <class T>
    void
    Field(const T &value)
    {
        static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_array_v<T>);
        const auto *bytes = reinterpret_cast<const char *>(&value);
        if (m_Record.is_open()) {
            m_Record.write(bytes, sizeof(value));
            ASSERT_TRUE(m_Record.good());
        } else if (m_Compare.is_open()) {
            std::vector<char> expected(sizeof(value));
            m_Compare.read(expected.data(), expected.size());
            ASSERT_TRUE(m_Compare.good());
            ASSERT_TRUE(std::equal(expected.begin(), expected.end(), bytes));
        }
    }

    template <class T>
    void
    Hdr(const T &value)
    {
        Field(value.getExp());
        Field(value.getMantissa());
    }

    void
    Finish()
    {
        if (m_Record.is_open()) {
            m_Record.close();
            ASSERT_TRUE(m_Record.good());
        }
        if (m_Compare.is_open()) {
            ASSERT_EQ(m_Compare.peek(), std::char_traits<char>::eof());
            ASSERT_TRUE(m_Compare.eof());
        }
    }
};

template <class P>
void
CompareOrbit(uint32_t active, uint64_t limit)
{
    using Workspace = HpSharkReferenceWorkspace<P>;
    OrbitOracle oracle(std::string(P::EnableNewtonRaphson ? "nr-" : "render-") + std::to_string(active) +
                       "-" + std::to_string(limit) + ".bin");
    oracle.Field(P::GlobalNumUint32);
    oracle.Field(active);
    oracle.Field(limit);
    const HpShark::LaunchParams launch{65, 256};
    struct Coordinate {
        mpf_t Value;
        explicit Coordinate(uint32_t limbs) { mpf_init2(Value, limbs * 32u); }
        ~Coordinate() { mpf_clear(Value); }
        Coordinate(const Coordinate &) = delete;
        Coordinate &operator=(const Coordinate &) = delete;
    };
    Coordinate x(active), y(active);
    ASSERT_EQ(mpf_set_str(x.Value,
                          "-0."
                          "54820574807047570845821256754673302937669927462288245382444483459499599968089"
                          "529129972505947379718",
                          10),
              0);
    ASSERT_EQ(mpf_set_str(y.Value,
                          "-0."
                          "57757083890360384280510898220185055867555172845825531715837895289573690983215"
                          "542361901805676878083",
                          10),
              0);
    auto real = std::make_unique<HpSharkFloat<P>>();
    auto imag = std::make_unique<HpSharkFloat<P>>();
    real->MpfToHpGpu(x.Value, InjectNoiseInLowOrder::Disable);
    imag->MpfToHpGpu(y.Value, InjectNoiseInLowOrder::Disable);
    auto tables = HpShark::PrepareHpSharkReferenceTables<P>(
        launch, *real, *imag, active, Workspace::MinFusedStages, Workspace::MinFusedStages + 3u);
    // View 5 radius 4.014441478963416e-45 in normalized HDR32.
    const typename P::Float radius{-148, 1.4324005845884091f};
    HpShark::GpuOrbitSession<P> base(launch, radius, *real, *imag, *tables, nullptr);
    HpShark::GpuOrbitSession<P> fast(launch, radius, *real, *imag, *tables, nullptr);
    auto &a = base.GetResults();
    auto &b = fast.GetResults();
    if constexpr (P::EnableNewtonRaphson) {
        // A fresh NR solve starts at zero, not the first rendered sample.
        for (auto *state : {&a, &b}) {
            state->ZReal = HpSharkFloat<P>{};
            state->ZImag = HpSharkFloat<P>{};
            ASSERT_EQ(cudaMemcpy(state->DeviceResults, state, sizeof(*state), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
    }
    const auto same = [&](const auto &lhs, const auto &rhs) {
        oracle.Field(lhs.Exponent);
        oracle.Field(lhs.GetNegative());
        oracle.Field(lhs.Digits);
        ASSERT_EQ(lhs.Exponent, rhs.Exponent);
        ASSERT_EQ(lhs.GetNegative(), rhs.GetNegative());
        ASSERT_TRUE(std::equal(std::begin(lhs.Digits), std::end(lhs.Digits), std::begin(rhs.Digits)));
    };
    uint64_t done = 0;
    while (done < limit) {
        // Include single-step and odd-length boundaries before full chunks.
        const uint64_t n = std::min<uint64_t>(limit - done, done == 0 ? 1 : (done == 1 ? 7 : 1024));
        base.InvokeChunk(n);
        if constexpr (P::EnableNewtonRaphson)
            fast.InvokeChunk(n);
        else
            fast.InvokeRenderChunk(n);
        oracle.Field(a.PeriodicityStatus);
        oracle.Field(a.OutputIterCount);
        ASSERT_TRUE(a.PeriodicityStatus == b.PeriodicityStatus);
        ASSERT_TRUE(a.PeriodicityStatus != PeriodicityResult::Unknown);
        ASSERT_EQ(a.OutputIterCount, b.OutputIterCount);
        ASSERT_TRUE(a.OutputIterCount > 0 && a.OutputIterCount <= n);
        if constexpr (!P::EnableNewtonRaphson) {
            // The renderer does not request operands. Inspect them separately
            // here so the selective transfer is exercised on every boundary.
            ASSERT_EQ(
                cudaMemcpy(&b.ZReal, &b.DeviceResults->ZReal, sizeof(b.ZReal), cudaMemcpyDeviceToHost),
                cudaSuccess);
            ASSERT_EQ(
                cudaMemcpy(&b.ZImag, &b.DeviceResults->ZImag, sizeof(b.ZImag), cudaMemcpyDeviceToHost),
                cudaSuccess);
        }
        same(a.ZReal, b.ZReal);
        same(a.ZImag, b.ZImag);
        if constexpr (P::EnableNewtonRaphson) {
            oracle.Hdr(a.D2Real);
            oracle.Hdr(a.D2Imag);
            same(a.DzdcReal, b.DzdcReal);
            same(a.DzdcImag, b.DzdcImag);
            ASSERT_TRUE(FractalShark::LAv3::SameFinite(a.D2Real, b.D2Real));
            ASSERT_TRUE(FractalShark::LAv3::SameFinite(a.D2Imag, b.D2Imag));
        } else {
            oracle.Hdr(a.DzdcX);
            oracle.Hdr(a.DzdcY);
            ASSERT_TRUE(FractalShark::LAv3::SameFinite(a.DzdcX, b.DzdcX));
            ASSERT_TRUE(FractalShark::LAv3::SameFinite(a.DzdcY, b.DzdcY));
            for (uint64_t i = 0; i < a.OutputIterCount; ++i) {
                oracle.Hdr(a.OutputIters[i].x);
                oracle.Hdr(a.OutputIters[i].y);
                ASSERT_TRUE(FractalShark::LAv3::SameFinite(a.OutputIters[i].x, b.OutputIters[i].x));
                ASSERT_TRUE(FractalShark::LAv3::SameFinite(a.OutputIters[i].y, b.OutputIters[i].y));
            }
        }
        done += a.OutputIterCount;
        if (a.PeriodicityStatus != PeriodicityResult::Continue)
            break;
    }
    ASSERT_EQ(done, limit);
    oracle.Finish();
}
} // namespace

TEST(CudaReference_ExactSchedules)
{
    CompareOrbit<SharkParams1>(129, 16045);
    CompareOrbit<SharkParamsNR1>(129, 16045);
    CompareOrbit<SharkParams2>(512, 1061);
    CompareOrbit<SharkParamsNR2>(512, 1061);
    CompareOrbit<SharkParams7>(10000, 1000);
    CompareOrbit<SharkParamsNR7>(10000, 1000);
    CompareOrbit<SharkParams7>(10000, 16045);
    CompareOrbit<SharkParamsNR7>(10000, 16045);
}

namespace LAStudy {
namespace {
// Each block contains eight complete 16x2 physical warps. Two disjoint
// 4x4 stratified viewport panels precede eight center stress warps.
constexpr unsigned WarpCount = 40;
constexpr unsigned Threads = 256;
constexpr unsigned Lanes = WarpCount * 32;
constexpr unsigned Trials = 15;

struct Event {
    cudaEvent_t Handle{};
    Event() { ASSERT_EQ(cudaEventCreate(&Handle), cudaSuccess); }
    ~Event() { cudaEventDestroy(Handle); }
};

struct LaneResult {
    unsigned X, Y, AfterTransform, AfterTraversal, Count, Cursor;
    bool operator==(const LaneResult &) const = default;
};

template <class Policy, class T, class M>
__global__ void
SamplePanel(GPUPerturbSingleResults<uint32_t, T, PerturbExtras::Disable> orbit,
            GPU_LAReference<uint32_t, T, M> reference,
            T dx,
            T dy,
            T centerX,
            T centerY,
            unsigned width,
            unsigned height,
            unsigned limit,
            LaneResult *results)
{
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned warp = index / 32;
    // Alternate quarter-cell positions between training and holdout.
    const unsigned cell = warp % 16;
    const unsigned u = cell % 4;
    const unsigned v = cell / 4;
    const unsigned col = warp < 32 ? (4 * u + 1 + 2 * ((u + warp / 16) % 2)) * (width / 16) / 16
                                   : width / 32 + (warp % 4) - 2;
    const unsigned band = warp < 32 ? (4 * v + 1 + 2 * ((v + warp / 16) % 2)) * (height / 2) / 16
                                    : height / 4 + ((warp - 32) / 4) - 1;
    const unsigned x = col * 16 + index % 16;
    const unsigned y = band * 2 + (index / 16) % 2;
    using Complex = typename GPU_LAInfoDeep<uint32_t, T, M>::HDRFloatComplex;
    const T ox = dx * T(static_cast<int>(x)) - centerX;
    const T oy = -dy * T(static_cast<int>(y)) - centerY;
    const Complex dc{ox, oy};
    Complex delta{T{0}, T{0}};
    unsigned count = 0, cursor = 0;
    FractalShark::LAv3::Table<GPU_LAReference<uint32_t, T, M>> table{reference};
    if constexpr (!std::is_floating_point_v<M>) {
        reference.InitializePixel(limit, dc, count, delta);
    } else if constexpr (!Policy::DetectReset) {
        FractalShark::LAv3::AtCycle<unsigned, Complex> cycle{};
        reference.InitializeObserved(limit, dc, count, delta, cycle);
    }
    const auto initial = count;
    FractalShark::LAv3::Traverse<Policy>(table, limit, dc, count, cursor, delta);
    const auto traversed = count;
    T a = delta.getRe(), b = delta.getIm();
    FractalShark::LAv3::ScalarTail<Policy>(orbit, limit, ox, oy, count, cursor, a, b);
    results[index] = {x, y, initial, traversed, count, cursor};
}
} // namespace

template <class T, class M>
void
Measure(const Panel<T, M> &panel, const std::filesystem::path &output)
{
    TestStream stream;
    const auto queue = stream.m_Stream;
    GPU_LAReference<uint32_t, T, M> reference{panel.Table, queue};
    GPUPerturbSingleResults<uint32_t, T, PerturbExtras::Disable> orbit{
        panel.Size, panel.Size, panel.Period, panel.Cx, panel.Cy, panel.Points, queue};
    ASSERT_EQ(reference.CheckValid(), static_cast<uint32_t>(cudaSuccess));
    ASSERT_EQ(orbit.CheckValid(), static_cast<uint32_t>(cudaSuccess));
    TestDeviceBuffer<std::array<LaneResult, Lanes>> buffer;
    auto *results = reinterpret_cast<LaneResult *>(buffer.m_Data);
    Event start, stop;
    std::ofstream out(output);
    ASSERT_TRUE(out.good());
    out << "panel " << panel.Width << ' ' << panel.Height << ' ' << panel.Limit << ' '
        << reference.HasUsableAT() << ' ' << reference.isValid << ' ' << panel.Size << '\n';
    std::vector<LaneResult> baseline;
    std::vector<LaneResult> observed(Lanes);
    unsigned batch = 1;
    // The event interval contains kernel launches alone. Copy diagnostics
    // afterwards, and compare actual per-lane results on every timing trial.
    const auto run = [&]<class Policy>(const char *name, unsigned trial) {
        const auto launch = [&] {
            SamplePanel<Policy><<<Lanes / Threads, Threads, 0, queue>>>(orbit,
                                                                        reference,
                                                                        panel.Dx,
                                                                        panel.Dy,
                                                                        panel.CenterX,
                                                                        panel.CenterY,
                                                                        panel.Width,
                                                                        panel.Height,
                                                                        panel.Limit,
                                                                        results);
        };
        if (!trial)
            launch();
        ASSERT_EQ(cudaEventRecord(start.Handle, queue), cudaSuccess);
        for (unsigned k = 0; k < batch; ++k)
            launch();
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(stop.Handle, queue), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                observed.data(), results, sizeof(LaneResult) * Lanes, cudaMemcpyDeviceToHost, queue),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(queue), cudaSuccess);
        float elapsed{};
        ASSERT_EQ(cudaEventElapsedTime(&elapsed, start.Handle, stop.Handle), cudaSuccess);
        if (baseline.empty()) {
            baseline = observed;
            for (const auto &lane : baseline)
                out << "lane " << lane.X << ' ' << lane.Y << ' ' << lane.AfterTransform << ' '
                    << lane.AfterTraversal << ' ' << lane.Count << ' ' << lane.Cursor << '\n';
            if (elapsed < 0.1f)
                batch = 32;
            else if (elapsed < 1.0f)
                batch = 4;
        }
        ASSERT_TRUE(observed == baseline);
        if (trial)
            out << "time " << trial << ' ' << name << ' ' << batch << ' '
                << static_cast<uint64_t>(elapsed * 1e6 / batch + 0.5) << '\n';
    };
    std::vector<int> order{0, 1, 2, 3};
    if (reference.isValid && !reference.HasUsableAT()) {
        order.push_back(4);
        order.push_back(5);
    }
    // 2x32 has no bitwise cycle key or mantissa screen. Only instantiate
    // the actual 2x32 policy, and compare its lane file to the other formats.
    if constexpr (!std::is_floating_point_v<M>)
        order.resize(1);
    std::mt19937 rng(16045);
    for (unsigned trial = 0; trial <= Trials; ++trial) {
        if (trial)
            std::shuffle(order.begin(), order.end(), rng);
        for (int policy : order) {
            if constexpr (!std::is_floating_point_v<M>) {
                run.template operator()<FractalShark::LAv3::ClassicPolicy>("classic", trial);
            } else
                switch (policy) {
                    case 0:
                        run.template operator()<FractalShark::LAv3::ClassicPolicy>("classic", trial);
                        break;
                    case 1:
                        run.template operator()<FractalShark::LAv3::UnscreenedTailPolicy>("plain",
                                                                                          trial);
                        break;
                    case 2:
                        run.template operator()<FractalShark::LAv3::CarryReferencePolicy>("carry",
                                                                                          trial);
                        break;
                    case 3:
                        run.template operator()<FractalShark::LAv3::ScreenTraversalPolicy>("screen",
                                                                                           trial);
                        break;
                    case 4:
                        run.template operator()<FractalShark::LAv3::ResetCyclePolicy>("reset", trial);
                        break;
                    case 5:
                        run.template operator()<FractalShark::LAv3::ResetCarryPolicy>("both", trial);
                        break;
                }
        }
        out.flush();
        ASSERT_TRUE(out.good());
    }
}
template void Measure(const Panel<HDRFloat<float>, float> &, const std::filesystem::path &);
template void Measure(const Panel<HDRFloat<double>, double> &, const std::filesystem::path &);
template void Measure(const Panel<HDRFloat<CudaDblflt<dblflt>>, CudaDblflt<dblflt>> &,
                      const std::filesystem::path &);
} // namespace LAStudy

namespace {
// Isolated dependent chains. Timings include one common global write and
// the loop control. Keep the chain intact and report a control run rather
// than treating throughput or PC sample counts as a latency measurement.
enum class Probe { Control, Modular, Extend, Dot, Packed, Multiply, Publish, Sync };
constexpr unsigned ProbeThreads = 256;
constexpr unsigned ProbeBlocks = 65;
constexpr unsigned ProbeSteps = 256;

struct ProbeInput {
    unsigned *Words;
    unsigned Seed;
};
template <Probe Op>
__global__ void
ProbeKernel(ProbeInput input)
{
    const auto grid = cooperative_groups::this_grid();
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = input.Seed + lane;
    unsigned y = x | 1u;
    // These are the two 31-bit transform primes of Products.crt_exact.
    constexpr unsigned P = 2013265921u;
    constexpr unsigned Q = 1811939329u;
    auto a = CudaDblflt<dblflt>{1.0f, static_cast<float>(lane) * 0x1p-40f};
    const auto b = CudaDblflt<dblflt>{1.0f, 0x1p-26f};
#pragma unroll 1
    for (unsigned i = 0; i < ProbeSteps; ++i) {
        x = (x ^ (x >> 13)) + y;
        if constexpr (Op == Probe::Modular)
            x = static_cast<unsigned>((static_cast<uint64_t>(x) * y) % P);
        if constexpr (Op == Probe::Extend) {
            // A single mixed-radix conversion term, including reduction.
            const unsigned residue = x % P;
            y = static_cast<unsigned>((static_cast<uint64_t>(residue) * y + i) % Q);
        }
        if constexpr (Op == Probe::Dot)
            x = __dp4a(x, y, x);
        if constexpr (Op == Probe::Packed)
            a *= b;
        if constexpr (Op == Probe::Multiply)
            x = __umulhi(x, y) + x * y;
        if constexpr (Op == Probe::Publish || Op == Probe::Sync) {
            if constexpr (Op == Probe::Publish)
                input.Words[lane] = x;
            grid.sync();
            if constexpr (Op == Probe::Publish)
                x ^= input.Words[(lane + ProbeThreads) % grid.size()];
            // Retire all readers before the next overwrite.
            grid.sync();
        }
    }
    input.Words[lane] = x ^ y ^ __float_as_uint(a.d.head) ^ __float_as_uint(a.d.tail);
}

template <Probe Op>
void
TimeProbe(cudaStream_t stream, ProbeInput input, std::ofstream &out, const char *label)
{
    LAStudy::Event start, stop;
    int resident{};
    ASSERT_EQ(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, ProbeKernel<Op>, ProbeThreads, 0),
              cudaSuccess);
    int device{}, sms{};
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), cudaSuccess);
    ASSERT_TRUE(resident * sms >= static_cast<int>(ProbeBlocks));
    void *arg = &input;
    for (unsigned trial = 0; trial <= LAStudy::Trials; ++trial) {
        input.Seed = 0x315791u + trial;
        ASSERT_EQ(cudaEventRecord(start.Handle, stream), cudaSuccess);
        ASSERT_EQ(cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(ProbeKernel<Op>),
                                              dim3(ProbeBlocks),
                                              dim3(ProbeThreads),
                                              &arg,
                                              0,
                                              stream),
                  cudaSuccess);
        ASSERT_EQ(cudaEventRecord(stop.Handle, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop.Handle), cudaSuccess);
        float elapsed{};
        ASSERT_EQ(cudaEventElapsedTime(&elapsed, start.Handle, stop.Handle), cudaSuccess);
        if (trial)
            out << label << ' ' << trial << ' ' << ProbeSteps << ' ' << resident << ' '
                << static_cast<uint64_t>(elapsed * 1e6 + 0.5) << '\n';
    }
}
} // namespace

TEST(CudaReference_CostProbes)
{
    auto dir = OracleDirectory("FS_PROBE_DIR");
    if (dir.empty())
        return;
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / "probes.txt");
    TestStream stream;
    TestDeviceBuffer<std::array<unsigned, ProbeBlocks * ProbeThreads>> arena;
    const ProbeInput input{reinterpret_cast<unsigned *>(arena.m_Data), 0};
    TimeProbe<Probe::Control>(stream.m_Stream, input, out, "control");
    TimeProbe<Probe::Modular>(stream.m_Stream, input, out, "mod");
    TimeProbe<Probe::Extend>(stream.m_Stream, input, out, "extend");
    TimeProbe<Probe::Dot>(stream.m_Stream, input, out, "dp4a");
    TimeProbe<Probe::Packed>(stream.m_Stream, input, out, "dblflt");
    TimeProbe<Probe::Multiply>(stream.m_Stream, input, out, "mul");
    TimeProbe<Probe::Sync>(stream.m_Stream, input, out, "sync");
    TimeProbe<Probe::Publish>(stream.m_Stream, input, out, "publish");
    out.flush();
    ASSERT_TRUE(out.good());
}
