#include "stdafx.h"

#include <cuda_runtime.h>

#include "../FractalSharkGpuLib/LAv3Step.h"
#include "GPU_LAReference.h"
#include "GPU_ReferenceIter.h"
#include "LAReference.h"
#include "PerturbationResultsHelpers.h"
#include "QuadraticStudy.h"
#include "TestFramework.h"

// Perturb.cuh consumes the orbit descriptor and type traits above.
#include "../FractalSharkGpuLib/Perturb.cuh"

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
        FractalShark::LAv3::ScalarTail<false>(orbit, limit, dcX, dcY, a, i, x, y);
        FractalShark::LAv3::ScalarTail<true>(orbit, limit, dcX, dcY, b, j, u, v);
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
