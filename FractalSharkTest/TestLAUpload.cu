#include "stdafx.h"

#include <cuda_runtime.h>

#include "GPU_LAReference.h"
#include "LAReference.h"
#include "TestFramework.h"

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
