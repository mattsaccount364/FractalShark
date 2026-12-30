#include "stdafx.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "../FractalSharkGpuLib/GPU_LAv3Reference.h"
#include "../FractalSharkGpuLib/LAv3Step.h"
#include "GPU_LAReference.h"
#include "GPU_ReferenceIter.h"
#include "KernelInvoke.h"
#include "KernelInvokeFeatureFinder.h"
#include "KernelInvokeReferenceSetup.h"
#include "LAReference.h"
#include "LAStudy.h"
#include "PerturbationResultsHelpers.h"
#include "QuadraticStudy.h"
#include "RefOrbitStorageTrace.h"
#include "TestFramework.h"

// Perturb.cuh consumes the orbit descriptor and type traits above.
#include "../FractalSharkGpuLib/Perturb.cuh"
#include "../FractalSharkGpuLib/RefOrbitGpuBlocks.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace FractalShark::Tests {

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
    explicit TestDeviceBuffer(size_t count)
    {
        ASSERT_EQ(cudaMalloc(&m_Data, count * sizeof(T)), cudaSuccess);
    }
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

TEST(CudaLAUpload_RejectsInvalidOrbit)
{
    TestStream stream;
    const GPUReferenceIter<double, PerturbExtras::Disable> sample{1.0, -1.0};
    const auto status = [&](uint64_t stored,
                            uint64_t length,
                            const GPUReferenceIter<double, PerturbExtras::Disable> *data) {
        const GPUPerturbSingleResults<uint64_t, double, PerturbExtras::Disable> device{
            stored, length, 0, 0.0, 0.0, data, stream.m_Stream};
        return device.CheckValid();
    };
    ASSERT_EQ(status(1, 1, nullptr), cudaErrorInvalidValue);
    ASSERT_EQ(status(0, 1, &sample), cudaErrorInvalidValue);
    ASSERT_EQ(status(1, 0, &sample), cudaErrorInvalidValue);
    ASSERT_EQ(status(UINT64_MAX, UINT64_MAX, &sample), cudaErrorInvalidValue);
    // A rejected descriptor must leave the stream usable.
    ASSERT_EQ(status(1, 1, &sample), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.m_Stream), cudaSuccess);
}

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
    // The first three iterations at this parameter are exact dyadics in
    // either format. Compare every compressed start and successor against
    // an independent recurrence, including a gap after the last allocation.
    if constexpr (Extras == PerturbExtras::SimpleCompression) {
        for (I start = 0; start < orbit.GetCountOrbitEntries(); ++start) {
            typename GPUPerturbSingleResults<I, T, Extras>::SeqWorkspace cursor{orbit, start};
            T x{}, y{};
            for (I i = 0; i < orbit.GetCountOrbitEntries(); ++i) {
                if (i >= start) {
                    T rx{}, ry{};
                    orbit.GetIterRandom(i, rx, ry);
                    ok = ok && cursor.Index == i && cursor.zx.getExp() == x.getExp() &&
                         cursor.zx.getMantissa() == x.getMantissa() &&
                         cursor.zy.getExp() == y.getExp() &&
                         cursor.zy.getMantissa() == y.getMantissa() && rx.getExp() == x.getExp() &&
                         rx.getMantissa() == x.getMantissa() && ry.getExp() == y.getExp() &&
                         ry.getMantissa() == y.getMantissa();
                    if (i + 1 < orbit.GetCountOrbitEntries())
                        orbit.GetIterSeq(cursor);
                }
                const T oldX = x;
                x = x * x - y * y + zx;
                HdrReduce(x);
                y = T{2} * oldX * y + zy;
                HdrReduce(y);
            }
        }
    }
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
CheckScalarDevice(I lastStored)
{
    using T = HDRFloat<M>;
    // c = 1/4+i/8. Allocate only actual waypoints, with no sentinel.
    const T cx{0.25f}, cy{0.125f};
    std::vector<GPUReferenceIter<T, Extras>> points;
    T x{}, y{};
    constexpr I last = 3;
    for (I k = 0; k <= last; ++k) {
        if constexpr (Extras == PerturbExtras::Disable)
            points.emplace_back(x, y);
        else if (k == 0 || k == lastStored)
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

// Compare actual stored fields, including both halves of a double-float.
// Comparing reconstructed numeric values would hide a changed exponent,
// a signed zero or an incorrect subnormal tail.
struct SampleWords {
    uint64_t X{}, Y{};
    int32_t Ex{}, Ey{};
    bool operator==(const SampleWords &) const = default;
};

template <class T>
CUDA_CRAP uint64_t
ComponentBits(const T &value, int32_t &exponent)
{
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
        return RefOrbitWordBits(value);
    } else if constexpr (std::is_same_v<T, CudaDblflt<MattDblflt>>) {
#if defined(__CUDA_ARCH__)
        return __float_as_uint(value.d.head) |
               (static_cast<uint64_t>(__float_as_uint(value.d.tail)) << 32);
#else
        return std::bit_cast<uint32_t>(value.d.head) |
               (static_cast<uint64_t>(std::bit_cast<uint32_t>(value.d.tail)) << 32);
#endif
    } else {
        exponent = value.getExp();
        int32_t ignored{};
        return ComponentBits(value.getMantissa(), ignored);
    }
}

template <class T>
CUDA_CRAP SampleWords
CaptureFields(const T &x, const T &y)
{
    SampleWords words{};
    words.X = ComponentBits(x, words.Ex);
    words.Y = ComponentBits(y, words.Ey);
    return words;
}

template <class I, class T, class Path>
__global__ void
ReadOrbitBlockSamples(RefOrbitGpuBlockReader<I, T, Path> reader,
                      SampleWords *random,
                      SampleWords *sequential)
{
    const auto lane = static_cast<I>(blockIdx.x * blockDim.x + threadIdx.x);
    const auto count = reader.GetCountOrbitEntries();
    if (lane >= count)
        return;
    const I index = count - 1 - lane;
    T x{}, y{};
    reader.GetIterRandom(index, x, y);
    random[index] = CaptureFields(x, y);
    // Start off block boundaries and step through block and span changes.
    constexpr I length = 133;
    const I first = lane * length;
    if (first >= count)
        return;
    typename RefOrbitGpuBlockReader<I, T, Path>::SeqWorkspace workspace{reader, first};
    for (I i = first; i < first + length && i < count; ++i) {
        if (i != first)
            reader.GetIterSeq(workspace);
        sequential[i] = CaptureFields(workspace.zx, workspace.zy);
    }
}

template <class I, class T>
void
CheckOrbitBlocksDevice(const RefOrbitBlockView &view, const std::vector<RefOrbitSampleWords> &samples)
{
    constexpr bool extended = !std::is_same_v<T, double> && !std::is_same_v<T, float> &&
                              !std::is_same_v<T, CudaDblflt<MattDblflt>>;
    std::vector<SampleWords> expected;
    for (const auto &sample : samples) {
        if constexpr (std::is_same_v<T, HDRFloat<float>>) {
            const T x{sample.Ex, RestoreRefOrbitFloat(sample.X)};
            const T y{sample.Ey, RestoreRefOrbitFloat(sample.Y)};
            expected.push_back(CaptureFields(x, y));
        } else if constexpr (extended) {
            const T x{HDRFloat<double>{sample.Ex, sample.X}};
            const T y{HDRFloat<double>{sample.Ey, sample.Y}};
            expected.push_back(CaptureFields(x, y));
        } else {
            // Match the host conversion used by CopyFullOrbitVector.
            expected.push_back(CaptureFields(static_cast<T>(sample.X), static_cast<T>(sample.Y)));
        }
    }
    TestStream stream;
    // Force the same device -> packed -> page-locked retry paths as
    // allocation failures, with small streams and no memory pressure.
    using Entry = GPUReferenceIter<T, PerturbExtras::Disable>;
    const bool smallerPacked = view.Bytes() < view.PreferredUploadBytes(sizeof(Entry));
    const auto check = [&](size_t deviceBytes, bool direct, bool host) {
        RefOrbitGpuBlockUpload upload{stream.m_Stream};
        ASSERT_EQ(upload.Initialize<T>(view, 0, deviceBytes), cudaSuccess);
        ASSERT_TRUE(upload.Direct() == direct);
        ASSERT_TRUE(upload.OnHost() == host);
        ASSERT_EQ(upload.StorageBytes(!host), 0u);
        ASSERT_EQ(upload.StorageBytes(host),
                  direct ? view.PreferredUploadBytes(sizeof(Entry)) : view.Bytes());
        const auto count = expected.size();
        TestDeviceBuffer<SampleWords> jumps(count), runs(count);
        upload.Dispatch<I, T>([&](const auto &reader) {
            ReadOrbitBlockSamples<<<static_cast<unsigned>((count + 63) / 64), 64, 0, stream.m_Stream>>>(
                reader, jumps.m_Data, runs.m_Data);
        });
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        std::vector<SampleWords> actual(count);
        for (const auto *source : {jumps.m_Data, runs.m_Data}) {
            ASSERT_EQ(cudaMemcpyAsync(actual.data(),
                                      source,
                                      count * sizeof(SampleWords),
                                      cudaMemcpyDeviceToHost,
                                      stream.m_Stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream.m_Stream), cudaSuccess);
            for (size_t i = 0; i < count; ++i) {
                if (actual[i] != expected[i])
                    TestFramework::Fail(
                        __FILE__, __LINE__, "Incorrect lossless sample " + std::to_string(i));
            }
        }
    };
    check(SIZE_MAX, view.PrefersDirect(), false);
    if (smallerPacked)
        check(view.Bytes(), false, false);
    check(0, view.PrefersDirect() && !smallerPacked, true);
}

} // namespace

void
LAStudy::CheckOrbitBlockWords(const RefOrbitBlockView &view,
                              const std::vector<RefOrbitSampleWords> &samples)
{
    if (view.Single) {
        if (view.Extended)
            CheckOrbitBlocksDevice<uint64_t, HDRFloat<float>>(view, samples);
        else
            CheckOrbitBlocksDevice<uint32_t, float>(view, samples);
    } else if (view.Extended) {
        CheckOrbitBlocksDevice<uint64_t, HDRFloat<double>>(view, samples);
        CheckOrbitBlocksDevice<uint64_t, HDRFloat<CudaDblflt<MattDblflt>>>(view, samples);
    } else {
        CheckOrbitBlocksDevice<uint32_t, double>(view, samples);
        CheckOrbitBlocksDevice<uint32_t, CudaDblflt<MattDblflt>>(view, samples);
    }
}

namespace {

// Emit a transcript of the same LA handoff on both representations. Only
// the top-left sample needs an event buffer. The native render supplies
// the complete raster separately. One event can be committed per iteration,
// plus one aggregate transform and one scalar-tail record.
template <class I, class T, class M> struct TraceJumps {
    const GPU_LAReference<I, T, M> &source;
    RefOrbitStorageTrace::Event *Events;
    I *Size;
    mutable I Current{}, Pending{};

    __device__ const auto &
    Row(I stage, I slot) const
    {
        return source.GetRow(source.getLAIndex(stage) + slot);
    }

    __device__ I
    Fallback(I stage, I slot, I denseNext) const
    {
        return source.NextAt(source.getLAIndex(stage) + slot, denseNext);
    }

    __device__ void
    Attempt(I, I slot) const
    {
        Pending = slot;
    }

    __device__ void
    Accepted(I stage, bool) const
    {
        const auto length = Row(stage, Pending).GetLAi().StepLength;
        Events[(*Size)++] = {RefOrbitStorageTrace::Kind::Jump, Current, length, stage, Pending};
        Current += length;
    }

    template <class Complex>
    __device__ void
    LaJump(I stage, I slot, I begin, I length, const Complex &) const
    {
        Events[(*Size)++] = {RefOrbitStorageTrace::Kind::Jump, begin, length, stage, slot};
    }
};

template <class I, class T, class M>
__global__ void
TraceRows(const GPU_LAReference<I, T, M> *table,
          I count,
          GPU_LAInfoDeep<I, T, M> *rows,
          LAStageInfo<I, T> *stages)
{
    const auto index = static_cast<I>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count)
        return;
    // Check descriptor conversion on the device as well as payload and link
    // reads. Every stage owns at least one logical row and a terminal row.
    if (index < table->GetLAStageCount())
        stages[index] = table->GetStage(index);
    // Use the very same two reads as the CUDA admission and fallback paths.
    rows[index] = table->GetRow(index);
    rows[index].LAi.NextStageLAIndex = table->NextAt(index, rows[index].LAi.NextStageLAIndex);
}

template <class Orbit, class I, class T, class M>
__global__ void
TraceAccess(Orbit orbit,
            const GPU_LAReference<I, T, M> *table,
            bool third,
            T centerX,
            T centerY,
            I limit,
            RefOrbitStorageTrace::Point *samples,
            RefOrbitStorageTrace::Point *sequential,
            RefOrbitStorageTrace::Event *events,
            I *size)
{
    const auto index = static_cast<I>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= orbit.GetCountOrbitEntries())
        return;
    T x{}, y{};
    orbit.GetIterRandom(index, x, y);
    const auto sample = CaptureFields(x, y);
    samples[index] = {sample.X, sample.Y, sample.Ex, sample.Ey};

    // Cross at least one maximum-size block boundary in a full run. Start
    // subsequent cursors off the block grid, as after a real LA jump.
    constexpr I run = 133;
    const I count = orbit.GetCountOrbitEntries();
    if (index <= (count - 1) / run) {
        const I start = index * run;
        typename Orbit::SeqWorkspace cursor{orbit, start};
        for (I offset = 0; offset < run && offset < count - start; ++offset) {
            if (offset)
                orbit.GetIterSeq(cursor);
            const auto next = CaptureFields(cursor.zx, cursor.zy);
            sequential[start + offset] = {next.X, next.Y, next.Ex, next.Ey};
        }
    }
    if (index)
        return;

    using Complex = typename GPU_LAInfoDeep<I, T, M>::HDRFloatComplex;
    const T ox = T{0} - centerX;
    const T oy = T{0} - centerY;
    const Complex dc{ox, oy};
    Complex delta{T{0}, T{0}};
    I n{}, cursor{};
    table->InitializePixel(limit, dc, n, delta);
    *size = 0;
    if (n)
        events[(*size)++] = {RefOrbitStorageTrace::Kind::Transform, 0, n, 0, 0};
    TraceJumps<I, T, M> probe{*table, events, size, n};
    if (third) {
        FractalShark::LAv3::Traverse<FractalShark::LAv3::ClassicPolicy>(
            probe, limit, dc, n, cursor, delta);
    } else {
        n = 0;
        delta = Complex{T{0}, T{0}};
        Complex z{};
        const auto read = [&](I i) {
            T real{}, imaginary{};
            orbit.GetIterRandom(i, real, imaginary);
            return Complex{real, imaginary};
        };
        FractalShark::LA::AdvancePixel(*table,
                                       limit,
                                       dc,
                                       orbit.GetCountOrbitEntries() - 1,
                                       orbit.GetPeriodMaybeZero(),
                                       read,
                                       n,
                                       cursor,
                                       delta,
                                       z,
                                       probe);
    }
    const auto begin = n;
    const auto start = cursor;
    T dx = delta.getRe();
    T dy = delta.getIm();
    // Use the unscreened scalar path so the probe executes all bailout tests,
    // including those an optimized LA v3 kernel can prove unnecessary.
    FractalShark::LAv3::ScalarTail<FractalShark::LAv3::UnscreenedTailPolicy>(
        orbit, limit, ox, oy, n, cursor, dx, dy);
    events[(*size)++] = {RefOrbitStorageTrace::Kind::Tail, begin, n - begin, 0, start};
}

} // namespace

template <class I, class Source, class Target, class Mantissa, PerturbExtras Extras>
void
RefOrbitStorageTrace::ReadDevice(const DeviceInput<I, Source, Extras> &result,
                                 bool third,
                                 Target centerX,
                                 Target centerY,
                                 I limit,
                                 Readback &output)
{
    using Table = GPU_LAReference<I, Target, Mantissa>;
    using Row = GPU_LAInfoDeep<I, Target, Mantissa>;
    TestStream stream;
    const auto *source = &result.Table;
    const auto count = result.Count;
    const auto logical = static_cast<I>(source->LogicalRows());
    Table table{*source, stream.m_Stream};
    ASSERT_EQ(table.CheckValid(), static_cast<uint32_t>(cudaSuccess));
    TestDeviceBuffer<Table> descriptor;
    ASSERT_EQ(cudaMemcpyAsync(
                  descriptor.m_Data, &table, sizeof(table), cudaMemcpyHostToDevice, stream.m_Stream),
              cudaSuccess);
    TestDeviceBuffer<Row> deviceRows(logical);
    const auto levels = table.GetLAStageCount();
    ASSERT_TRUE(levels && levels <= logical);
    TestDeviceBuffer<LAStageInfo<I, Target>> deviceStages(levels);
    constexpr unsigned threads = 128;
    TraceRows<<<static_cast<unsigned>((logical + threads - 1) / threads), threads, 0, stream.m_Stream>>>(
        descriptor.m_Data, logical, deviceRows.m_Data, deviceStages.m_Data);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    std::vector<LAStageInfo<I, Target>> stages(levels);
    ASSERT_EQ(cudaMemcpyAsync(stages.data(),
                              deviceStages.m_Data,
                              sizeof(LAStageInfo<I, Target>) * levels,
                              cudaMemcpyDeviceToHost,
                              stream.m_Stream),
              cudaSuccess);
    std::vector<Row> rows(logical);
    ASSERT_EQ(cudaMemcpyAsync(rows.data(),
                              deviceRows.m_Data,
                              sizeof(Row) * logical,
                              cudaMemcpyDeviceToHost,
                              stream.m_Stream),
              cudaSuccess);
    TestDeviceBuffer<Point> points(count), runs(count);
    std::vector<Point> sequential(count);
    TestDeviceBuffer<Event> events(limit + 2);
    TestDeviceBuffer<I> eventCount;
    output.Samples.resize(count);
    const auto launch = [&](const auto &reader) {
        TraceAccess<<<static_cast<unsigned>((count + threads - 1) / threads),
                      threads,
                      0,
                      stream.m_Stream>>>(reader,
                                         descriptor.m_Data,
                                         third,
                                         centerX,
                                         centerY,
                                         limit,
                                         points.m_Data,
                                         runs.m_Data,
                                         events.m_Data,
                                         eventCount.m_Data);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        I size{};
        ASSERT_EQ(cudaMemcpyAsync(sequential.data(),
                                  runs.m_Data,
                                  count * sizeof(Point),
                                  cudaMemcpyDeviceToHost,
                                  stream.m_Stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(output.Samples.data(),
                                  points.m_Data,
                                  count * sizeof(Point),
                                  cudaMemcpyDeviceToHost,
                                  stream.m_Stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(
                      &size, eventCount.m_Data, sizeof(size), cudaMemcpyDeviceToHost, stream.m_Stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.m_Stream), cudaSuccess);
        ASSERT_TRUE(size && size <= limit + 2);
        output.Events.resize(size);
        ASSERT_EQ(cudaMemcpyAsync(output.Events.data(),
                                  events.m_Data,
                                  size * sizeof(Event),
                                  cudaMemcpyDeviceToHost,
                                  stream.m_Stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.m_Stream), cudaSuccess);
    };
    if constexpr (std::is_same_v<Source, Target>) {
        if (!result.Encoded) {
            GPUPerturbSingleResults<I, Target, Extras> raw{
                result.Stored, count, result.Period, result.X, result.Y, result.Data, stream.m_Stream};
            ASSERT_EQ(raw.CheckValid(), static_cast<uint32_t>(cudaSuccess));
            launch(raw);
        }
    }
    if (const auto *encoded = result.Encoded) {
        RefOrbitGpuBlockUpload upload{stream.m_Stream};
        ASSERT_EQ(upload.Initialize<Target>(*encoded, result.Period, SIZE_MAX), cudaSuccess);
        upload.Dispatch<I, Target>(launch);
    }
    ASSERT_TRUE(!output.Samples.empty());
    ASSERT_TRUE(output.Samples == sequential);
    for (const auto &stage : stages)
        output.Stages.push_back(
            {stage.LAIndex, stage.MacroItCount, LA::PayloadKey::Field(stage.LAThresholdC)});
    output.Rows.reserve(logical);
    for (const auto &row : rows)
        output.Rows.push_back({LA::PayloadKey::Read(row), row.LAi.NextStageLAIndex});
}

template void RefOrbitStorageTrace::ReadDevice<uint32_t, float, float, float, PerturbExtras::Disable>(
    const RefOrbitStorageTrace::DeviceInput<uint32_t, float, PerturbExtras::Disable> &,
    bool,
    float,
    float,
    uint32_t,
    RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::
    ReadDevice<uint32_t, float, float, float, PerturbExtras::SimpleCompression>(
        const RefOrbitStorageTrace::DeviceInput<uint32_t, float, PerturbExtras::SimpleCompression> &,
        bool,
        float,
        float,
        uint32_t,
        RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::ReadDevice<uint64_t, double, double, double, PerturbExtras::Disable>(
    const RefOrbitStorageTrace::DeviceInput<uint64_t, double, PerturbExtras::Disable> &,
    bool,
    double,
    double,
    uint64_t,
    RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::
    ReadDevice<uint64_t, double, double, double, PerturbExtras::SimpleCompression>(
        const RefOrbitStorageTrace::DeviceInput<uint64_t, double, PerturbExtras::SimpleCompression> &,
        bool,
        double,
        double,
        uint64_t,
        RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::
    ReadDevice<uint32_t, double, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, PerturbExtras::Disable>(
        const RefOrbitStorageTrace::DeviceInput<uint32_t, double, PerturbExtras::Disable> &,
        bool,
        CudaDblflt<MattDblflt>,
        CudaDblflt<MattDblflt>,
        uint32_t,
        RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::ReadDevice<uint32_t,
                                               CudaDblflt<MattDblflt>,
                                               CudaDblflt<MattDblflt>,
                                               CudaDblflt<MattDblflt>,
                                               PerturbExtras::Disable>(
    const RefOrbitStorageTrace::DeviceInput<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Disable> &,
    bool,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    uint32_t,
    RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::ReadDevice<uint32_t,
                                               CudaDblflt<MattDblflt>,
                                               CudaDblflt<MattDblflt>,
                                               CudaDblflt<MattDblflt>,
                                               PerturbExtras::SimpleCompression>(
    const RefOrbitStorageTrace::
        DeviceInput<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression> &,
    bool,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    uint32_t,
    RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::
    ReadDevice<uint32_t, HDRFloat<float>, HDRFloat<float>, float, PerturbExtras::Disable>(
        const RefOrbitStorageTrace::DeviceInput<uint32_t, HDRFloat<float>, PerturbExtras::Disable> &,
        bool,
        HDRFloat<float>,
        HDRFloat<float>,
        uint32_t,
        RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::
    ReadDevice<uint32_t, HDRFloat<float>, HDRFloat<float>, float, PerturbExtras::SimpleCompression>(
        const RefOrbitStorageTrace::
            DeviceInput<uint32_t, HDRFloat<float>, PerturbExtras::SimpleCompression> &,
        bool,
        HDRFloat<float>,
        HDRFloat<float>,
        uint32_t,
        RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::
    ReadDevice<uint64_t, HDRFloat<double>, HDRFloat<double>, double, PerturbExtras::Disable>(
        const RefOrbitStorageTrace::DeviceInput<uint64_t, HDRFloat<double>, PerturbExtras::Disable> &,
        bool,
        HDRFloat<double>,
        HDRFloat<double>,
        uint64_t,
        RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::
    ReadDevice<uint64_t, HDRFloat<double>, HDRFloat<double>, double, PerturbExtras::SimpleCompression>(
        const RefOrbitStorageTrace::
            DeviceInput<uint64_t, HDRFloat<double>, PerturbExtras::SimpleCompression> &,
        bool,
        HDRFloat<double>,
        HDRFloat<double>,
        uint64_t,
        RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::ReadDevice<uint32_t,
                                               HDRFloat<double>,
                                               HDRFloat<CudaDblflt<MattDblflt>>,
                                               CudaDblflt<MattDblflt>,
                                               PerturbExtras::Disable>(
    const RefOrbitStorageTrace::DeviceInput<uint32_t, HDRFloat<double>, PerturbExtras::Disable> &,
    bool,
    HDRFloat<CudaDblflt<MattDblflt>>,
    HDRFloat<CudaDblflt<MattDblflt>>,
    uint32_t,
    RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::ReadDevice<uint32_t,
                                               HDRFloat<CudaDblflt<MattDblflt>>,
                                               HDRFloat<CudaDblflt<MattDblflt>>,
                                               CudaDblflt<MattDblflt>,
                                               PerturbExtras::Disable>(
    const RefOrbitStorageTrace::
        DeviceInput<uint32_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable> &,
    bool,
    HDRFloat<CudaDblflt<MattDblflt>>,
    HDRFloat<CudaDblflt<MattDblflt>>,
    uint32_t,
    RefOrbitStorageTrace::Readback &);
template void RefOrbitStorageTrace::ReadDevice<uint32_t,
                                               HDRFloat<CudaDblflt<MattDblflt>>,
                                               HDRFloat<CudaDblflt<MattDblflt>>,
                                               CudaDblflt<MattDblflt>,
                                               PerturbExtras::SimpleCompression>(
    const RefOrbitStorageTrace::
        DeviceInput<uint32_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::SimpleCompression> &,
    bool,
    HDRFloat<CudaDblflt<MattDblflt>>,
    HDRFloat<CudaDblflt<MattDblflt>>,
    uint32_t,
    RefOrbitStorageTrace::Readback &);

TEST(CudaLA_ScalarScreen)
{
    CheckScalarDevice<uint32_t, float, PerturbExtras::Disable>(3);
    CheckScalarDevice<uint32_t, double, PerturbExtras::Disable>(3);
    CheckScalarDevice<uint64_t, float, PerturbExtras::Disable>(3);
    CheckScalarDevice<uint64_t, double, PerturbExtras::Disable>(3);
    for (uint32_t lastStored : {0u, 1u, 3u}) {
        CheckScalarDevice<uint32_t, float, PerturbExtras::SimpleCompression>(lastStored);
        CheckScalarDevice<uint32_t, double, PerturbExtras::SimpleCompression>(lastStored);
        CheckScalarDevice<uint64_t, float, PerturbExtras::SimpleCompression>(lastStored);
        CheckScalarDevice<uint64_t, double, PerturbExtras::SimpleCompression>(lastStored);
    }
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
    return Platform::EnvironmentVariable(name).value_or("");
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
    using Workspace = HpShark::NTT::NttWorkspace<P>;
    OrbitOracle oracle(std::string(P::EnableFeatureFinder ? "nr-" : "render-") + std::to_string(active) +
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
    auto real = std::make_unique<HpShark::HpSharkFloat<P>>();
    auto imag = std::make_unique<HpShark::HpSharkFloat<P>>();
    real->MpfToHpGpu(x.Value, HpShark::InjectNoiseInLowOrder::Disable);
    imag->MpfToHpGpu(y.Value, HpShark::InjectNoiseInLowOrder::Disable);
    auto tables = HpShark::NTT::PrepareHpSharkReferenceTables<P>(
        launch, *real, *imag, active, Workspace::MinFusedStages, Workspace::MinFusedStages + 3u);
    // View 5 radius 4.014441478963416e-45 in normalized HDR32.
    const typename P::Float radius{-148, 1.4324005845884091f};
    // Dropping the smallest plan forces the ordinary 16-bit transform
    // without changing the active width, arithmetic or launch geometry.
    auto control = HpShark::NTT::PrepareHpSharkReferenceTables<P>(
        launch,
        *real,
        *imag,
        active,
        Workspace::MinFusedStages + (P::EnableFeatureFinder ? 0u : 1u),
        Workspace::MinFusedStages + 3u);
    const auto open = [&](auto &prepared) {
        if constexpr (P::EnableFeatureFinder)
            return HpShark::NTT::GpuFeatureFinderSession<P>{launch, *real, *imag, prepared};
        else
            return HpShark::NTT::GpuOrbitSession<P>{launch, radius, *real, *imag, prepared, nullptr};
    };
    auto base = open(*control);
    auto fast = open(*tables);
    auto &a = base.GetResults();
    auto &b = fast.GetResults();
    if constexpr (P::EnableFeatureFinder) {
        // A fresh NR solve starts at zero, not the first rendered sample.
        for (auto *state : {&a, &b}) {
            state->ZReal = HpShark::HpSharkFloat<P>{};
            state->ZImag = HpShark::HpSharkFloat<P>{};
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
        if constexpr (P::EnableFeatureFinder)
            fast.InvokeChunk(n);
        else
            fast.InvokeRenderChunk(n);
        if constexpr (P::EnableFeatureFinder) {
            ASSERT_TRUE(a.Status == HpShark::FeatureFinderPlanStatus::Ready &&
                        b.Status == HpShark::FeatureFinderPlanStatus::Ready);
            // The archived trace used the renderer's status encoding.
            oracle.Field(HpShark::PeriodicityResult::Continue);
        } else {
            oracle.Field(a.PeriodicityStatus);
            ASSERT_TRUE(a.PeriodicityStatus == b.PeriodicityStatus);
            ASSERT_TRUE(a.PeriodicityStatus != HpShark::PeriodicityResult::Unknown);
        }
        oracle.Field(a.OutputIterCount);
        ASSERT_EQ(a.OutputIterCount, b.OutputIterCount);
        ASSERT_TRUE(a.OutputIterCount > 0 && a.OutputIterCount <= n);
        if constexpr (!P::EnableFeatureFinder) {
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
        if constexpr (P::EnableFeatureFinder) {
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
        if constexpr (!P::EnableFeatureFinder) {
            if (a.PeriodicityStatus != HpShark::PeriodicityResult::Continue)
                break;
        }
    }
    ASSERT_EQ(done, limit);
    oracle.Finish();
}
} // namespace

TEST(CudaReference_ExactSchedules)
{
    CompareOrbit<HpShark::SharkParams1>(129, 16045);
    CompareOrbit<HpShark::SharkParamsFeatureFinder1>(129, 16045);
    CompareOrbit<HpShark::SharkParams2>(512, 1061);
    CompareOrbit<HpShark::SharkParamsFeatureFinder2>(512, 1061);
    CompareOrbit<HpShark::SharkParams7>(10000, 1000);
    CompareOrbit<HpShark::SharkParamsFeatureFinder7>(10000, 1000);
    CompareOrbit<HpShark::SharkParams7>(10000, 16045);
    CompareOrbit<HpShark::SharkParamsFeatureFinder7>(10000, 16045);
}

TEST(CudaReference_PackingEdges)
{
    // Exercise the previously rejected interval as well as both sides
    // of the new support cliff. Arbitrary shifts can still force fallback.
    CompareOrbit<HpShark::SharkParams7>(10241, 16045);
    CompareOrbit<HpShark::SharkParams7>(11263, 1061);
    CompareOrbit<HpShark::SharkParams7>(11264, 1061);
    CompareOrbit<HpShark::SharkParams7>(11265, 1061);
    CompareOrbit<HpShark::SharkParams8>(20500, 1061);
}

TEST(CudaReference_NewtonIncompleteChunk)
{
    // z0=0 needs only a linear update. z1 squared needs a larger
    // transform than this deliberately underprepared workspace provides.
    const HpShark::LaunchParams launch{65, 256};
    auto value = std::make_unique<HpShark::HpSharkFloat<HpShark::SharkParamsFeatureFinder1>>();
    value->FromHDRFloat(HDRFloat<float>{-0.75f});
    constexpr auto stages =
        HpShark::NTT::NttWorkspace<HpShark::SharkParamsFeatureFinder1>::MinFusedStages;
    auto tables = HpShark::NTT::PrepareHpSharkReferenceTables<HpShark::SharkParamsFeatureFinder1>(
        launch, *value, *value, HpShark::SharkParamsFeatureFinder1::GlobalNumUint32, stages, stages);
    HpShark::NTT::GpuFeatureFinderSession<HpShark::SharkParamsFeatureFinder1> session{
        launch, *value, *value, *tables};
    ASSERT_FALSE(session.Advance(2));
    ASSERT_EQ(session.GetResults().OutputIterCount, 1ull);
    ASSERT_TRUE(session.GetResults().Status == HpShark::FeatureFinderPlanStatus::Coefficients);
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

// Preserve signed zeros and both halves of a paired mantissa. Compare the
// actual handoff to scalar iteration even if the final counts happen to agree.
struct Component {
    int Exponent;
    uint64_t Mantissa;
    bool operator==(const Component &) const = default;
};

template <class M>
__device__ Component
CaptureComponent(const HDRFloat<M> &value)
{
    const auto m = value.getMantissa();
    const auto e = static_cast<int>(value.getExp());
    if constexpr (std::is_same_v<M, double>)
        return {e, static_cast<uint64_t>(__double_as_longlong(m))};
    else if constexpr (std::is_same_v<M, float>)
        return {e, __float_as_uint(m)};
    else
        return {e, (static_cast<uint64_t>(__float_as_uint(m.d.head)) << 32) | __float_as_uint(m.d.tail)};
}

struct LaneResult {
    unsigned X, Y, AfterTransform, AfterTraversal, Count, Cursor;
    Component Real, Imag;
    bool operator==(const LaneResult &) const = default;
};

struct ReuseAndScreen : FractalShark::LAv3::CarryReferencePolicy {
    static constexpr bool ScreenTraversal = true;
};

// Historical handoff control. Only the missing per-row dc check differs
// from AdvancePixel. The step length and dz admission remain identical.
template <class T, class M> struct HistoricalRows {
    using Complex = typename GPU_LAInfoDeep<unsigned, T, M>::HDRFloatComplex;
    GPU_LAReference<unsigned, T, M> &Table;

    __device__ bool
    IsValid() const
    {
        return Table.IsValid();
    }
    __device__ unsigned
    GetLAStageCount() const
    {
        return Table.GetLAStageCount();
    }
    __device__ unsigned
    getLAIndex(unsigned i) const
    {
        return Table.getLAIndex(i);
    }
    __device__ unsigned
    getMacroItCount(unsigned i) const
    {
        return Table.getMacroItCount(i);
    }
    __device__ bool
    IsLAStageInvalid(unsigned i, Complex dc) const
    {
        return Table.IsLAStageInvalid(i, dc);
    }
    __device__ void
    InitializePixel(unsigned limit, const Complex &dc, unsigned &n, Complex &dz) const
    {
        Table.InitializePixel(limit, dc, n, dz);
    }
    __device__ auto
    getLA(unsigned start, Complex dz, const Complex &, unsigned j, unsigned n, unsigned limit) const
    {
        const auto &entry = Table.GetRow(start + j);
        const auto &meta = entry.GetLAi();
        GPU_LAstep<unsigned, T, M> step{};
        if (meta.StepLength <= limit - n) {
            step = entry.Prepare(dz);
            if (!step.unusable) {
                step.LAjdeep = &entry;
                step.Refp1Deep = Table.GetRow(start + j + 1).getRef();
                step.step = meta.StepLength;
            }
        }
        step.nextStageLAindex = meta.NextStageLAIndex;
        return step;
    }
};

enum class ReplayMode { OriginalRows, CurrentRows, V3, V3WithoutAT };

struct Handoff {
    unsigned AfterAT, AfterLA, Cursor, OldEscape, Escape;
};

template <class T, class M>
__global__ void
ReplayPixels(GPUPerturbSingleResults<uint32_t, T, PerturbExtras::Disable> orbit,
             GPU_LAReference<uint32_t, T, M> table,
             T dx,
             T dy,
             T centerX,
             T centerY,
             unsigned width,
             unsigned limit,
             ReplayMode mode,
             Handoff *out)
{
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const T ox = dx * T(static_cast<int>(index % width)) - centerX;
    const T oy = -dy * T(static_cast<int>(index / width)) - centerY;
    using Complex = typename GPU_LAInfoDeep<unsigned, T, M>::HDRFloatComplex;
    const Complex dc{ox, oy};
    Complex delta{T{0}, T{0}}, z{};
    unsigned n = 0, cursor = 0;
    const auto readOrbit = [&](unsigned i) {
        T real, imag;
        orbit.GetIterRandom(i, real, imag);
        return Complex{real, imag};
    };
    if (mode != ReplayMode::V3WithoutAT)
        table.InitializePixel(limit, dc, n, delta);
    Handoff trace{n, 0, 0, limit, limit};
    if (mode == ReplayMode::V3 || mode == ReplayMode::V3WithoutAT) {
        FractalShark::LAv3::Table<GPU_LAReference<uint32_t, T, M>> rows{table};
        FractalShark::LAv3::Traverse<FractalShark::LAv3::ClassicPolicy>(
            rows, limit, dc, n, cursor, delta);
    } else {
        n = 0;
        delta = Complex{T{0}, T{0}};
        auto advance = [&](auto &rows) {
            FractalShark::LA::AdvancePixel(rows,
                                           limit,
                                           dc,
                                           orbit.GetCountOrbitEntries() - 1,
                                           orbit.GetPeriodMaybeZero(),
                                           readOrbit,
                                           n,
                                           cursor,
                                           delta,
                                           z);
        };
        if (mode == ReplayMode::OriginalRows) {
            HistoricalRows<T, M> rows{table};
            advance(rows);
        } else {
            advance(table);
        }
    }
    trace.AfterLA = n;
    trace.Cursor = cursor;
    // Follow one trajectory and record the first rejected step under each
    // escape rule. Testing both on the same norm eliminates rounding drift.
    if (n < limit) {
        typename decltype(orbit)::SeqWorkspace work{orbit, cursor};
        T x = delta.getRe(), y = delta.getIm();
        const T bailout{4.f};
        while (n < limit) {
            const T a = x, b = y;
            const auto sx = work.zx * T{2} + a;
            const auto sy = work.zy * T{2} + b;
            if constexpr (std::is_floating_point_v<M>)
                T::custom_perturb2(x, y, a, sx, b, sy, ox, oy);
            else
                T::custom_perturb3(x, y, a, sx, b, sy, ox, oy);
            ++cursor;
            orbit.GetIterSeq(work);
            const T zx{work.zx + x}, zy{work.zy + y};
            const T norm{HdrReduce(zx.square() + zy.square())};
            if (trace.OldEscape == limit && !HdrCompareToBothPositiveReducedLT<T, 256>(norm))
                trace.OldEscape = n;
            if (norm.getMantissa() != M{0} && norm.compareToBothPositiveReduced(bailout) >= 0)
                break;
            ++n;
            const T offset{HdrReduce(x.square() + y.square())};
            if (n < limit && (HdrCompareToBothPositiveReducedLT(norm, offset) ||
                              cursor >= orbit.GetCountOrbitEntries() - 1)) {
                cursor = 0;
                x = zx;
                y = zy;
                work = {orbit, cursor};
            }
        }
    }
    trace.Escape = n;
    out[index] = trace;
}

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
    // Dense runs use the renderer's 16 by 2 physical warps. The linear
    // diagnostic order visits each pixel exactly once, including AA samples.
    const unsigned index = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned warp = index / 32;
    // Alternate quarter-cell positions between training and holdout.
    const unsigned cell = warp % 16;
    const unsigned u = cell % 4;
    const unsigned v = cell / 4;
    const unsigned col = warp < 32 ? (4 * u + 1 + 2 * ((u + warp / 16) % 2)) * (width / 16) / 16
                                   : width / 32 + (warp % 4) - 2;
    const unsigned band = warp < 32 ? (4 * v + 1 + 2 * ((v + warp / 16) % 2)) * (height / 2) / 16
                                    : height / 4 + ((warp - 32) / 4) - 1;
    const bool dense = gridDim.y > 1;
    const unsigned x = (dense ? warp % (width / 16) : col) * 16 + index % 16;
    const unsigned y = (dense ? warp / (width / 16) : band) * 2 + (index / 16) % 2;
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
    results[index] = {x,
                      y,
                      initial,
                      traversed,
                      count,
                      cursor,
                      CaptureComponent(delta.getRe()),
                      CaptureComponent(delta.getIm())};
}
} // namespace

template <class T, class M>
void
Replay(const Panel<T, M> &panel, const std::filesystem::path &output)
{
    TestStream stream;
    const auto queue = stream.m_Stream;
    const auto start = std::chrono::steady_clock::now();
    GPU_LAReference<uint32_t, T, M> table{panel.Table, queue};
    ASSERT_EQ(table.CheckValid(), static_cast<uint32_t>(cudaSuccess));
    ASSERT_EQ(cudaStreamSynchronize(queue), cudaSuccess);
    const auto upload = std::chrono::steady_clock::now() - start;
    GPUPerturbSingleResults<uint32_t, T, PerturbExtras::Disable> orbit{
        panel.Size, panel.Size, panel.Period, panel.Cx, panel.Cy, panel.Points, queue};
    ASSERT_EQ(orbit.CheckValid(), static_cast<uint32_t>(cudaSuccess));
    const unsigned count = panel.Width * panel.Height;
    ASSERT_EQ(count % Threads, 0u);
    TestDeviceBuffer<Handoff> device(count);
    std::vector<Handoff> rows(count);
    std::ofstream file(output);
    file << "upload_ns " << std::chrono::duration_cast<std::chrono::nanoseconds>(upload).count()
         << " entries " << panel.Size << " limit " << panel.Limit << " AT " << table.HasUsableAT()
         << '\n';
    for (auto mode :
         {ReplayMode::OriginalRows, ReplayMode::CurrentRows, ReplayMode::V3, ReplayMode::V3WithoutAT}) {
        ReplayPixels<<<count / Threads, Threads, 0, queue>>>(orbit,
                                                             table,
                                                             panel.Dx,
                                                             panel.Dy,
                                                             panel.CenterX,
                                                             panel.CenterY,
                                                             panel.Width,
                                                             panel.Limit,
                                                             mode,
                                                             device.m_Data);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(
                rows.data(), device.m_Data, count * sizeof(Handoff), cudaMemcpyDeviceToHost, queue),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(queue), cudaSuccess);
        for (unsigned i = 0; i < count; ++i) {
            const auto &v = rows[i];
            ASSERT_TRUE(v.AfterAT <= v.AfterLA && v.AfterLA <= v.Escape && v.Escape <= panel.Limit);
            file << static_cast<unsigned>(mode) << ' ' << i % panel.Width << ' ' << i / panel.Width
                 << ' ' << v.AfterAT << ' ' << v.AfterLA << ' ' << v.Cursor << ' ' << v.OldEscape << ' '
                 << v.Escape << '\n';
        }
    }
    file.flush();
    ASSERT_TRUE(file.good());
}
template void Replay(const Panel<HDRFloat<float>, float> &, const std::filesystem::path &);
template void Replay(const Panel<HDRFloat<double>, double> &, const std::filesystem::path &);
template void Replay(const Panel<HDRFloat<CudaDblflt<dblflt>>, CudaDblflt<dblflt>> &,
                     const std::filesystem::path &);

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
    const unsigned lanes = panel.FullRaster ? panel.Width * panel.Height : Lanes;
    const dim3 grid =
        panel.FullRaster ? dim3(panel.Width / 16, panel.Height / 16) : dim3(Lanes / Threads);
    ASSERT_TRUE(!panel.FullRaster || (panel.Width % 16 == 0 && panel.Height % 16 == 0 && grid.y > 1));
    ASSERT_EQ(grid.x * grid.y * Threads, lanes);
    TestDeviceBuffer<LaneResult> buffer(lanes);
    auto *results = buffer.m_Data;
    Event start, stop;
    std::ofstream out(output);
    ASSERT_TRUE(out.good());
    out << (panel.FullRaster ? "raster " : "panel ") << panel.Width << ' ' << panel.Height << ' '
        << panel.Limit << ' ' << reference.HasUsableAT() << ' ' << reference.isValid << ' ' << panel.Size
        << '\n';
    std::vector<LaneResult> baseline;
    std::vector<LaneResult> observed(lanes);
    unsigned batch = 1;
    // The event interval contains kernel launches alone. Copy diagnostics
    // afterwards, and compare actual per-lane results on every timing trial.
    const auto run = [&]<class Policy>(const char *name, unsigned trial) {
        const auto launch = [&] {
            SamplePanel<Policy><<<grid, Threads, 0, queue>>>(orbit,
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
                observed.data(), results, sizeof(LaneResult) * lanes, cudaMemcpyDeviceToHost, queue),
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
    std::vector<int> order{0, 1, 2, 3, 6};
    if (reference.isValid && !reference.HasUsableAT()) {
        order.push_back(4);
        order.push_back(5);
    }
    // Reference reuse is independent of the scalar mantissa screen and
    // bitwise cycle detector, neither of which is defined for paired values.
    if constexpr (!std::is_floating_point_v<M>)
        order = {0, 2};
    std::mt19937 rng(16045);
    for (unsigned trial = 0; trial <= Trials; ++trial) {
        if (trial)
            std::shuffle(order.begin(), order.end(), rng);
        for (int policy : order) {
            if constexpr (!std::is_floating_point_v<M>) {
                if (policy == 0)
                    run.template operator()<FractalShark::LAv3::ClassicPolicy>("classic", trial);
                else
                    run.template operator()<FractalShark::LAv3::CarryReferencePolicy>("carry", trial);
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
                    case 6:
                        run.template operator()<ReuseAndScreen>("reuse-screen", trial);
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
enum class Probe {
    Control,
    Modular,
    Extend,
    Dot,
    Packed,
    Multiply,
    Publish,
    Sync,
    Montgomery,
    Reduced,
    FusedPair,
    SplitPair
};
constexpr unsigned ProbeThreads = 256;
constexpr unsigned ProbeBlocks = 65;
constexpr unsigned ProbeSteps = 256;

struct ProbeInput {
    unsigned *Words;
    unsigned Seed;
};

// Compare the two REDC formulas on entire dependent chains, including
// correction with an overflow out of the high word (MontgomeryVariants.fast).
template <Probe Op>
__device__ uint64_t
ProbeReduction(uint64_t a, uint64_t b)
{
    const uint64_t low = a * b;
    const uint64_t high = __umul64hi(a, b);
    const uint64_t m = low * HpShark::NTT::MagicPrimeInv;
    const uint64_t top = Op == Probe::Reduced ? m - (m >> 32) - ((m >> 32) < static_cast<uint32_t>(m))
                                              : __umul64hi(m, HpShark::NTT::MagicPrime);
    const uint64_t sum = high + (top + (low != 0));
    return sum < high || sum >= HpShark::NTT::MagicPrime ? sum - HpShark::NTT::MagicPrime : sum;
}

// Two equal-sized, independent streams mimic orbit and derivative work
// between rendezvous. The split maps each half-grid to one stream. Each
// block owns two contiguous tiles, for exactly the same work and addresses
// as the fused version. Neither timing includes an actual NTT or its traffic.
template <Probe Op>
__device__ void
ProbeStreams(ProbeInput input, unsigned lane)
{
    const auto grid = cooperative_groups::this_grid();
    const unsigned lanes = gridDim.x * blockDim.x;
    const unsigned first = Op == Probe::SplitPair ? 2u * blockIdx.x * blockDim.x + threadIdx.x : lane;
    const unsigned second = first + (Op == Probe::SplitPair ? blockDim.x : lanes);
    uint64_t a = input.Seed + first;
    uint64_t b = input.Seed + second;
    constexpr unsigned segment = 16;
    for (unsigned k = 0; k < ProbeSteps / segment; ++k) {
#pragma unroll 1
        for (unsigned i = 0; i < segment; ++i) {
            a = ProbeReduction<Probe::Reduced>(a, a + (first < lanes ? 1ull : 3ull));
            b = ProbeReduction<Probe::Reduced>(b, b + (second < lanes ? 1ull : 3ull));
        }
        grid.sync();
    }
    input.Words[first] = static_cast<unsigned>(a ^ (a >> 32));
    input.Words[second] = static_cast<unsigned>(b ^ (b >> 32));
}

template <Probe Op>
__global__ void
ProbeKernel(ProbeInput input)
{
    const auto grid = cooperative_groups::this_grid();
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Op == Probe::FusedPair || Op == Probe::SplitPair) {
        ProbeStreams<Op>(input, lane);
        return;
    }
    if constexpr (Op == Probe::Montgomery || Op == Probe::Reduced) {
        uint64_t value = HpShark::NTT::MagicPrime - input.Seed - lane;
#pragma unroll 1
        for (unsigned i = 0; i < ProbeSteps; ++i)
            value = ProbeReduction<Op>(value, value);
        input.Words[2 * lane] = static_cast<unsigned>(value);
        input.Words[2 * lane + 1] = static_cast<unsigned>(value >> 32);
        return;
    }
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
        if constexpr (Op == Probe::Dot) {
            // CUDA 13.5 rejects the unsigned __dp4a intrinsic in device
            // debug builds. Measure the same unsigned four-byte dot
            // product and accumulate into the dependent register.
            asm("dp4a.u32.u32 %0, %0, %1, %0;" : "+r"(x) : "r"(y));
        }
        if constexpr (Op == Probe::Packed)
            a *= b;
        if constexpr (Op == Probe::Multiply)
            x = __umulhi(x, y) + x * y;
        if constexpr (Op == Probe::Publish || Op == Probe::Sync) {
            if constexpr (Op == Probe::Publish)
                input.Words[lane] = x;
            grid.sync();
            if constexpr (Op == Probe::Publish)
                x ^= input.Words[(lane + blockDim.x) % grid.size()];
            // Retire all readers before the next overwrite.
            grid.sync();
        }
    }
    input.Words[lane] = x ^ y ^ __float_as_uint(a.d.head) ^ __float_as_uint(a.d.tail);
}

template <Probe Op>
void
TimeProbe(cudaStream_t stream,
          ProbeInput input,
          std::ofstream &out,
          const char *label,
          unsigned blocks,
          unsigned threads)
{
    LAStudy::Event start, stop;
    int resident{};
    ASSERT_EQ(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, ProbeKernel<Op>, threads, 0),
              cudaSuccess);
    int device{}, sms{};
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), cudaSuccess);
    ASSERT_TRUE(resident * sms >= static_cast<int>(blocks));
    void *arg = &input;
    for (unsigned trial = 0; trial <= LAStudy::Trials; ++trial) {
        input.Seed = 0x315791u + trial;
        ASSERT_EQ(cudaEventRecord(start.Handle, stream), cudaSuccess);
        ASSERT_EQ(cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(ProbeKernel<Op>),
                                              dim3(blocks),
                                              dim3(threads),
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
    TestStream stream;
    const auto measure = [&](unsigned blocks, unsigned threads, const char *file) {
        std::ofstream out(dir / file);
        const size_t words = 2ull * blocks * threads;
        TestDeviceBuffer<unsigned> arena(words);
        const ProbeInput input{arena.m_Data, 0};
        const auto run = [&]<Probe Op>(const char *name) {
            TimeProbe<Op>(stream.m_Stream, input, out, name, blocks, threads);
        };
        const auto read = [&] {
            std::vector<unsigned> result(words);
            ASSERT_EQ(cudaMemcpy(
                          result.data(), arena.m_Data, words * sizeof(unsigned), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            return result;
        };
        run.template operator()<Probe::Control>("control");
        run.template operator()<Probe::Modular>("mod");
        run.template operator()<Probe::Extend>("extend");
        run.template operator()<Probe::Dot>("dp4a");
        run.template operator()<Probe::Packed>("dblflt");
        run.template operator()<Probe::Multiply>("mul");
        run.template operator()<Probe::Sync>("sync");
        run.template operator()<Probe::Publish>("publish");
        run.template operator()<Probe::Montgomery>("mont");
        const auto expected = read();
        run.template operator()<Probe::Reduced>("reduced");
        ASSERT_TRUE(read() == expected);
        run.template operator()<Probe::FusedPair>("fused");
        const auto fused = read();
        run.template operator()<Probe::SplitPair>("split");
        ASSERT_TRUE(read() == fused);
        out.close();
        ASSERT_TRUE(out.good());
    };
    measure(ProbeBlocks, ProbeThreads, "probes.txt");
    int device{}, sms{};
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), cudaSuccess);
    constexpr unsigned referenceThreads = 512;
    measure(sms,
            referenceThreads,
            ("probes-" + std::to_string(sms) + "-" + std::to_string(referenceThreads) + ".txt").c_str());
}

} // namespace FractalShark::Tests
