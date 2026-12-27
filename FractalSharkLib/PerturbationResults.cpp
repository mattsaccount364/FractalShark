#include "stdafx.h"

#include "CpuRenderTrace.h"

#include "ConsoleLog.h"
#include "Environment.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "ImaginaOrbit.h"
#include "LAReference.h"
#include "MpirSerialization.h"
#include "PerturbationResults.h"
#include "PrecisionCalculator.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <map>

namespace FractalShark {

namespace {

// File offsets on both supported platforms are signed. A known sample
// count can require a larger virtual mapping than the physical RAM limit
// used for ordinary, open-ended orbit calculations.
template <class Entry>
size_t
InterchangeMappingBytes(size_t count)
{
    if (count > static_cast<size_t>(INT64_MAX) / sizeof(Entry))
        throw FractalSharkSeriousException("Imagina orbit exceeds the supported mapping size.");
    return count * sizeof(Entry);
}

} // namespace

// Imagina stores each count before its data. The exact writer hashes the
// preview as it writes it, so it cannot patch either count afterwards.
// Buffer only the two output streams on disk. In particular, a binary32
// source widened to binary64 can produce almost one waypoint per sample.
struct ImaginaPreviewScratch {
    ImaginaPreviewScratch(const std::wstring &name, size_t count)
        : Name(name), Count(count), Rebases(AddPointOptions::EnableWithoutSave,
                                            (name + L".rebases").c_str(),
                                            InterchangeMappingBytes<IterTypeFull>(count))
    {
    }

    const std::wstring Name;
    const size_t Count;
    GrowableVector<IterTypeFull> Rebases;

    // Reserve the address range once. Grow each backing file geometrically
    // in small increments, capped at the number of source iterations.
    template <class Entry>
    void
    Append(GrowableVector<Entry> &stream, const Entry &value) const
    {
        const auto capacity = stream.GetCapacity();
        if (capacity == stream.GetSize()) {
            if (capacity >= Count)
                throw FractalSharkSeriousException("Too many Imagina preview entries.");
            constexpr size_t initial = 1024;
            constexpr size_t maxGrowth = (8u << 20) / sizeof(Entry);
            const auto growth = std::min(Count - capacity, std::clamp(capacity, initial, maxGrowth));
            stream.MutableReserveKeepFileSize(capacity + growth);
        }
        stream.PushBack(value);
    }
};

const HighPrecision &
PerturbationResultsBase::GetHiX() const
{
    return this->m_OrbitX;
}

const HighPrecision &
PerturbationResultsBase::GetHiY() const
{
    return this->m_OrbitY;
}

const HighPrecision &
PerturbationResultsBase::GetHiZoomFactor() const
{
    return this->m_ZoomFactor;
}

IterTypeFull
PerturbationResultsBase::GetMaxIterations() const
{
    return this->m_FullMaxIterations;
}

template <typename IterType>
void
PerturbationResultsBase::SetMaxIterations(IterType numIterations)
{
    this->m_FullMaxIterations = static_cast<IterType>(numIterations);
}

template <typename IterType>
void
PerturbationResultsBase::SetMaxIterationsSaturate(IterTypeFull numIterations)
{
    if (numIterations > std::numeric_limits<IterType>::max()) {
        this->m_FullMaxIterations = std::numeric_limits<IterType>::max();
    } else {
        this->m_FullMaxIterations = static_cast<IterType>(numIterations);
    }
}

// ============================================================================

// Returns the current time as a string
std::wstring
GetTimeAsString(size_t generation_number)
{
    // get current time
    auto now = std::chrono::system_clock::now();

    // convert to std::time_t in order to convert to std::tm (broken time)
    auto timer = std::chrono::system_clock::to_time_t(now);

    // convert to broken time
    std::tm bt = *std::localtime(&timer);

    std::wstring wide;
    std::string temp;

    {
        char buffer[100];
        std::strftime(buffer, sizeof(buffer), "%Y-%m-%d-%H-%M-%S", &bt);
        temp = buffer;
    }

    std::transform(
        temp.begin(), temp.end(), std::back_inserter(wide), [](char c) { return (wchar_t)c; });

    wide += L"-" + std::to_wstring(generation_number);

    return wide;
}

template <typename IterType, class T, PerturbExtras PExtras>
std::wstring
PerturbationResults<IterType, T, PExtras>::GenBaseFilename(size_t generation_number) const
{
    return GenBaseFilename(GetRefOrbitOptions(), generation_number);
}

template <typename IterType, class T, PerturbExtras PExtras>
std::wstring
PerturbationResults<IterType, T, PExtras>::GenBaseFilename(AddPointOptions addPointOptions,
                                                           size_t generation_number) const
{

    if (addPointOptions == AddPointOptions::DontSave) {
        return L"";
    }

    return GetTimeAsString(generation_number);
}

template <typename IterType, class T, PerturbExtras PExtras>
std::wstring
PerturbationResults<IterType, T, PExtras>::GenFilename(GrowableVectorTypes Type,
                                                       std::wstring optional_suffix,
                                                       bool add_additional_suffix) const
{

    if (GetRefOrbitOptions() == AddPointOptions::DontSave) {
        return L"";
    }

    size_t counter = 1;
    std::wstring result;
    do {
        result = m_BaseFilename + optional_suffix + GetFileExtension(Type);
        if (!Utilities::FileExists(result.c_str())) {
            break;
        }

        if (add_additional_suffix) {
            optional_suffix += L" - " + std::to_wstring(counter);
        }

        counter++;
    } while (add_additional_suffix);

    return result;
}

template <typename IterType, class T, PerturbExtras PExtras>
PerturbationResults<IterType, T, PExtras>::PerturbationResults(std::wstring base_filename,
                                                               AddPointOptions addPointOptions,
                                                               size_t Generation)
    :

      PerturbationResultsBase{}, m_OrbitXStr{}, m_OrbitYStr{}, m_ZoomFactorStr{}, m_OrbitXLow{},
      m_OrbitYLow{}, m_ZoomFactorLow{}, m_MaxRadius{}, m_PeriodMaybeZero{}, m_CompressionErrorExp{},
      m_IntermediateCompressionErrorExp{}, m_RefOrbitOptions{addPointOptions},
      m_BaseFilename{base_filename}, m_MetaFileHandle{FractalShark::Platform::InvalidHandle},
      m_FullOrbit{}, m_UncompressedItersInOrbit{}, m_GenerationNumber{Generation}, m_LaReference{},
      m_AuthoritativePrecisionInBits{}, m_ReuseX{}, m_ReuseY{}, m_ReuseIndices{}, m_ReuseAllocations{},
      m_BenchmarkOrbit{}, m_DeltaPrecisionCached{}, m_ExtraPrecisionCached{}
{

    if (addPointOptions == AddPointOptions::OpenExistingWithSave) {
        return;
    }

    if constexpr (Introspection::TestPExtras<PExtras>::value) {
        MapExistingFiles();
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
PerturbationResults<IterType, T, PExtras>::PerturbationResults(AddPointOptions addPointOptions,
                                                               size_t Generation)
    : PerturbationResults{GenBaseFilename(addPointOptions, Generation), addPointOptions, Generation}
{
}

template <typename IterType, class T, PerturbExtras PExtras>
PerturbationResults<IterType, T, PExtras>::~PerturbationResults()
{
    // Clear these first to ensure the memory is freed before the
    // bump allocator is destroyed.
    m_ReuseX.clear();
    m_ReuseY.clear();
    m_ReuseIndices.clear();

    CloseMetaFileIfOpen();
}

// template<typename IterType, class T, PerturbExtras PExtras>
// PerturbationResults<IterType, T, PExtras>::PerturbationResults(PerturbationResults&& other)
//     : m_GenerationNumber{ other.m_GenerationNumber } {
//     *this = std::move(other);
//
//     other.m_MetaFileHandle = FractalShark::Platform::InvalidHandle;
// }

template <typename IterType, class T, PerturbExtras PExtras>
size_t
PerturbationResults<IterType, T, PExtras>::GetGenerationNumber() const
{
    return m_GenerationNumber;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::SetLaReference(
    std::unique_ptr<LAReference<IterType, T, SubType, PExtras>> laReference, size_t uploadGeneration)
requires Introspection::TestPExtras<PExtras>::value
{
    if (uploadGeneration <= m_UploadGeneration)
        throw FractalSharkSeriousException("Replacing a hierarchy requires a fresh upload generation.");
    m_LaReference = std::move(laReference);
    m_UploadGeneration = uploadGeneration;
}

template <typename IterType, class T, PerturbExtras PExtras>
LAReference<IterType, T, typename PerturbationResults<IterType, T, PExtras>::SubType, PExtras> *
PerturbationResults<IterType, T, PExtras>::GetLaReference() const
requires Introspection::TestPExtras<PExtras>::value
{

    return m_LaReference.get();
}

template <typename IterType, class T, PerturbExtras PExtras>
std::unique_ptr<PerturbationResults<IterType, T, PExtras>>
PerturbationResults<IterType, T, PExtras>::CopyPerturbationResults(Platform::TaskWorkers &team,
                                                                   AddPointOptions addPointOptions,
                                                                   size_t newGenerationNumber)
requires Introspection::TestPExtras<PExtras>::value
{

    auto newPtr = std::make_unique<PerturbationResults<IterType, T, PExtras>>(addPointOptions,
                                                                              newGenerationNumber);
    newPtr->template CopyPerturbationResults<true, T, PExtras>(team, *this);
    return newPtr;
}

template <typename IterType, class T, PerturbExtras PExtras>
template <bool IncludeLA, class Other, PerturbExtras PExtrasOther>
void
PerturbationResults<IterType, T, PExtras>::CopyFullOrbitVector(
    Platform::TaskWorkers &team, const PerturbationResults<IterType, Other, PExtrasOther> &other)
{

    m_FullOrbit.MutableResize(other.m_FullOrbit.GetSize());

    // Split other.m_FullOrbit across multiple threads.
    // Use std::hardware_concurrency() to determine the number of threads.
    // Each thread will get a range of indices to copy.
    // Each thread will copy the range of indices to m_FullOrbit.
    const auto workPerThread = 1'000'000;
    const auto altNumThreads = other.m_FullOrbit.GetSize() / workPerThread;
    const auto maxThreads = std::thread::hardware_concurrency();
    const auto numThreadsMaybeZero = altNumThreads > maxThreads ? maxThreads : altNumThreads;
    const auto numThreads = numThreadsMaybeZero == 0 ? 1 : numThreadsMaybeZero;
    auto numElementsPerThread = other.m_FullOrbit.GetSize() / numThreads;

    auto oneThread = [&](size_t start, size_t end) {
        if (numThreads > 1)
            FractalShark::Platform::SetCurrentThreadName(L"PerturbationResults::CopyFullOrbitVector");
        for (size_t i = start; i < end; i++) {
            if constexpr (PExtras == PerturbExtras::Bad) {
                m_FullOrbit[i] = GPUReferenceIter<T, PExtras>{
                    (T)other.m_FullOrbit[i].x, (T)other.m_FullOrbit[i].y, other.m_FullOrbit[i].bad != 0};
            } else if constexpr (PExtras == PerturbExtras::SimpleCompression) {
                m_FullOrbit[i] = GPUReferenceIter<T, PExtras>{(T)other.m_FullOrbit[i].x,
                                                              (T)other.m_FullOrbit[i].y,
                                                              other.m_FullOrbit[i].u.f.CompressionIndex};
            } else {
                m_FullOrbit[i] =
                    GPUReferenceIter<T, PExtras>{(T)other.m_FullOrbit[i].x, (T)other.m_FullOrbit[i].y};
            }
        }
    };

    if (numThreads == 1) {
        oneThread(0, other.m_FullOrbit.GetSize());
        return;
    }
    team.Run(numThreads, [&](size_t i) {
        const size_t start = i * numElementsPerThread;
        const size_t end =
            i + 1 == numThreads ? other.m_FullOrbit.GetSize() : start + numElementsPerThread;
        oneThread(start, end);
    });
}

template <typename IterType, class T, PerturbExtras PExtras>
template <bool IncludeLA, class Other, PerturbExtras PExtrasOther>
void
PerturbationResults<IterType, T, PExtras>::CopyPerturbationResults(
    Platform::TaskWorkers &team, const PerturbationResults<IterType, Other, PExtrasOther> &other)
requires Introspection::TestPExtras<PExtras>::value
{

    this->m_OrbitX = other.GetHiX();
    this->m_OrbitY = other.GetHiY();
    this->m_ZoomFactor = other.GetHiZoomFactor();
    m_OrbitXStr = other.GetHiXStr();
    m_OrbitYStr = other.GetHiYStr();
    m_ZoomFactorStr = other.GetZoomFactorStr();
    m_OrbitXLow = static_cast<T>(Convert<HighPrecision, double>(this->m_OrbitX));
    m_OrbitYLow = static_cast<T>(Convert<HighPrecision, double>(this->m_OrbitY));
    m_ZoomFactorLow = static_cast<T>(Convert<HighPrecision, double>(this->m_ZoomFactor));
    m_MaxRadius = (T)other.GetMaxRadius();
    SetMaxIterationsSaturate<IterType>(other.GetMaxIterations());
    m_PeriodMaybeZero = other.GetPeriodMaybeZero();
    m_CompressionErrorExp = other.GetCompressionErrorExp();
    m_IntermediateCompressionErrorExp = other.GetIntermediateCompressionErrorExp();

    // m_RefOrbitOptions // Unchanged
    m_BaseFilename = GenBaseFilename(m_GenerationNumber);
    m_MetaFileHandle = FractalShark::Platform::InvalidHandle;

    m_FullOrbit = {GetRefOrbitOptions(), GenFilename(GrowableVectorTypes::GPUReferenceIter).c_str()};
    m_UncompressedItersInOrbit = other.m_UncompressedItersInOrbit;

    m_AuthoritativePrecisionInBits = other.m_AuthoritativePrecisionInBits;
    m_ReferencePrecisionKey = other.m_ReferencePrecisionKey;
    // Equal zoom is insufficient to pair a hierarchy with converted
    // samples. Only the source of this specific conversion may supply it.
    m_ConversionSourceGeneration = other.GetGenerationNumber();
    m_ExactSource = other.HasExactSource() && PExtras == PerturbExtras::Disable;

    // TODO: for reuse case, we don't copy the allocations.  This is a bug
    // but we shouldn't hit it in practice?  I think?
    m_ReuseX = {};
    m_ReuseY = {};
    m_ReuseIndices = {};
    m_ReuseAllocations = nullptr;

    if (const auto *encoded = other.GetLossless()) {
        if constexpr (CanStoreLossless && std::is_same_v<T, Other>) {
            m_Lossless =
                encoded->Copy(GetRefOrbitOptions(), GenFilename(GrowableVectorTypes::GPUReferenceIter));
        } else {
            throw FractalSharkSeriousException("Use the source precision for a lossless reference copy");
        }
    } else {
        CopyFullOrbitVector<IncludeLA, Other, PExtrasOther>(team, other);
    }

    m_BenchmarkOrbit = other.m_BenchmarkOrbit;

    m_DeltaPrecisionCached = 0;
    m_ExtraPrecisionCached = 0;

    if constexpr (IncludeLA) {
        if (other.GetLaReference() != nullptr) {
            m_LaReference = std::make_unique<LAReference<IterType, T, SubType, PExtras>>(
                GetRefOrbitOptions(),
                GenFilename(GrowableVectorTypes::LAInfoDeep),
                GenFilename(GrowableVectorTypes::LAStageInfo));
            m_LaReference->CopyLAReference(team, *other.GetLaReference());
        }
    }
}

// Explicitly instantiate CopyPerturbationResults for all types
#define InstantiateCopyPerturbationResultsLA(T, OtherT, PExtras, PExtrasOther)                          \
    template void                                                                                       \
    PerturbationResults<uint32_t, T, PExtras>::CopyPerturbationResults<true, OtherT, PExtrasOther>(     \
        Platform::TaskWorkers & team,                                                                   \
        const PerturbationResults<uint32_t, OtherT, PExtrasOther> &other);                              \
    template void                                                                                       \
    PerturbationResults<uint64_t, T, PExtras>::CopyPerturbationResults<true, OtherT, PExtrasOther>(     \
        Platform::TaskWorkers & team,                                                                   \
        const PerturbationResults<uint64_t, OtherT, PExtrasOther> &other);

#define InstantiateCopyPerturbationResultsNoLA(T, OtherT, PExtras, PExtrasOther)                        \
    template void                                                                                       \
    PerturbationResults<uint32_t, T, PExtras>::CopyPerturbationResults<false, OtherT, PExtrasOther>(    \
        Platform::TaskWorkers & team,                                                                   \
        const PerturbationResults<uint32_t, OtherT, PExtrasOther> &other);                              \
    template void                                                                                       \
    PerturbationResults<uint64_t, T, PExtras>::CopyPerturbationResults<false, OtherT, PExtrasOther>(    \
        Platform::TaskWorkers & team, const PerturbationResults<uint64_t, OtherT, PExtrasOther> &other)

#define InstantiateCopyPerturbationResults(T, OtherT, PExtras, PExtrasOther)                            \
    InstantiateCopyPerturbationResultsLA(T, OtherT, PExtras, PExtrasOther);                             \
    InstantiateCopyPerturbationResultsNoLA(T, OtherT, PExtras, PExtrasOther)

InstantiateCopyPerturbationResults(CudaDblflt<MattDblflt>,
                                   double,
                                   PerturbExtras::Disable,
                                   PerturbExtras::Disable);
InstantiateCopyPerturbationResults(HDRFloat<CudaDblflt<MattDblflt>>,
                                   HDRFloat<double>,
                                   PerturbExtras::Disable,
                                   PerturbExtras::Disable);
InstantiateCopyPerturbationResults(CudaDblflt<MattDblflt>,
                                   double,
                                   PerturbExtras::SimpleCompression,
                                   PerturbExtras::SimpleCompression);
InstantiateCopyPerturbationResults(HDRFloat<CudaDblflt<MattDblflt>>,
                                   HDRFloat<double>,
                                   PerturbExtras::SimpleCompression,
                                   PerturbExtras::SimpleCompression);
InstantiateCopyPerturbationResultsLA(HDRFloat<float>,
                                     HDRFloat<double>,
                                     PerturbExtras::Disable,
                                     PerturbExtras::Disable);
InstantiateCopyPerturbationResultsLA(HDRFloat<float>,
                                     HDRFloat<double>,
                                     PerturbExtras::SimpleCompression,
                                     PerturbExtras::SimpleCompression);
InstantiateCopyPerturbationResults(float, double, PerturbExtras::Disable, PerturbExtras::Disable);
InstantiateCopyPerturbationResultsNoLA(HDRFloat<float>,
                                       HDRFloat<double>,
                                       PerturbExtras::Disable,
                                       PerturbExtras::Disable);
InstantiateCopyPerturbationResultsNoLA(float,
                                       HDRFloat<float>,
                                       PerturbExtras::Disable,
                                       PerturbExtras::Disable);

InstantiateCopyPerturbationResultsNoLA(float, double, PerturbExtras::Bad, PerturbExtras::Bad);
InstantiateCopyPerturbationResultsNoLA(CudaDblflt<MattDblflt>,
                                       double,
                                       PerturbExtras::Bad,
                                       PerturbExtras::Bad);
InstantiateCopyPerturbationResultsNoLA(float, HDRFloat<float>, PerturbExtras::Bad, PerturbExtras::Bad);
InstantiateCopyPerturbationResultsNoLA(HDRFloat<float>,
                                       HDRFloat<double>,
                                       PerturbExtras::Bad,
                                       PerturbExtras::Bad);
InstantiateCopyPerturbationResultsNoLA(double, HDRFloat<double>, PerturbExtras::Bad, PerturbExtras::Bad);

template <typename IterType, class T, PerturbExtras PExtras>
template <typename OtherT, PerturbExtras OtherBad>
void
PerturbationResults<IterType, T, PExtras>::CopySettingsWithoutOrbit(
    const PerturbationResults<IterType, OtherT, OtherBad> &other)
{

    this->m_OrbitX = other.GetHiX();
    this->m_OrbitY = other.GetHiY();
    this->m_ZoomFactor = other.GetHiZoomFactor();
    m_OrbitXStr = other.GetHiXStr();
    m_OrbitYStr = other.GetHiYStr();
    m_ZoomFactorStr = other.GetZoomFactorStr();
    if constexpr (std::is_same_v<T, OtherT>) {
        m_OrbitXLow = other.GetOrbitXLow();
        m_OrbitYLow = other.GetOrbitYLow();
        m_ZoomFactorLow = other.GetZoomFactorLow();
    } else {
        // Imagina starts its recurrence from the original binary64 center.
        m_OrbitXLow = T{this->m_OrbitX};
        m_OrbitYLow = T{this->m_OrbitY};
        m_ZoomFactorLow = T{this->m_ZoomFactor};
    }
    m_MaxRadius = static_cast<T>(other.GetMaxRadius());
    SetMaxIterationsSaturate<IterType>(other.GetMaxIterations());
    m_PeriodMaybeZero = other.GetPeriodMaybeZero();
    m_CompressionErrorExp = other.GetCompressionErrorExp();
    m_IntermediateCompressionErrorExp = other.GetIntermediateCompressionErrorExp();
    m_RefOrbitOptions = other.GetRefOrbitOptions();
    m_BaseFilename = GenBaseFilename(m_GenerationNumber);
    m_MetaFileHandle = FractalShark::Platform::InvalidHandle;

    m_Lossless.reset();
    m_ExactSource = other.HasExactSource() && PExtras == PerturbExtras::Disable;
    m_FullOrbit = {};                // Note: not copied
    m_UncompressedItersInOrbit = {}; // Note: not copied

    // compression - don't copy LA data.  Regenerate if needed.
    m_LaReference = nullptr;

    m_AuthoritativePrecisionInBits = other.m_AuthoritativePrecisionInBits;
    m_ReferencePrecisionKey = other.m_ReferencePrecisionKey;

    // Not supported
    m_ReuseX = {};
    m_ReuseY = {};
    m_ReuseAllocations = nullptr;

    m_BenchmarkOrbit = other.m_BenchmarkOrbit;

    m_DeltaPrecisionCached = other.m_DeltaPrecisionCached;
    m_ExtraPrecisionCached = other.m_ExtraPrecisionCached;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::RecreateFullOrbitVector(size_t overrideViewsize)
{

    // This is a specific scenario: we support a very large temp file for Imagina orbit
    // decompression.
    m_FullOrbit = {AddPointOptions::EnableWithoutSave,
                   GenFilename(GrowableVectorTypes::GPUReferenceIter).c_str(),
                   overrideViewsize};
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::WriteMetadata() const
requires(PExtras != PerturbExtras::MaxCompression)
{

    // In this case, we want to close and delete the file if it's open.
    // The code after this function will open the new file for delete.
    CloseMetaFileIfOpen();

    std::ofstream metafile(FractalShark::Platform::ToFsPath(GenFilename(GrowableVectorTypes::Metadata)),
                           std::ios::binary);
    if (!metafile.is_open()) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Failed to open file for writing 2";
        return;
    }

    // Write a version number
    metafile << Version << std::endl;

    metafile << GetCompressedOrUncompressedOrbitSize() << std::endl;

    if constexpr (std::is_same<IterType, uint32_t>::value) {
        metafile << "uint32_t" << std::endl;
    } else if constexpr (std::is_same<IterType, uint64_t>::value) {
        metafile << "uint64_t" << std::endl;
    } else {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Invalid size.";
        return;
    }

    if constexpr (std::is_same<T, float>::value) {
        metafile << "float" << std::endl;
    } else if constexpr (std::is_same<T, CudaDblflt<MattDblflt>>::value) {
        metafile << "CudaDblflt<MattDblflt>" << std::endl;
    } else if constexpr (std::is_same<T, double>::value) {
        metafile << "double" << std::endl;
    } else if constexpr (std::is_same<T, HDRFloat<float>>::value) {
        metafile << "HDRFloat<float>" << std::endl;
    } else if constexpr (std::is_same<T, HDRFloat<CudaDblflt<MattDblflt>>>::value) {
        metafile << "HDRFloat<CudaDblflt<MattDblflt>>" << std::endl;
    } else if constexpr (std::is_same<T, HDRFloat<double>>::value) {
        metafile << "HDRFloat<double>" << std::endl;
    } else {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Invalid type.";
        return;
    }

    if constexpr (PExtras == PerturbExtras::Bad) {
        metafile << "PerturbExtras::Bad" << std::endl;
    } else if constexpr (PExtras == PerturbExtras::SimpleCompression) {
        metafile << "PerturbExtras::SimpleCompression" << std::endl;
    } else if constexpr (PExtras == PerturbExtras::Disable) {
        metafile << "PerturbExtras::Disable" << std::endl;
    } else {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Invalid bad.";
        return;
    }

    metafile << "PrecisionInBits: " << this->m_OrbitX.precisionInBits() << std::endl;
    metafile << "HighPrecisionReal: " << HdrToString<true>(this->m_OrbitX) << std::endl;
    metafile << "PrecisionInBits: " << this->m_OrbitY.precisionInBits() << std::endl;
    metafile << "HighPrecisionImaginary: " << HdrToString<true>(this->m_OrbitY) << std::endl;
    metafile << "PrecisionInBits: " << this->m_ZoomFactor.precisionInBits() << std::endl;
    metafile << "HighPrecisionZoomFactor: " << HdrToString<true>(this->m_ZoomFactor) << std::endl;
    metafile << "LowPrecisionReal: " << HdrToString<true>(m_OrbitXLow) << std::endl;
    metafile << "LowPrecisionImaginary: " << HdrToString<true>(m_OrbitYLow) << std::endl;
    metafile << "LowPrecisionZoomFactor: " << HdrToString<true>(m_ZoomFactorLow) << std::endl;
    metafile << "MaxRadius: " << HdrToString<true>(m_MaxRadius) << std::endl;
    // don't bother with m_MaxRadiusHigh
    metafile << "MaxIterationsPerPixel: " << this->GetMaxIterations() << std::endl;
    metafile << "Period: " << m_PeriodMaybeZero << std::endl;
    metafile << "CompressionErrorExponent_exp2: " << m_CompressionErrorExp << std::endl;
    metafile << "IntermediateCompressionErrorExponent_exp2: " << m_IntermediateCompressionErrorExp
             << std::endl;
    metafile << "UncompressedIterationsInOrbit: " << GetCountOrbitEntries() << std::endl;
    metafile << "ExactSource: " << static_cast<int>(m_ExactSource) << std::endl;
    metafile << "Lossless: " << static_cast<int>(m_Lossless != nullptr) << std::endl;
    if (m_Lossless)
        m_Lossless->WriteMetadata(metafile);

    if constexpr (Introspection::TestPExtras<PExtras>::value) {
        if (m_LaReference != nullptr && m_LaReference->IsValid()) {
            bool ret = m_LaReference->WriteMetadata(metafile);
            if (!ret) {
                FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Failed to write LA metadata.";
                return;
            }
        }
    }

    metafile.close();

    MaybeOpenMetaFileForDelete();
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::MaybeOpenMetaFileForDelete() const
{
    // This call can fail but that should be OK
    if (GetRefOrbitOptions() == AddPointOptions::EnableWithoutSave &&
        m_MetaFileHandle == FractalShark::Platform::InvalidHandle) {

        m_MetaFileHandle = FractalShark::Platform::FileOpenDeleteOnClose(
            GenFilename(GrowableVectorTypes::Metadata).c_str());
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
bool
PerturbationResults<IterType, T, PExtras>::ReadMetadata()
requires Introspection::TestPExtras<PExtras>::value
{

    std::ifstream metafile(FractalShark::Platform::ToFsPath(GenFilename(GrowableVectorTypes::Metadata)),
                           std::ios::binary);
    if (!metafile.is_open()) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Failed to open file for reading 1";
        metafile.close();
        return false;
    }

    // Read version number
    std::string version;
    metafile >> version;
    if (version != Version) {
        metafile.close();
        return false;
    }

    size_t sz;
    metafile >> sz;

    bool typematch1 = false;
    bool typematch2 = false;
    bool typematch3 = false;
    {
        std::string typestr;
        metafile >> typestr;

        if (typestr == "uint32_t") {
            if constexpr (std::is_same<IterType, uint32_t>::value) {
                typematch1 = true;
            }
        } else if (typestr == "uint64_t") {
            if constexpr (std::is_same<IterType, uint64_t>::value) {
                typematch1 = true;
            }
        } else {
            FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Invalid size.";
            metafile.close();
            return false;
        }
    }

    {
        std::string tstr;
        metafile >> tstr;

        if (tstr == "float") {
            if constexpr (std::is_same<T, float>::value) {
                typematch2 = true;
            }
        } else if (tstr == "CudaDblflt<MattDblflt>") {
            if constexpr (std::is_same<T, CudaDblflt<MattDblflt>>::value) {
                typematch2 = true;
            }
        } else if (tstr == "double") {
            if constexpr (std::is_same<T, double>::value) {
                typematch2 = true;
            }
        } else if (tstr == "HDRFloat<float>") {
            if constexpr (std::is_same<T, HDRFloat<float>>::value) {
                typematch2 = true;
            }
        } else if (tstr == "HDRFloat<CudaDblflt<MattDblflt>>") {
            if constexpr (std::is_same<T, HDRFloat<CudaDblflt<MattDblflt>>>::value) {
                typematch2 = true;
            }
        } else if (tstr == "HDRFloat<double>") {
            if constexpr (std::is_same<T, HDRFloat<double>>::value) {
                typematch2 = true;
            }
        } else {
            FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Invalid type.";
            metafile.close();
            return false;
        }
    }

    {
        std::string badstr;
        metafile >> badstr;

        if (badstr == "PerturbExtras::Bad") {
            if constexpr (PExtras == PerturbExtras::Bad) {
                typematch3 = true;
            }
        } else if (badstr == "PerturbExtras::SimpleCompression") {
            if constexpr (PExtras == PerturbExtras::SimpleCompression) {
                typematch3 = true;
            }
        } else if (badstr == "PerturbExtras::Disable") {
            if constexpr (PExtras == PerturbExtras::Disable) {
                typematch3 = true;
            }
        } else {
            FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Invalid bad 2.";
            metafile.close();
            return false;
        }
    }

    if (!typematch1 || !typematch2 || !typematch3) {
        metafile.close();
        return false;
    }

    std::string descriptorJunk;

    {
        uint32_t prec;
        metafile >> descriptorJunk;
        metafile >> prec;

        MPIRPrecision p{prec};

        std::string shiX;
        metafile >> descriptorJunk;
        metafile >> shiX;

        this->m_OrbitX.precisionInBits(prec);
        this->m_OrbitX = HighPrecision{shiX};
        m_OrbitXStr = shiX;
    }

    {
        uint32_t prec;
        metafile >> descriptorJunk;
        metafile >> prec;

        MPIRPrecision p{prec};

        std::string shiY;
        metafile >> descriptorJunk;
        metafile >> shiY;

        this->m_OrbitY.precisionInBits(prec);
        this->m_OrbitY = HighPrecision{shiY};
        m_OrbitYStr = shiY;
    }

    {
        uint32_t prec;
        metafile >> descriptorJunk;
        metafile >> prec;

        MPIRPrecision p{prec};

        std::string shiZ;
        metafile >> descriptorJunk;
        metafile >> shiZ;

        this->m_ZoomFactor.precisionInBits(prec);
        this->m_ZoomFactor = HighPrecision{shiZ};
        m_ZoomFactorStr = shiZ;
    }

    HdrFromIfStream<true, T, SubType>(m_OrbitXLow, metafile);
    HdrFromIfStream<true, T, SubType>(m_OrbitYLow, metafile);
    HdrFromIfStream<true, T, SubType>(m_ZoomFactorLow, metafile);

    HdrFromIfStream<true, T, SubType>(m_MaxRadius, metafile);

    {
        std::string maxIterationsStr;
        metafile >> descriptorJunk;
        metafile >> maxIterationsStr;

        IterTypeFull maxIterationsFull = std::stoll(maxIterationsStr);
        SetMaxIterationsSaturate<IterType>(maxIterationsFull);
    }

    {
        std::string periodMaybeZeroStr;
        metafile >> descriptorJunk;
        metafile >> periodMaybeZeroStr;
        m_PeriodMaybeZero = (IterType)std::stoll(periodMaybeZeroStr);
    }

    {
        std::string compressionErrorStr;
        metafile >> descriptorJunk;
        metafile >> compressionErrorStr;
        m_CompressionErrorExp = static_cast<int32_t>(std::stoll(compressionErrorStr));
    }

    {
        std::string intermediateCompressionErrorStr;
        metafile >> descriptorJunk;
        metafile >> intermediateCompressionErrorStr;
        m_IntermediateCompressionErrorExp =
            static_cast<int32_t>(std::stoll(intermediateCompressionErrorStr));
    }

    {
        std::string uncompressedItersInOrbitStr;
        metafile >> descriptorJunk;
        metafile >> uncompressedItersInOrbitStr;
        m_UncompressedItersInOrbit = (IterType)std::stoll(uncompressedItersInOrbitStr);
    }

    // HDR readers leave std::hex set for the component words. All sizes
    // and offsets in the reference directory are written in decimal.
    unsigned exact{}, encoded{};
    if (!(metafile >> std::dec >> descriptorJunk >> exact) || descriptorJunk != "ExactSource:" ||
        exact > 1 || (exact && PExtras != PerturbExtras::Disable))
        return false;
    m_ExactSource = exact != 0;
    if (!(metafile >> descriptorJunk >> encoded) || descriptorJunk != "Lossless:" || encoded > 1)
        return false;
    if (encoded) {
        if constexpr (CanStoreLossless) {
            m_Lossless = Lossless::Orbit::Open(metafile,
                                               TemplateHelpers::IsHDR,
                                               Lossless::SingleSource<T>,
                                               m_UncompressedItersInOrbit,
                                               GenFilename(GrowableVectorTypes::GPUReferenceIter));
            if (!m_Lossless || m_Lossless->PhysicalCount() != sz)
                return false;
        } else {
            return false;
        }
    }
    MapExistingFiles();

    if (m_LaReference != nullptr) {
        // LA generation can allocate backing files and then determine that the
        // short/escaping orbit has no useful LA table. WriteMetadata deliberately
        // omits LA metadata in that case. Keep the valid orbit on reload instead
        // of trying to parse nonexistent LA fields (which throws from stoll).
        // This changes neither the native format nor reference flush semantics.
        metafile >> std::ws;
        if (metafile.peek() == std::char_traits<char>::eof()) {
            m_LaReference = nullptr;
        } else if (!m_LaReference->ReadMetadata(metafile, m_UncompressedItersInOrbit)) {
            m_LaReference = nullptr;
            return false;
        }

        if (m_LaReference != nullptr && !m_LaReference->IsValid()) {
            m_LaReference = nullptr;
        }
    }

    // Sometimes the mapped file is a bit bigger.  Just set it to the right
    // number of elements.
    if (!m_Lossless)
        m_FullOrbit.MutableResize(sz, sz);

    metafile.close();
    return true;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::InitReused()
{
    HighPrecision Zero{};

    // assert(RequiresReuse());
    Zero.precisionInBits(AuthoritativeReuseExtraPrecisionInBits);

    m_ReuseX.push_back(Zero);
    m_ReuseY.push_back(Zero);
    m_ReuseIndices.push_back(0);
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::InitResults(RefOrbitCalc::ReuseMode Reuse,
                                                       const HighPrecision &cx,
                                                       const HighPrecision &cy,
                                                       const HighPrecision & /*minX*/, // TODO
                                                       const HighPrecision &minY,
                                                       const HighPrecision & /*maxX*/,
                                                       const HighPrecision &maxY,
                                                       IterType NumIterations,
                                                       size_t GuessReserveSize)
{

    auto delta = maxY - minY;
    const T radiusY{T{delta} / T{2.0f}};

    InitResults(Reuse, cx, cy, radiusY, NumIterations, GuessReserveSize);
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::InitResults(RefOrbitCalc::ReuseMode Reuse,
                                                       const HighPrecision &cx,
                                                       const HighPrecision &cy,
                                                       const T &radiusY,
                                                       IterType NumIterations,
                                                       size_t GuessReserveSize)
{

    HighPrecision zoomFactor{radiusY};
    // A valid deep viewport can round to zero in an explicitly selected fixed-range
    // orbit type. MPIR raises a hardware divide fault on zero, so reject the request
    // before taking the reciprocal. Clamping the radius would change the viewport.
    if (mpf_sgn(*zoomFactor.backendRaw()) <= 0) {
        throw FractalSharkSeriousException(
            "The reference radius is not positive in the selected format. Use an HDR orbit.");
    }
    m_BenchmarkOrbit.StartTimer();
    zoomFactor = HighPrecision{2} / zoomFactor;
    std::string zoomFactorStr = zoomFactor.str();

    this->m_OrbitX = cx;
    this->m_OrbitY = cy;
    this->m_ZoomFactor = zoomFactor;
    m_OrbitXStr = HdrToString<false>(cx);
    m_OrbitYStr = HdrToString<false>(cy);
    m_ZoomFactorStr = zoomFactorStr;
    m_OrbitXLow = T{cx};
    m_OrbitYLow = T{cy};
    m_ZoomFactorLow = T{zoomFactor};
    m_MaxRadius = radiusY;

    HdrReduce(m_MaxRadius);

    SetMaxIterations<IterType>(NumIterations + 1); // +1 for push_back(0) below

    const size_t ReserveSize = (GuessReserveSize != 0) ? GuessReserveSize : 1'000'000;

    // The compressed writer starts with the exact same z0 representation
    // as the ordinary vector, including the HDR zero exponents.
    if (!m_Lossless) {
        if (GetRefOrbitOptions() == AddPointOptions::EnableWithoutSave &&
            ReserveSize > m_FullOrbit.GetGrowthLimitBytes() / sizeof(GPUReferenceIter<T, PExtras>)) {
            RecreateFullOrbitVector(InterchangeMappingBytes<GPUReferenceIter<T, PExtras>>(ReserveSize));
        }
        m_FullOrbit.MutableResize(ReserveSize, 0);
        m_FullOrbit.PushBack({});
    } else if constexpr (CanStoreLossless) {
        m_Lossless->Append(Lossless::Sample::Capture(T{}, T{}));
    }
    m_UncompressedItersInOrbit = 1;

    if (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
        Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
        Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
        Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

        m_AuthoritativePrecisionInBits = PrecisionCalculator::GetPrecision(radiusY, radiusY, true);
        m_ReuseX.reserve(ReserveSize);
        m_ReuseY.reserve(ReserveSize);
        m_ReuseAllocations = nullptr;
    } else if (Reuse == RefOrbitCalc::ReuseMode::DontSaveForReuse) {
        m_AuthoritativePrecisionInBits = 0;
    }

    m_LaReference = nullptr;
}

template <typename IterType, class T, PerturbExtras PExtras>
uint64_t
PerturbationResults<IterType, T, PExtras>::GetBenchmarkOrbit() const
{
    return m_BenchmarkOrbit.GetDeltaInMs();
}

template <typename IterType, class T, PerturbExtras PExtras>
template <RefOrbitCalc::ReuseMode Reuse>
void
PerturbationResults<IterType, T, PExtras>::CompleteResults(std::unique_ptr<ThreadMemory> allocatorIfAny)
{
    if (m_Lossless)
        m_Lossless->Seal();
    else
        m_FullOrbit.Trim();

    if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
        // m_ReuseX.shrink_to_fit();
        // m_ReuseY.shrink_to_fit();
        m_ReuseAllocations = std::move(allocatorIfAny);
    }

    m_BenchmarkOrbit.StopTimer();
}

// Instantiate CompleteResults for all types
#define InstantiateCompleteResults(T, PExtras)                                                          \
    template void PerturbationResults<uint32_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse1>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint32_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse2>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint32_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse3>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint32_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse4>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint32_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::DontSaveForReuse>(std::unique_ptr<ThreadMemory>);                      \
    template void PerturbationResults<uint64_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse1>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint64_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse2>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint64_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse3>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint64_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::SaveForReuse4>(std::unique_ptr<ThreadMemory>);                         \
    template void PerturbationResults<uint64_t, T, PExtras>::CompleteResults<                           \
        RefOrbitCalc::ReuseMode::DontSaveForReuse>(std::unique_ptr<ThreadMemory>)

InstantiateCompleteResults(float, PerturbExtras::Disable);
InstantiateCompleteResults(float, PerturbExtras::Bad);
InstantiateCompleteResults(float, PerturbExtras::SimpleCompression);
InstantiateCompleteResults(float, PerturbExtras::MaxCompression);

InstantiateCompleteResults(CudaDblflt<MattDblflt>, PerturbExtras::Disable);
InstantiateCompleteResults(CudaDblflt<MattDblflt>, PerturbExtras::Bad);
InstantiateCompleteResults(CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression);

InstantiateCompleteResults(double, PerturbExtras::Disable);
InstantiateCompleteResults(double, PerturbExtras::Bad);
InstantiateCompleteResults(double, PerturbExtras::SimpleCompression);
InstantiateCompleteResults(double, PerturbExtras::MaxCompression);

InstantiateCompleteResults(HDRFloat<float>, PerturbExtras::Disable);
InstantiateCompleteResults(HDRFloat<float>, PerturbExtras::Bad);
InstantiateCompleteResults(HDRFloat<float>, PerturbExtras::SimpleCompression);
InstantiateCompleteResults(HDRFloat<float>, PerturbExtras::MaxCompression);

InstantiateCompleteResults(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable);
InstantiateCompleteResults(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad);
InstantiateCompleteResults(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::SimpleCompression);

InstantiateCompleteResults(HDRFloat<double>, PerturbExtras::Disable);
InstantiateCompleteResults(HDRFloat<double>, PerturbExtras::Bad);
InstantiateCompleteResults(HDRFloat<double>, PerturbExtras::SimpleCompression);
InstantiateCompleteResults(HDRFloat<double>, PerturbExtras::MaxCompression);

template <typename IterType, class T, PerturbExtras PExtras>
size_t
PerturbationResults<IterType, T, PExtras>::GetCompressedOrUncompressedOrbitSize() const
{
    if (m_Lossless)
        return m_Lossless->PhysicalCount();

    if constexpr (PExtras == PerturbExtras::SimpleCompression) {
        assert(m_FullOrbit.GetSize() <= m_UncompressedItersInOrbit);
    } else {
        assert(m_FullOrbit.GetSize() == m_UncompressedItersInOrbit);
    }

    return m_FullOrbit.GetSize();
}

template <typename IterType, class T, PerturbExtras PExtras>
size_t
PerturbationResults<IterType, T, PExtras>::GetCompressedOrbitSize() const
requires(PExtras == PerturbExtras::SimpleCompression || PExtras == PerturbExtras::MaxCompression)
{

    assert(m_FullOrbit.GetSize() <= m_UncompressedItersInOrbit);
    return m_FullOrbit.GetSize();
}

template <typename IterType, class T, PerturbExtras PExtras>
IterType
PerturbationResults<IterType, T, PExtras>::GetCountOrbitEntries() const
{
    if (m_Lossless) {
        assert(m_Lossless->Count() == m_UncompressedItersInOrbit);
        return m_UncompressedItersInOrbit;
    }
    if constexpr (PExtras == PerturbExtras::SimpleCompression ||
                  PExtras == PerturbExtras::MaxCompression) {
        assert(m_FullOrbit.GetSize() <= m_UncompressedItersInOrbit);
    } else {
        assert(m_FullOrbit.GetSize() == m_UncompressedItersInOrbit);
    }

    return m_UncompressedItersInOrbit;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::AddUncompressedIteration(GPUReferenceIter<T, PExtras> result)
requires(PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::Bad)
{

    static_assert(PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::Bad, "!");

    if constexpr (CanStoreLossless) {
        if (m_Lossless) {
            m_Lossless->Append(Lossless::Sample::Capture(result.x, result.y));
            ++m_UncompressedItersInOrbit;
            return;
        }
    }
    m_FullOrbit.PushBack(result);
    ++m_UncompressedItersInOrbit;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::AddUncompressedIterationsBulk(
    const GPUReferenceIter<T, PExtras> *iters, IterType count)
requires(PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::Bad)
{
    static_assert(PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::Bad, "!");

    for (size_t i = 0; i < count; ++i)
        AddUncompressedIteration(iters[i]);
}

template <typename IterType, class T, PerturbExtras PExtras>
const GPUReferenceIter<T, PExtras> *
PerturbationResults<IterType, T, PExtras>::GetOrbitData() const
{
    return m_FullOrbit.GetData();
}

template <typename IterType, class T, PerturbExtras PExtras>
const std::string &
PerturbationResults<IterType, T, PExtras>::GetHiXStr() const
{
    return m_OrbitXStr;
}

template <typename IterType, class T, PerturbExtras PExtras>
const std::string &
PerturbationResults<IterType, T, PExtras>::GetHiYStr() const
{
    return m_OrbitYStr;
}

template <typename IterType, class T, PerturbExtras PExtras>
const std::string &
PerturbationResults<IterType, T, PExtras>::GetZoomFactorStr() const
{
    return m_ZoomFactorStr;
}

template <typename IterType, class T, PerturbExtras PExtras>
T
PerturbationResults<IterType, T, PExtras>::GetOrbitXLow() const
{
    return m_OrbitXLow;
}

template <typename IterType, class T, PerturbExtras PExtras>
T
PerturbationResults<IterType, T, PExtras>::GetOrbitYLow() const
{
    return m_OrbitYLow;
}

template <typename IterType, class T, PerturbExtras PExtras>
T
PerturbationResults<IterType, T, PExtras>::GetZoomFactorLow() const
{
    return m_ZoomFactorLow;
}

template <typename IterType, class T, PerturbExtras PExtras>
T
PerturbationResults<IterType, T, PExtras>::GetMaxRadius() const
{
    return m_MaxRadius;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::SetBad(bool bad)
requires(PExtras == PerturbExtras::Bad)
{

    m_FullOrbit.Back().bad = bad;
}

template <typename IterType, class T, PerturbExtras PExtras>
uint64_t
PerturbationResults<IterType, T, PExtras>::GetAuthoritativePrecisionInBits() const
{
    return m_AuthoritativePrecisionInBits;
}

template <typename IterType, class T, PerturbExtras PExtras>
IterType
PerturbationResults<IterType, T, PExtras>::GetPeriodMaybeZero() const
{
    return m_PeriodMaybeZero;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::SetPeriodMaybeZero(IterType period)
{
    FractalShark::Log::LogLine(__FILE__, __LINE__) << "Setting period maybe zero to period " << period;
    m_PeriodMaybeZero = period;
}

template <typename IterType, class T, PerturbExtras PExtras>
int32_t
PerturbationResults<IterType, T, PExtras>::GetCompressionErrorExp() const
{
    return m_CompressionErrorExp;
}

template <typename IterType, class T, PerturbExtras PExtras>
int32_t
PerturbationResults<IterType, T, PExtras>::GetIntermediateCompressionErrorExp() const
{
    return m_IntermediateCompressionErrorExp;
}

template <typename IterType, class T, PerturbExtras PExtras>
AddPointOptions
PerturbationResults<IterType, T, PExtras>::GetRefOrbitOptions() const
{
    return m_RefOrbitOptions;
}

template <typename IterType, class T, PerturbExtras PExtras>
size_t
PerturbationResults<IterType, T, PExtras>::GetReuseSize() const
{
    assert(m_ReuseX.size() == m_ReuseY.size());
    return m_ReuseX.size();
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::AddUncompressedReusedEntry(HighPrecision x,
                                                                      HighPrecision y,
                                                                      IterTypeFull index)
{

    m_ReuseX.push_back(std::move(x));
    m_ReuseY.push_back(std::move(y));
    m_ReuseIndices.push_back(index);
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::AddUncompressedReusedEntry(const mpf_t x,
                                                                      const mpf_t y,
                                                                      IterTypeFull index)
{

    // This may be a perf problem if we have a lot of calls here.
    // This is a full copy.
    AddUncompressedReusedEntry(HighPrecision{x}, HighPrecision{y}, index);
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::AddUncompressedRebase(IterTypeFull i, IterTypeFull index)
{

    if (!m_Rebases.empty() && m_Rebases[m_Rebases.size() - 1] > index) {
        m_Rebases[m_Rebases.size() - 1] = i;
    } else {
        m_Rebases.push_back(i);
    }
}

// Take references to pointers to avoid copying.
// Set the pointers to point at the specified index.
template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::GetCompressedReuseEntries(
    IntermediateRuntimeDecompressor<IterType, T, PExtras> &PerThreadCompressionHelper,
    size_t uncompressed_index,
    const mpf_t *&x,
    const mpf_t *&y) const
{

    PerThreadCompressionHelper.GetReuseEntries(uncompressed_index, x, y);
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::GetMaxCompressedReuseEntries(
    IntermediateMaxRuntimeDecompressor<IterType, T, PExtras> &PerThreadCompressionHelper,
    size_t uncompressed_index,
    const mpf_t *&x,
    const mpf_t *&y) const
{

    PerThreadCompressionHelper.GetReuseEntries(uncompressed_index, x, y);
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::GetUncompressedReuseEntries(size_t uncompressed_index,
                                                                       const mpf_t *&x,
                                                                       const mpf_t *&y) const
{

    x = m_ReuseX[uncompressed_index].backendRaw();
    y = m_ReuseY[uncompressed_index].backendRaw();
}

// For reference:
// Used:
//   https://code.mathr.co.uk/fractal-bits/tree/HEAD:/mandelbrot-reference-compression
//   https://fractalforums.org/fractal-mathematics-and-new-theories/28/reference-compression/5142
// as a reference for the compression algorithm.
template <typename IterType, class T, PerturbExtras PExtras>
std::unique_ptr<PerturbationResults<IterType, T, PerturbExtras::SimpleCompression>>
PerturbationResults<IterType, T, PExtras>::Compress(int32_t compressionErrorExpParam,
                                                    size_t newGenerationNumber) const
requires(PExtras == PerturbExtras::Disable && !Introspection::IsTDblFlt<T>())
{

    const auto Two = T{2.0f};

    // Note: the compression error used here is 10^compressionErrorExpParam.
    // We're using a regular norm rather than Chebyshev.
    m_CompressionErrorExp = compressionErrorExpParam;
    auto compErr = std::pow(10, m_CompressionErrorExp);
    const auto CompressionError = static_cast<T>(compErr);

    auto compressed =
        std::make_unique<PerturbationResults<IterType, T, PerturbExtras::SimpleCompression>>(
            GetRefOrbitOptions(), newGenerationNumber);
    compressed->CopySettingsWithoutOrbit(*this);
    compressed->m_UncompressedItersInOrbit = GetCountOrbitEntries();

    assert(GetCountOrbitEntries() > 1);

    RuntimeDecompressor reader{*this};
    T zx{}, zy{};
    for (size_t i = 0; i < GetCountOrbitEntries(); ++i) {
        T x, y;
        GetComplex(reader, i, x, y);
        auto errX = zx - x;
        auto errY = zy - y;

        auto normZ = x * x + y * y;
        HdrReduce(normZ);

        auto err = (errX * errX + errY * errY) * CompressionError;
        HdrReduce(err);

        if (HdrCompareToBothPositiveReducedGE(err, normZ)) {
            zx = x;
            zy = y;

            compressed->m_FullOrbit.PushBack({x, y, i});
        }

        auto oldX = zx;
        zx = zx * zx - zy * zy + m_OrbitXLow;
        HdrReduce(zx);
        zy = Two * oldX * zy + m_OrbitYLow;
        HdrReduce(zy);
    }

    return compressed;
}

template <typename IterType, class T, PerturbExtras PExtras>
std::unique_ptr<PerturbationResults<IterType, T, PerturbExtras::Disable>>
PerturbationResults<IterType, T, PExtras>::Decompress(size_t newGenerationNumber) const
requires(PExtras == PerturbExtras::SimpleCompression && !Introspection::IsTDblFlt<T>())
{

    const auto &compressed_orb = m_FullOrbit;
    auto decompressed = std::make_unique<PerturbationResults<IterType, T, PerturbExtras::Disable>>(
        GetRefOrbitOptions(), newGenerationNumber);
    decompressed->CopySettingsWithoutOrbit(*this);
    const auto targetUncompressedIters = GetCountOrbitEntries();
    assert(decompressed->m_UncompressedItersInOrbit == 0);

    T zx{};
    T zy{};

    size_t compressed_index = 0;

    for (size_t i = 0; i < targetUncompressedIters; i++) {
        if (compressed_index < compressed_orb.GetSize() &&
            compressed_orb[compressed_index].u.f.CompressionIndex == i) {
            zx = compressed_orb[compressed_index].x;
            zy = compressed_orb[compressed_index].y;
            compressed_index++;
        } else {
            auto zx_old = zx;
            zx = zx * zx - zy * zy + m_OrbitXLow;
            HdrReduce(zx);
            zy = T{2.0f} * zx_old * zy + m_OrbitYLow;
            HdrReduce(zy);
        }

        decompressed->AddUncompressedIteration({zx, zy});
    }

    return decompressed;
}

// For reference:
// Used:
//   https://code.mathr.co.uk/fractal-bits/tree/HEAD:/mandelbrot-reference-compression
//   https://fractalforums.org/fractal-mathematics-and-new-theories/28/reference-compression/5142
// as a reference for the compression algorithm.
template <typename IterType, class T, PerturbExtras PExtras>
std::unique_ptr<PerturbationResults<IterType, T, PerturbExtras::SimpleCompression>>
PerturbationResults<IterType, T, PExtras>::CompressMax(int32_t compressionErrorExpParam,
                                                       size_t newGenerationNumber,
                                                       bool includeDummy) const
requires(!Introspection::IsTDblFlt<T>())
{
    return CompressMaxAs<T>(compressionErrorExpParam, newGenerationNumber, includeDummy, nullptr);
}

namespace {

template <typename IterType, class T>
void
WriteImaginaReferenceHeader(
    std::ostream &out,
    const PerturbationResults<IterType, T, PerturbExtras::SimpleCompression> &reference,
    CompressToDisk format)
{
    const auto &x = reference.GetHiX();
    const auto &y = reference.GetHiY();
    const Imagina::HRReal precision{-static_cast<int64_t>(x.precisionInBits()), 2};
    const Imagina::ReferenceTrivialContent content{
        precision, {}, Imagina::HRReal{reference.GetMaxRadius()}};
    out.write(reinterpret_cast<const char *>(&content), sizeof(content));

    // Imagina counts the last orbit index, excluding the initial zero.
    // Preserve its existing iteration-limit convention on both paths.
    Imagina::LAReferenceTrivialContent laContent{{static_cast<double>(x), static_cast<double>(y)},
                                                 reference.GetCountOrbitEntries() - 1,
                                                 reference.GetMaxIterations() - 2,
                                                 false,
                                                 false,
                                                 reference.GetPeriodMaybeZero() != 0,
                                                 false,
                                                 {},
                                                 {}};
    if (format == CompressToDisk::ExactImagina) {
        // The CRC covers the native preview, including the alignment gap
        // after its four bools. Do not hash indeterminate stack bytes.
        constexpr size_t flagsEnd = offsetof(Imagina::LAReferenceTrivialContent, UseAT) + sizeof(bool);
        constexpr size_t atStart = offsetof(Imagina::LAReferenceTrivialContent, AT);
        static_assert(flagsEnd <= atStart);
        auto *bytes = reinterpret_cast<std::byte *>(&laContent);
        std::fill(bytes + flagsEnd, bytes + atStart, std::byte{});
    }
    out.write(reinterpret_cast<const char *>(&laContent), sizeof(laContent));
}

} // namespace

template <typename IterType, class T, PerturbExtras PExtras>
size_t
PerturbationResults<IterType, T, PExtras>::WriteImaginaPreview(std::ostream &out,
                                                               int32_t error,
                                                               size_t generation,
                                                               const std::wstring &scratch) const
requires(CanStoreLossless)
{
    ImaginaPreviewScratch storage{scratch, GetCountOrbitEntries()};
    const auto preview = CompressMaxAs<PreviewType>(error, generation, false, &storage);
    WriteImaginaReferenceHeader(out, *preview, CompressToDisk::ExactImagina);
    preview->WriteImaginaArrays(out, {storage.Rebases.GetData(), storage.Rebases.GetSize()});
    return preview->GetCompressedOrbitSize();
}

template <typename IterType, class Source, PerturbExtras PExtras>
template <class T>
std::unique_ptr<PerturbationResults<IterType, T, PerturbExtras::SimpleCompression>>
PerturbationResults<IterType, Source, PExtras>::CompressMaxAs(int32_t compressionErrorExpParam,
                                                              size_t newGenerationNumber,
                                                              bool includeDummy,
                                                              ImaginaPreviewScratch *preview) const
{

    // The idea behind MaxIntermediateOrbitCompressor<IterType, T, PExtras>::MaybeAddCompressedIteration
    // is to use "max compression" on the intermediate orbit to limit memory usage.
    // Unfortunately, this is not working as expected.  Setting this value to true
    // produces a file that shows why.  During compression, we rely on most of the earlier
    // iterations to be present in memory.  If we keep it all in memory in order to
    // compress it, then the memory savings are lost.
    // Thus, MaxIntermediateOrbitCompressor<IterType, T, PExtras>::MaybeAddCompressedIteration
    // is fundamentally broken - it does not appear workable.
    static constexpr bool TrackJIndexesUsed = false;

    static constexpr bool TrackPathsTaken = false;

    const auto Two = T{2.0f};

    // Here we take the square root of the provided compression error.
    // We're using Chebyshev norm instead of regular Euclidean as with simple compression.
    // The export setting belongs to the new waypoint stream. Writing a
    // preview must leave the active reference's provenance unchanged.
    auto compErr = std::sqrt(std::pow(10, compressionErrorExpParam));
    const auto CompressionError = static_cast<T>(compErr);

    auto compressed =
        std::make_unique<PerturbationResults<IterType, T, PerturbExtras::SimpleCompression>>(
            GetRefOrbitOptions(), newGenerationNumber);
    compressed->CopySettingsWithoutOrbit(*this);
    compressed->m_CompressionErrorExp = compressionErrorExpParam;
    compressed->m_UncompressedItersInOrbit = GetCountOrbitEntries();

    assert(GetCountOrbitEntries() > 1);

    using Waypoint = GPUReferenceIter<T, PerturbExtras::SimpleCompression>;
    if (preview) {
        compressed->m_FullOrbit = {AddPointOptions::EnableWithoutSave,
                                   preview->Name.c_str(),
                                   InterchangeMappingBytes<Waypoint>(preview->Count)};
    }
    const auto addWaypoint = [&](const Waypoint &waypoint) {
        if (preview)
            preview->Append(compressed->m_FullOrbit, waypoint);
        else
            compressed->m_FullOrbit.PushBack(waypoint);
    };

    // Keep both cursors in the source representation. Only the two values
    // used by this predictor step are widened for Imagina's binary64 reader.
    const auto readSample =
        [this](RuntimeDecompressor<IterType, Source, PExtras> &reader, size_t index, T &x, T &y) {
            Source sourceX{}, sourceY{};
            this->GetComplex(reader, index, sourceX, sourceY);
            x = static_cast<T>(sourceX);
            y = static_cast<T>(sourceY);
        };

    auto normZ = [](T x, T y) -> T {
        // auto sampleNorm = x * x + y * y;
        auto sampleNorm = HdrMaxReduced(HdrAbs(x), HdrAbs(y));
        HdrReduce(sampleNorm);
        return sampleNorm;
    };

    auto normZTimesT = [](T x, T y, T t) -> T {
        // auto sampleNorm = (x * x + y * y) * t;
        auto sampleNorm = (HdrMaxReduced(HdrAbs(x), HdrAbs(y))) * t;
        HdrReduce(sampleNorm);
        return sampleNorm;
    };

    const auto threshold2 = CompressionError;
    T constant1{0x1.0p-4};
    HdrReduce(constant1);
    T constant2{(T)0x1.000001p0};
    HdrReduce(constant2);

    T zx{compressed->m_OrbitXLow};
    T zy{compressed->m_OrbitYLow};

    // Having two of these is critical for perf unless we make the cache in each bigger.
    RuntimeDecompressor<IterType, Source, PExtras> PerThreadCompressionHelperI{*this};
    RuntimeDecompressor<IterType, Source, PExtras> PerThreadCompressionHelperJ{*this};

    std::map<uint64_t, uint64_t> PathCounts;

    IterTypeFull i = 1;
    for (; i < GetCountOrbitEntries(); i++) {

        T outX, outY;
        readSample(PerThreadCompressionHelperI, i, outX, outY);
        const auto sampleNorm = normZ(outX, outY);

        if (HdrCompareToBothPositiveReducedLT(sampleNorm, constant1)) {
            zx = outX;
            zy = outY;

            addWaypoint({outX, outY, i, true});

            if constexpr (TrackPathsTaken) {
                PathCounts[__LINE__]++;
            }
            break;
        } else {
            auto err = normZTimesT(zx - outX, zy - outY, threshold2);

            if constexpr (TrackPathsTaken) {
                PathCounts[__LINE__]++;
            }

            if (HdrCompareToBothPositiveReducedGE(err, sampleNorm)) {
                // else if (std::norm(z - Z[i]) * Threshold2 > std::norm(Z[i]))
                zx = outX;
                zy = outY;

                addWaypoint({outX, outY, i, false});

                if constexpr (TrackPathsTaken) {
                    PathCounts[__LINE__]++;
                }
            }
        }

        // z = z * z + c;
        const auto oldX = zx;
        zx = zx * zx - zy * zy + compressed->m_OrbitXLow;
        HdrReduce(zx);
        zy = Two * oldX * zy + compressed->m_OrbitYLow;
        HdrReduce(zy);

        if constexpr (TrackPathsTaken) {
            PathCounts[__LINE__]++;
        }
    }

    T dzX{zx};
    T dzY{zy};
    IterTypeFull PrevWayPointIteration = i;

    // dz = (Z[0] * 2 + dz) * dz;
    // dzX + dzY * i = (Z[0].x + Z[0].y * i) * 2
    // 2 * z0x + 2 * z0y * i + zx + zy * i
    // x: 2 * z0x + zx
    // y: 2 * z0y + zy
    // dzX = [2*outXi*dzX+dzX*dzX?2*outYi*dzY-dzY*dzY]
    // dzY = [2*outXi*dzY+dzX*dzY+2*outYi*dzX+dzY*dzX]*i

    // dzX = Two * m_FullOrbit[0].x * dzX + dzX * dzX;
    // dzY = MinusTwo * m_FullOrbit[0].y * dzY - dzY * dzY;

    T outXi, outYi;
    T outXj, outYj;
    readSample(PerThreadCompressionHelperI, 0, outXi, outYi);

    const auto initialDeltaX = dzX;
    dzX = Two * outXi * dzX - Two * outYi * dzY + dzX * dzX - dzY * dzY;
    HdrReduce(dzX);
    dzY = Two * outXi * dzY + Two * outYi * initialDeltaX + Two * initialDeltaX * dzY;
    HdrReduce(dzY);

    i++;
    IterTypeFull j = 1;

    std::vector<IterTypeFull> JIndexes;

    if constexpr (TrackPathsTaken) {
        PathCounts[__LINE__]++;
    }

    for (; i < GetCountOrbitEntries(); i++, j++) {
        readSample(PerThreadCompressionHelperI, i, outXi, outYi);
        readSample(PerThreadCompressionHelperJ, j, outXj, outYj);

        if constexpr (TrackPathsTaken) {
            PathCounts[__LINE__]++;
        }

        // z = dz + Z[j] where m_FullOrbit[j] = Z[j]
        zx = dzX + outXj;
        zy = dzY + outYj;

        if constexpr (TrackJIndexesUsed) {
            JIndexes.push_back(j);
        }

        const auto originalNormZ = normZ(zx, zy);
        const auto originalNormDelta = normZTimesT(dzX, dzY, constant2);

        const auto err = normZTimesT(zx - outXi, zy - outYi, threshold2);

        const bool condition1 = j >= PrevWayPointIteration;
        const bool condition2 = HdrCompareToBothPositiveReducedGE(err, originalNormZ);

        if (condition1 || condition2) {
            PrevWayPointIteration = i;
            zx = outXi;
            zy = outYi;
            dzX = zx - outXj;
            dzY = zy - outYj;

            if constexpr (TrackPathsTaken) {
                PathCounts[__LINE__]++;
            }

            const auto sampleNorm = normZ(zx, zy);
            const auto deltaNorm = normZ(dzX, dzY);
            if (HdrCompareToBothPositiveReducedLT(sampleNorm, deltaNorm) || (i - j) * 4 < i) {
                dzX = zx;
                dzY = zy;
                j = 0;
                addWaypoint({dzX, dzY, i, true});

                if constexpr (TrackPathsTaken) {
                    PathCounts[__LINE__]++;
                }
            } else {
                addWaypoint({dzX, dzY, i, false});

                if constexpr (TrackPathsTaken) {
                    PathCounts[__LINE__]++;
                }
            }
        } else if (HdrCompareToBothPositiveReducedLT(originalNormZ, originalNormDelta)) {
            dzX = zx;
            dzY = zy;
            j = 0;

            if constexpr (TrackPathsTaken) {
                PathCounts[__LINE__]++;
            }

            // Only the latest rebase since the preceding waypoint survives.
            // The first loop always emits a waypoint before entering this loop.
            const auto last = compressed->m_FullOrbit.Back().u.f.CompressionIndex;
            if (!preview) {
                compressed->AddUncompressedRebase(i, last);
            } else if (preview->Rebases.GetSize() && preview->Rebases.Back() > last) {
                preview->Rebases.Back() = i;
            } else {
                preview->Append(preview->Rebases, i);
            }
        }

        // dz = (Z[j] * (long double) 2 + dz) * dz;
        // Using zx/zy here to indicate m_FullOrbit[j].x/m_FullOrbit[j].y
        // (dzX + dzY * i) = ((zx + zy * i) * 2 + (dzX + dzY * i)) * (dzX + dzY * i)
        // (dzX + dzY * i) = ((2 * zx + 2 * zy * i) + (dzX + dzY * i)) * (dzX + dzY * i)
        // (dzX + dzY * i) = (2 * zx + dzX + 2 * zy * i + dzY * i) * (dzX + dzY * i)
        //
        // dzX = (2 * zx + dzX) * dzX
        // dzX = 2 * zx * dzX + dzX * dzX
        //
        // dzY = (2 * zy * i + dzY * i) * dzY * i
        // dzY = -2 * zy * dzY - dzY * dzY

        // dzX = Two * m_FullOrbit[j].x * dzX + dzX * dzX;
        // HdrReduce(dzX);
        // dzY = MinusTwo * m_FullOrbit[j].y * dzY - dzY * dzY;
        // HdrReduce(dzY);

        // Reacquire index j because j changes above
        readSample(PerThreadCompressionHelperJ, j, outXj, outYj);

        // const auto initialDeltaX = dzX;
        // dzX = Two * outXi * dzX - Two * outYi * dzY + dzX * dzX - dzY * dzY;
        // HdrReduce(dzX);
        // dzY = Two * outXi * dzY + Two * outYi * initialDeltaX + Two * initialDeltaX * dzY;
        // HdrReduce(dzY);

        const auto previousDeltaX = dzX;
        dzX = Two * outXj * dzX - Two * outYj * dzY + dzX * dzX - dzY * dzY;
        HdrReduce(dzX);
        dzY = Two * outXj * dzY + Two * outYj * previousDeltaX + Two * previousDeltaX * dzY;
        HdrReduce(dzY);

        // auto oldX = zx;
        // zx = zx * zx - zy * zy + compressed->m_OrbitXLow;
        // HdrReduce(zx);
        // zy = Two * oldX * zy + compressed->m_OrbitYLow;
        // HdrReduce(zy);

        if constexpr (TrackPathsTaken) {
            PathCounts[__LINE__]++;
        }
    }

    if (includeDummy) {
        compressed->m_FullOrbit.PushBack({{}, {}, ~0ull, false});
        compressed->m_Rebases.push_back(~0ull);
    }

    if constexpr (TrackJIndexesUsed) {
        // Write out the vector to a text file
        std::ofstream myfile;
        myfile.open("j_indexes.txt");
        for (const auto &j : JIndexes) {
            myfile << j << std::endl;
        }
    }

    if constexpr (TrackPathsTaken) {
        // Write out the map to a text file
        std::ofstream myfile;

        // Append the generation number to the filename
        std::wstring filename = L"paths_taken_" + std::to_wstring(newGenerationNumber) + L".txt";

        myfile.open(FractalShark::Platform::ToFsPath(filename));
        for (const auto &[key, value] : PathCounts) {
            myfile << key << " " << value << std::endl;
        }
    }

    return compressed;
}

template <typename IterType, class T, PerturbExtras PExtras>
template <PerturbExtras PExtrasDest>
std::unique_ptr<PerturbationResults<IterType, T, PExtrasDest>>
PerturbationResults<IterType, T, PExtras>::DecompressMax(int32_t compressionErrorExpParam,
                                                         size_t newGenerationNumber) const
requires(PExtras == PerturbExtras::MaxCompression && !Introspection::IsTDblFlt<T>())
{

    // Show range of indices touched
    constexpr bool outputFile = false;

    // Just curious what this looked like - set to true if you want the answer.
    constexpr bool trackCountsPerIndex = false;

    auto normZ = [](T x, T y) -> T {
        // auto normZValue = x * x + y * y;
        auto normZValue = HdrMaxReduced(HdrAbs(x), HdrAbs(y));
        HdrReduce(normZValue);
        return normZValue;
    };

    assert(GetCompressedOrbitSize() > 0);
    T zx{};
    T zy{};
    IterTypeFull wayPointIndex = 0;
    IterTypeFull rebaseIndex = 0;
    GPUReferenceIter<T, PExtras> nextWayPoint = m_FullOrbit[0];
    IterTypeFull nextRebase = m_Rebases[0];

    auto decompressed = std::make_unique<PerturbationResults<IterType, T, PerturbExtras::Disable>>(
        GetRefOrbitOptions(), newGenerationNumber);
    decompressed->CopySettingsWithoutOrbit(*this);

    const auto targetUncompressedIters = GetCountOrbitEntries(); // decompressed->GetCountOrbitEntries();
    assert(decompressed->m_UncompressedItersInOrbit == 0);
    FractalShark::CpuTraceImport *importTrace{};
    if (auto *trace = FractalShark::ScopedCpuRenderTrace::Get(); trace != nullptr) {
        importTrace = &trace->m_Import.emplace();
        importTrace->m_Rebases.assign(m_Rebases.begin(), m_Rebases.end());
        importTrace->m_Waypoints.reserve(GetCompressedOrbitSize());
        for (size_t index = 0; index < GetCompressedOrbitSize(); ++index) {
            const auto &waypoint = m_FullOrbit[index];
            importTrace->m_Waypoints.push_back(
                {waypoint.u.f.CompressionIndex, waypoint.u.f.Rebase != 0});
        }
        importTrace->m_Reads.reserve(targetUncompressedIters);
    }

    // Round the decompressed buffer size to a page boundary.
    static constexpr auto pageSize = 0x1000;
    size_t viewSizeFromCountBytes =
        targetUncompressedIters * sizeof(GPUReferenceIter<T, PerturbExtras::Disable>);
    viewSizeFromCountBytes = (viewSizeFromCountBytes + pageSize - 1) & ~(pageSize - 1);

    decompressed->RecreateFullOrbitVector(viewSizeFromCountBytes);
    // The mapping is sized for this orbit; avoid the vector's initial 256 MiB growth request.
    decompressed->m_FullOrbit.MutableResize(targetUncompressedIters, 0);

    std::vector<IterTypeFull> countsPerIndex;
    std::vector<IterTypeFull> indexTouched;

    if constexpr (trackCountsPerIndex) {
        countsPerIndex.resize(targetUncompressedIters);
    }

    // Write  out the begin and end to a file
    std::ofstream myfile;
    if constexpr (outputFile) {
        myfile.open("begin_end.txt");
    }

    auto CorrectOrbit = [&](IterTypeFull begin, IterTypeFull end, T diffX, T diffY) {
        T dzdcX{1}; // FIXME: scaling factor removed
        T dzdcY{0};

        HdrReduce(diffX);
        HdrReduce(diffY);

        if constexpr (outputFile) {
            myfile << begin << " " << end << std::endl;
        }

        for (IterTypeFull i = end; i > begin;) {
            i--;
            // dzdc *= Z[i] * 2;
            // dzdcX + dzdcY * i = (dzdcX + dzdcY * i) * (Z[i].x + Z[i].y * i) * 2
            // dzdcX + dzdcY * i = (2 * dzdcX + 2 * dzdcY * i) * (Z[i].x + Z[i].y * i)
            // dzdcX = dzdcX * Z[i].x * 2 - dzdcY * Z[i].y * 2
            // dzdcY = dzdcX * Z[i].y * 2 + dzdcY * Z[i].x * 2
            //
            // TODO double check this:
            const auto oldDzdcX = dzdcX;
            dzdcX =
                dzdcX * decompressed->m_FullOrbit[i].x * 2 - dzdcY * decompressed->m_FullOrbit[i].y * 2;
            HdrReduce(dzdcX);
            dzdcY = oldDzdcX * decompressed->m_FullOrbit[i].y * 2 +
                    dzdcY * decompressed->m_FullOrbit[i].x * 2;
            HdrReduce(dzdcY);

            // Z[i] += diff / dzdc;
            // (diffX + diffY*i) / (dzdcX + dzdcY * i) = (diffX + diffY * i) / (dzdcX + dzdcY * i)
            // resultReal = (diffX * dzdcX + diffY * dzdcY) / (dzdcX * dzdcX + dzdcY * dzdcY)
            // resultImag = (diffY * dzdcX - diffX * dzdcY) / (dzdcX * dzdcX + dzdcY * dzdcY)

            const auto denominator = dzdcX * dzdcX + dzdcY * dzdcY;
            if (importTrace != nullptr) {
                importTrace->m_CorrectionDenominators.push_back(
                    FractalShark::CpuTraceNumber::Capture(denominator));
            }
            auto resultReal = (diffX * dzdcX + diffY * dzdcY) / denominator;
            HdrReduce(resultReal);

            auto resultImag = (diffY * dzdcX - diffX * dzdcY) / denominator;
            HdrReduce(resultImag);

            decompressed->m_FullOrbit[i].x += resultReal;
            HdrReduce(decompressed->m_FullOrbit[i].x);
            decompressed->m_FullOrbit[i].y += resultImag;
            HdrReduce(decompressed->m_FullOrbit[i].y);

            if constexpr (trackCountsPerIndex) {
                countsPerIndex[i]++;
                indexTouched.push_back(i);
            }

            // HdrReduce(decompressed->m_FullOrbit[i].x);
            // HdrReduce(decompressed->m_FullOrbit[i].y);
        }
    };

    [[maybe_unused]] IterTypeFull uncompressedCounter = 0;
    IterTypeFull i = 0;
    IterTypeFull UncorrectedOrbitBegin = 1;
    for (; i < targetUncompressedIters; i++) {
        if (i == nextWayPoint.u.f.CompressionIndex) {
            CorrectOrbit(UncorrectedOrbitBegin, i, nextWayPoint.x - zx, nextWayPoint.y - zy);
            UncorrectedOrbitBegin = i + 1;
            zx = nextWayPoint.x;
            zy = nextWayPoint.y;
            bool Rebase = nextWayPoint.u.f.Rebase;
            wayPointIndex++;
            nextWayPoint = m_FullOrbit[wayPointIndex];
            if (Rebase) {
                break;
            }
        }
        uncompressedCounter++;
        decompressed->AddUncompressedIteration({zx, zy});
        if (importTrace != nullptr) {
            importTrace->m_Reads.push_back(std::nullopt);
        }

        if constexpr (trackCountsPerIndex) {
            countsPerIndex[decompressed->GetCountOrbitEntries() - 1]++;
            indexTouched.push_back(decompressed->GetCountOrbitEntries() - 1);
        }

        // z = z * z + c;
        auto zxOld = zx;
        zx = zx * zx - zy * zy + m_OrbitXLow;
        HdrReduce(zx);
        zy = T{2.0f} * zxOld * zy + m_OrbitYLow;
        HdrReduce(zy);
    }
    const auto Two = T{2.0f};
    IterTypeFull j = 0;
    auto dzX = zx;
    auto dzY = zy;
    for (; i < targetUncompressedIters; i++, j++) {
        if (importTrace != nullptr) {
            importTrace->m_Reads.push_back(j);
        }
        zx = dzX + decompressed->m_FullOrbit[j].x;
        zy = dzY + decompressed->m_FullOrbit[j].y;

        if (i == nextWayPoint.u.f.CompressionIndex) {
            if (nextWayPoint.u.f.Rebase) {
                dzX = zx;
                dzY = zy;
                j = 0;
            }

            CorrectOrbit(UncorrectedOrbitBegin, i, nextWayPoint.x - dzX, nextWayPoint.y - dzY);
            UncorrectedOrbitBegin = i + 1;
            dzX = nextWayPoint.x;
            dzY = nextWayPoint.y;
            zx = dzX + decompressed->m_FullOrbit[j].x;
            zy = dzY + decompressed->m_FullOrbit[j].y;
            wayPointIndex++;
            nextWayPoint = m_FullOrbit[wayPointIndex];
        } else if (i == nextRebase) {
            rebaseIndex++;
            nextRebase = m_Rebases[rebaseIndex];
            dzX = zx;
            dzY = zy;
            j = 0;
        } else {
            // std::norm(z)
            // auto normZValue = zx * zx + zy * zy;
            auto normZValue = normZ(zx, zy);

            // std::norm(dz)
            // auto normDz = dzX * dzX + dzY * dzY;
            auto normDz = normZ(dzX, dzY);

            if (HdrCompareToBothPositiveReducedLT(normZValue, normDz)) {
                // dz = z;
                dzX = zx;
                dzY = zy;

                j = 0;
            }
        }

        uncompressedCounter++;
        decompressed->AddUncompressedIteration({zx, zy});

        if constexpr (trackCountsPerIndex) {
            countsPerIndex[decompressed->GetCountOrbitEntries() - 1]++;
            indexTouched.push_back(decompressed->GetCountOrbitEntries() - 1);
        }

        // dz = (Z[j] * 2 + dz) * dz;

        // dzX = (decompressed->m_FullOrbit[j].x * Two + dzX) * dzX;
        // HdrReduce(dzX);
        // dzY = MinusTwo * decompressed->m_FullOrbit[j].y * dzY - dzY * dzY;
        // HdrReduce(dzY);

        const auto dzXOld = dzX;
        dzX = Two * decompressed->m_FullOrbit[j].x * dzX - Two * decompressed->m_FullOrbit[j].y * dzY +
              dzX * dzX - dzY * dzY;
        HdrReduce(dzX);
        dzY = Two * decompressed->m_FullOrbit[j].x * dzY +
              Two * decompressed->m_FullOrbit[j].y * dzXOld + Two * dzXOld * dzY;
        HdrReduce(dzY);
    }

    if (importTrace != nullptr) {
        const auto count = decompressed->GetCountOrbitEntries();
        importTrace->m_FinalSamples.reserve(count);
        RuntimeDecompressor<IterType, T, PerturbExtras::Disable> reader{*decompressed};
        for (size_t index = 0; index < count; ++index) {
            importTrace->m_FinalSamples.push_back(
                FractalShark::CpuTraceComplex::Capture(decompressed->GetComplex(reader, index)));
        }
    }

    if constexpr (trackCountsPerIndex) {
        std::unordered_map<IterTypeFull, IterTypeFull> countsPerIndexMap;
        for (size_t i = 0; i < countsPerIndex.size(); i++) {
            countsPerIndexMap[countsPerIndex[i]]++;
        }

        std::vector<std::pair<IterTypeFull, IterTypeFull>> countsPerIndexVec;
        countsPerIndexVec.reserve(countsPerIndexMap.size());
        for (const auto &pair : countsPerIndexMap) {
            countsPerIndexVec.push_back(pair);
        }

        std::sort(countsPerIndexVec.begin(),
                  countsPerIndexVec.end(),
                  [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });

        std::ofstream out("countsPerIndex.txt");
        out << "# count and occurrence columns are decimal.\n";
        for (const auto &pair : countsPerIndexVec) {
            out << pair.first << " " << pair.second << std::endl;
        }

        std::ofstream out2("indexTouched.txt");
        out2 << "# indices are decimal.\n";
        for (const auto &index : indexTouched) {
            out2 << index << std::endl;
        }
    }

    if constexpr (PExtrasDest == PerturbExtras::SimpleCompression) {
        //
        // Note: It's not currently possible to decompress a
        // max-compressed orbit, and then re-compress it on the fly.
        // This is because the decompression algorithm appears to
        // require that the full orbit be present in memory.

        auto reCompressedResults = decompressed->Compress(compressionErrorExpParam, newGenerationNumber);
        return reCompressedResults;
    } else {
        return decompressed;
    }
}

// Explicitly instantiate CopyPerturbationResults for all types.
// This is needed because the function is defined in the header file.
#define InstantiateDecompressMax(T, PExtras, PExtrasDest)                                               \
    template std::unique_ptr<PerturbationResults<uint32_t, T, PExtrasDest>>                             \
    PerturbationResults<uint32_t, T, PExtras>::DecompressMax<PExtrasDest>(                              \
        int32_t compressionErrorExpParam, size_t newGenerationNumber) const;                            \
    template std::unique_ptr<PerturbationResults<uint64_t, T, PExtrasDest>>                             \
    PerturbationResults<uint64_t, T, PExtras>::DecompressMax<PExtrasDest>(                              \
        int32_t compressionErrorExpParam, size_t newGenerationNumber) const;

InstantiateDecompressMax(float, PerturbExtras::MaxCompression, PerturbExtras::Disable)
    InstantiateDecompressMax(double, PerturbExtras::MaxCompression, PerturbExtras::Disable)
        InstantiateDecompressMax(HDRFloat<float>, PerturbExtras::MaxCompression, PerturbExtras::Disable)
            InstantiateDecompressMax(HDRFloat<double>,
                                     PerturbExtras::MaxCompression,
                                     PerturbExtras::Disable)

                InstantiateDecompressMax(float,
                                         PerturbExtras::MaxCompression,
                                         PerturbExtras::SimpleCompression)
                    InstantiateDecompressMax(double,
                                             PerturbExtras::MaxCompression,
                                             PerturbExtras::SimpleCompression)
                        InstantiateDecompressMax(HDRFloat<float>,
                                                 PerturbExtras::MaxCompression,
                                                 PerturbExtras::SimpleCompression)
                            InstantiateDecompressMax(HDRFloat<double>,
                                                     PerturbExtras::MaxCompression,
                                                     PerturbExtras::SimpleCompression)

                                template <typename IterType, class T, PerturbExtras PExtras>
                                void PerturbationResults<IterType, T, PExtras>::SaveOrbit(
                                    std::wstring filename) const
{
    auto outFile = filename.empty() ? GenFilename(GrowableVectorTypes::DebugOutput) : filename;

    std::ofstream out{FractalShark::Platform::ToFsPath(outFile)};
    if (!out.is_open()) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Failed to open file for writing 3";
        return;
    }

    out << "m_OrbitX: " << HdrToString<false>(this->m_OrbitX) << std::endl;
    out << "m_OrbitY: " << HdrToString<false>(this->m_OrbitY) << std::endl;
    out << "m_OrbitXStr: " << m_OrbitXStr << std::endl;
    out << "m_OrbitYStr: " << m_OrbitYStr << std::endl;
    out << "m_OrbitXLow: " << HdrToString<false>(m_OrbitXLow) << std::endl;
    out << "m_OrbitYLow: " << HdrToString<false>(m_OrbitYLow) << std::endl;
    out << "m_MaxRadius: " << HdrToString<false>(m_MaxRadius) << std::endl;
    out << "m_MaxIterations: " << GetMaxIterations() << std::endl;
    out << "m_PeriodMaybeZero: " << m_PeriodMaybeZero << std::endl;
    out << "m_CompressionErrorExp_exp2: " << m_CompressionErrorExp << std::endl;
    out << "m_IntermediateCompressionErrorExp_exp2: " << m_IntermediateCompressionErrorExp << std::endl;
    out << "m_RefOrbitOptions: " << static_cast<int>(m_RefOrbitOptions) << std::endl;
    out << "m_FullOrbitSize: " << m_FullOrbit.GetSize() << std::endl;
    out << "m_UncompressedItersInOrbit: " << GetCountOrbitEntries() << std::endl;
    out << "m_AuthoritativePrecisionInBits: " << m_AuthoritativePrecisionInBits << std::endl;

    RuntimeDecompressor reader{*this};
    const auto size = m_Lossless ? GetCountOrbitEntries() : m_FullOrbit.GetSize();
    for (size_t i = 0; i < size; ++i) {
        T x{}, y{};
        if constexpr (CanStoreLossless) {
            GetComplex(reader, i, x, y);
        } else {
            x = m_FullOrbit[i].x;
            y = m_FullOrbit[i].y;
        }
        out << "m_FullOrbit[" << i << "].x: " << HdrToString<false>(x) << std::endl;
        out << "m_FullOrbit[" << i << "].y: " << HdrToString<false>(y) << std::endl;

        if constexpr (PExtras == PerturbExtras::SimpleCompression) {
            out << "m_FullOrbit[" << i << "].CompressionIndex: " << m_FullOrbit[i].u.f.CompressionIndex
                << std::endl;
            out << "m_FullOrbit[" << i << "].Rebase(bool): " << m_FullOrbit[i].u.f.Rebase << std::endl;
        }
    }

    if constexpr (PExtras == PerturbExtras::SimpleCompression) {
        out << "m_RebasesSize: " << m_Rebases.size() << std::endl;
        for (size_t i = 0; i < m_Rebases.size(); i++) {
            out << "m_Rebases[" << i << "]: " << m_Rebases[i] << std::endl;
        }
    }

    out << "m_ReuseXSize: " << m_ReuseX.size() << std::endl;
    out << "m_ReuseYSize: " << m_ReuseY.size() << std::endl;
    out << "m_ReuseIndicesSize: " << m_ReuseIndices.size() << std::endl;
    if (m_ReuseX.size() != m_ReuseY.size() || m_ReuseX.size() != m_ReuseIndices.size()) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"m_ReuseX and m_ReuseY are different sizes.";
        out.close();
        return;
    }

    for (size_t i = 0; i < m_ReuseX.size(); i++) {
        out << "m_ReuseX[" << i << "]: " << HdrToString<false>(m_ReuseX[i]) << std::endl;
        out << "m_ReuseY[" << i << "]: " << HdrToString<false>(m_ReuseY[i]) << std::endl;
        out << "m_ReuseIndices[" << i << "]: " << m_ReuseIndices[i] << std::endl;
    }

    out.close();
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::SaveOrbitBin(std::ostream &out) const
requires(PExtras == PerturbExtras::SimpleCompression && !Introspection::IsTDblFlt<T>())
{
    WriteImaginaReferenceHeader(out, *this, CompressToDisk::MaxCompressionImagina);
    WriteImaginaArrays(out, m_Rebases);
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::WriteImaginaArrays(
    std::ostream &out, std::span<const IterTypeFull> rebases) const
requires(PExtras == PerturbExtras::SimpleCompression && !Introspection::IsTDblFlt<T>())
{

    size_t orbitSize = GetCompressedOrbitSize();
    out.write(reinterpret_cast<const char *>(&orbitSize), sizeof(orbitSize));

    // Write out all values in m_FullOrbit:
    if constexpr (TemplateHelpers::IsHDR) {
        Imagina::HRReal x;
        Imagina::HRReal y;
        CompressionIndexField compressionIndex;

        for (size_t i = 0; i < GetCompressedOrbitSize(); i++) {
            x.setExp(m_FullOrbit[i].x.getExp());
            x.setMantissa(m_FullOrbit[i].x.getMantissa());
            out.write(reinterpret_cast<const char *>(&x), sizeof(x));

            y.setExp(m_FullOrbit[i].y.getExp());
            y.setMantissa(m_FullOrbit[i].y.getMantissa());
            out.write(reinterpret_cast<const char *>(&y), sizeof(y));

            // Compression index
            compressionIndex.u.f.CompressionIndex = m_FullOrbit[i].u.f.CompressionIndex;
            compressionIndex.u.f.Rebase = m_FullOrbit[i].u.f.Rebase;
            out.write(reinterpret_cast<const char *>(&compressionIndex), sizeof(compressionIndex));
        }
    } else {
        double x;
        double y;
        CompressionIndexField compressionIndex;

        for (size_t i = 0; i < GetCompressedOrbitSize(); i++) {
            x = static_cast<T>(m_FullOrbit[i].x);
            out.write(reinterpret_cast<const char *>(&x), sizeof(x));

            y = static_cast<T>(m_FullOrbit[i].y);
            out.write(reinterpret_cast<const char *>(&y), sizeof(y));

            // Compression index
            compressionIndex.u.f.CompressionIndex = m_FullOrbit[i].u.f.CompressionIndex;
            compressionIndex.u.f.Rebase = m_FullOrbit[i].u.f.Rebase;
            out.write(reinterpret_cast<const char *>(&compressionIndex), sizeof(compressionIndex));
        }
    }

    // Save rebases
    const size_t rebaseSize = rebases.size();
    out.write(reinterpret_cast<const char *>(&rebaseSize), sizeof(rebaseSize));
    constexpr size_t recordsPerWrite = (1u << 20) / sizeof(IterTypeFull);
    while (out && !rebases.empty()) {
        const auto chunk = rebases.first(std::min(recordsPerWrite, rebases.size()));
        out.write(reinterpret_cast<const char *>(chunk.data()),
                  static_cast<std::streamsize>(chunk.size_bytes()));
        rebases = rebases.subspan(chunk.size());
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::SaveOrbitLocation(std::ostream &file) const
{
    this->m_OrbitX.SaveToStream(file);
    file.flush();
    this->m_OrbitY.SaveToStream(file);
    file.flush();
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::LoadOrbitBin(HighPrecision orbitX,
                                                        HighPrecision orbitY,
                                                        IterType fileProvidedIters,
                                                        const Imagina::HRReal &halfH,
                                                        std::ifstream &file)
requires(PExtras == PerturbExtras::MaxCompression) // std::is_same_v<T, HDRFloat<double>> &&
{
    // Notes
    // - RelativePrecision not used.  Imagina appears to ignore it.
    Imagina::ReferenceTrivialContent content;
    file.read(reinterpret_cast<char *>(&content), sizeof(content));

    // Notes
    // - Refc not used.  We convert it from the high precision orbitX and orbitY.
    //   Imagina uses it though.
    // We recalculate these next items, and it looks like Imagina does too.  All
    // are effectively not used during save/load.
    // - UseAT
    // - LAStageCount
    // - AT structure
    Imagina::LAReferenceTrivialContent laContent;
    file.read(reinterpret_cast<char *>(&laContent), sizeof(laContent));

    // TODO ValidRadius not used?
    // T radius{};
    // radius.setExp(static_cast<int32_t>(content.ValidRadius.getExp()));
    // radius.setMantissa(content.ValidRadius.getMantissa());

    T radius;
    if constexpr (TemplateHelpers::IsHDR) {
        radius.setExp(static_cast<int32_t>(halfH.getExp()));
        radius.setMantissa(static_cast<SubType>(halfH.getMantissa()));
    } else {
        radius = static_cast<T>(halfH.toDouble());
    }

    // The location stores the pixel limit. InitResults adds the initial z=0 entry,
    // exactly undoing the subtraction in SaveOrbitResults. Subtracting here as well
    // lowers the limit on every re-export and can change the selected counter width.
    if (fileProvidedIters == std::numeric_limits<IterType>::max()) {
        throw FractalSharkSeriousException("The saved iteration limit leaves no room for z=0");
    }
    InitResults(RefOrbitCalc::ReuseMode::DontSaveForReuse, orbitX, orbitY, radius, fileProvidedIters, 0);

    if (laContent.IsPeriodic) {
        // TODO + 1?
        m_PeriodMaybeZero = static_cast<IterType>(laContent.RefIt) + 1;
    } else {
        m_PeriodMaybeZero = 0;
    }

    size_t compressedSize;
    file.read(reinterpret_cast<char *>(&compressedSize), sizeof(compressedSize));
    m_FullOrbit.MutableResize(compressedSize);

    // Set the target decompressed iteration count.
    // This is the number of iterations that will be in the decompressed orbit.
    // TODO + 1?
    m_UncompressedItersInOrbit = static_cast<IterType>(laContent.RefIt) + 1;

    for (size_t i = 0; i < compressedSize; i++) {
        if constexpr (TemplateHelpers::IsHDR) {
            Imagina::HRReal x;
            Imagina::HRReal y;
            file.read(reinterpret_cast<char *>(&x), sizeof(x));
            file.read(reinterpret_cast<char *>(&y), sizeof(y));

            m_FullOrbit[i].x.setMantissa(static_cast<SubType>(x.getMantissa()));

            const auto newExp = static_cast<int32_t>(x.getExp());
            m_FullOrbit[i].x.setExp(newExp);

            m_FullOrbit[i].y.setMantissa(static_cast<SubType>(y.getMantissa()));

            const auto newExp2 = static_cast<int32_t>(y.getExp());
            m_FullOrbit[i].y.setExp(newExp2);
        } else {
            double x;
            double y;
            file.read(reinterpret_cast<char *>(&x), sizeof(x));
            file.read(reinterpret_cast<char *>(&y), sizeof(y));

            m_FullOrbit[i].x = static_cast<T>(x);
            m_FullOrbit[i].y = static_cast<T>(y);
        }

        // Compression index
        CompressionIndexField compressionIndex;
        file.read(reinterpret_cast<char *>(&compressionIndex), sizeof(compressionIndex));

        // Low order 63 bits
        m_FullOrbit[i].u.f.CompressionIndex = compressionIndex.u.f.CompressionIndex;

        // High order bit
        m_FullOrbit[i].u.f.Rebase = compressionIndex.u.f.Rebase;
    }

    // Rebases
    size_t rebaseSize;
    file.read((char *)&rebaseSize, sizeof(rebaseSize));
    m_Rebases.resize(rebaseSize);

    file.read((char *)m_Rebases.data(), rebaseSize * sizeof(IterTypeFull));

    // Append empty elements to m_Rebases and m_FullOrbit
    // m_FullOrbit.PushBack({});
    // m_Rebases.push_back(0);

    m_FullOrbit.PushBack({{}, {}, ~0ull, false});
    m_Rebases.push_back(~0ull);
}

// Instantiate LoadOrbitBin
// #define InstantiateLoadOrbitBin(T, PExtras) \
//    template void PerturbationResults<uint64_t, T, PExtras>::LoadOrbitBin( \
//        HighPrecision orbitX, \
//        HighPrecision orbitY, \
//        uint64_t fileProvidedIters, \
//        const Imagina::HRReal &halfH, \
//        std::ifstream &file) \


// InstantiateLoadOrbitBin(float, PerturbExtras::MaxCompression);
// InstantiateLoadOrbitBin(double, PerturbExtras::MaxCompression);
// InstantiateLoadOrbitBin(HDRFloat<float>, PerturbExtras::MaxCompression);
// InstantiateLoadOrbitBin(HDRFloat<double>, PerturbExtras::MaxCompression);

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::DiffOrbit(
    const PerturbationResults<IterType, T, PExtras> &other, std::wstring outFile) const
requires(!Introspection::IsTDblFlt<T>())
{

    std::ofstream out{FractalShark::Platform::ToFsPath(outFile)};
    if (!out.is_open()) {
        throw FractalSharkSeriousException("Error diffing orbits: failed to open output file");
    }

    const size_t count = CanStoreLossless ? GetCountOrbitEntries() : m_FullOrbit.GetSize();
    if (count != (CanStoreLossless ? other.GetCountOrbitEntries() : other.m_FullOrbit.GetSize())) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Orbit sizes are different.";
        return;
    }

    // Calculate deltas for each iteration
    T bound{1e-15f};
    HdrReduce(bound);
    auto strBound = HdrToString<false>(bound);

    out << "Bound: " << strBound << std::endl;

    RuntimeDecompressor left{*this}, right{other};
    for (size_t i = 0; i < count; ++i) {
        T lx, ly, rx, ry;
        if constexpr (CanStoreLossless) {
            GetComplex(left, i, lx, ly);
            other.GetComplex(right, i, rx, ry);
        } else {
            lx = m_FullOrbit[i].x;
            ly = m_FullOrbit[i].y;
            rx = other.m_FullOrbit[i].x;
            ry = other.m_FullOrbit[i].y;
        }
        T diffX = lx - rx;
        diffX = HdrAbs(diffX);
        HdrReduce(diffX);

        // TODO: we're relying on implicit conversion of HDROrder::Left/Right
        // Try T-->auto and watch it not compile.  This order left/right thing
        // could probably be improved.
        T diffY = ly - ry;
        diffY = HdrAbs(diffY);
        HdrReduce(diffY);

        std::stringstream ss;
        const auto diffStrX = HdrToString<false>(diffX);
        const auto diffStrY = HdrToString<false>(diffY);
        if (HdrCompareToBothPositiveReducedGT(diffX, bound) ||
            HdrCompareToBothPositiveReducedGT(diffY, bound)) {

            ss << "Iteration " << i << ": " << diffStrX << " " << diffStrY;
            out << ss.str() << std::endl;
        }
    }

    out.close();
}

// For information purposes only, not used for anything
// other than reporting.
template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::GetIntermediatePrecision(int64_t &deltaPrecision,
                                                                    int64_t &extraPrecision) const
{

    deltaPrecision = m_DeltaPrecisionCached;
    extraPrecision = m_ExtraPrecisionCached;
}

// For information purposes only, not used for anything
// other than reporting.
template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::SetIntermediateCachedPrecision(int64_t deltaPrecision,
                                                                          int64_t extraPrecision)
{

    m_DeltaPrecisionCached = deltaPrecision;
    m_ExtraPrecisionCached = extraPrecision;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::CloseMetaFileIfOpen() const
{
    if (m_MetaFileHandle != FractalShark::Platform::InvalidHandle) {
        FractalShark::Platform::FileClose(m_MetaFileHandle);
        m_MetaFileHandle = FractalShark::Platform::InvalidHandle;
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
PerturbationResults<IterType, T, PExtras>::MapExistingFiles()
requires Introspection::TestPExtras<PExtras>::value
{

    assert(m_LaReference == nullptr);
    assert(m_FullOrbit.GetCapacity() == 0);

    if (!m_Lossless)
        m_FullOrbit = {GetRefOrbitOptions(), GenFilename(GrowableVectorTypes::GPUReferenceIter).c_str()};

    const auto laInfoFilename = GenFilename(GrowableVectorTypes::LAInfoDeep);
    const auto laStageFilename = GenFilename(GrowableVectorTypes::LAStageInfo);
    const bool hasLaInfo = Utilities::FileExists(laInfoFilename.c_str());
    const bool hasLaStage = Utilities::FileExists(laStageFilename.c_str());

    if (hasLaInfo != hasLaStage) {
        throw FractalSharkSeriousException("Incomplete LA reference files");
    }

    if (hasLaInfo) {
        if (std::filesystem::file_size(FractalShark::Platform::ToFsPath(laInfoFilename)) %
                    sizeof(LAInfoDeep<IterType, T, SubType, PExtras>) !=
                0 ||
            std::filesystem::file_size(FractalShark::Platform::ToFsPath(laStageFilename)) %
                    sizeof(LAStageInfo<IterType, T>) !=
                0) {
            throw FractalSharkSeriousException("Invalid LA reference file length");
        }
        m_LaReference = std::make_unique<LAReference<IterType, T, SubType, PExtras>>(
            GetRefOrbitOptions(), laInfoFilename, laStageFilename);
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
RefOrbitCompressor<IterType, T, PExtras>::RefOrbitCompressor(
    PerturbationResults<IterType, T, PExtras> &results, int32_t CompressionErrorExp)
    : results{results}, zx{results.m_OrbitXLow}, zy{results.m_OrbitYLow}, Two{2.0f},
      CompressionError(static_cast<T>(std::pow(10, CompressionErrorExp))),
      CompressionErrorExp{CompressionErrorExp}, CurCompressedIndex{}
{

    // This code can run even if compression is disabled, but it doesn't matter.
    results.m_CompressionErrorExp = CompressionErrorExp;
}

template <typename IterType, class T, PerturbExtras PExtras>
void
RefOrbitCompressor<IterType, T, PExtras>::MaybeAddCompressedIteration(GPUReferenceIter<T, PExtras> iter)
requires(PExtras == PerturbExtras::SimpleCompression && !Introspection::IsTDblFlt<T>())
{

    // This should only run if compression is enabled.
    static_assert(PExtras == PerturbExtras::SimpleCompression, "!");

    auto errX = zx - iter.x;
    auto errY = zy - iter.y;

    auto norm_z = iter.x * iter.x + iter.y * iter.y;
    HdrReduce(norm_z);

    auto err = (errX * errX + errY * errY) * CompressionError;
    HdrReduce(err);

    if (HdrCompareToBothPositiveReducedGE(err, norm_z)) {
        results.m_FullOrbit.PushBack(iter);

        zx = iter.x;
        zy = iter.y;

        // Corresponds to the entry just added
        CurCompressedIndex++;
        assert(CurCompressedIndex == results.m_FullOrbit.GetSize() - 1);
    }

    auto zx_old = zx;
    zx = zx * zx - zy * zy + results.m_OrbitXLow;
    HdrReduce(zx);
    zy = Two * zx_old * zy + results.m_OrbitYLow;
    HdrReduce(zy);

    results.m_UncompressedItersInOrbit++;
}

#define InstantiatePerturbationResult(T, PExtras)                                                       \
    template class PerturbationResults<uint32_t, T, PExtras>;                                           \
    template class PerturbationResults<uint64_t, T, PExtras>;

InstantiatePerturbationResult(float, PerturbExtras::Disable);
InstantiatePerturbationResult(float, PerturbExtras::Bad);
InstantiatePerturbationResult(float, PerturbExtras::SimpleCompression);
InstantiatePerturbationResult(float, PerturbExtras::MaxCompression);

InstantiatePerturbationResult(double, PerturbExtras::Disable);
InstantiatePerturbationResult(double, PerturbExtras::Bad);
InstantiatePerturbationResult(double, PerturbExtras::SimpleCompression);
InstantiatePerturbationResult(double, PerturbExtras::MaxCompression);

InstantiatePerturbationResult(CudaDblflt<MattDblflt>, PerturbExtras::Disable);
InstantiatePerturbationResult(CudaDblflt<MattDblflt>, PerturbExtras::Bad);
InstantiatePerturbationResult(CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression);

InstantiatePerturbationResult(HDRFloat<float>, PerturbExtras::Disable);
InstantiatePerturbationResult(HDRFloat<float>, PerturbExtras::Bad);
InstantiatePerturbationResult(HDRFloat<float>, PerturbExtras::SimpleCompression);
InstantiatePerturbationResult(HDRFloat<float>, PerturbExtras::MaxCompression);

InstantiatePerturbationResult(HDRFloat<double>, PerturbExtras::Disable);
InstantiatePerturbationResult(HDRFloat<double>, PerturbExtras::Bad);
InstantiatePerturbationResult(HDRFloat<double>, PerturbExtras::SimpleCompression);
InstantiatePerturbationResult(HDRFloat<double>, PerturbExtras::MaxCompression);

InstantiatePerturbationResult(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable);
InstantiatePerturbationResult(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad);
InstantiatePerturbationResult(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::SimpleCompression);

#define InstantiateRefOrbitCompressor(T, PExtras)                                                       \
    template class RefOrbitCompressor<uint32_t, T, PExtras>;                                            \
    template class RefOrbitCompressor<uint64_t, T, PExtras>;

InstantiateRefOrbitCompressor(float, PerturbExtras::Disable);
InstantiateRefOrbitCompressor(float, PerturbExtras::Bad);
InstantiateRefOrbitCompressor(float, PerturbExtras::SimpleCompression);

InstantiateRefOrbitCompressor(double, PerturbExtras::Disable);
InstantiateRefOrbitCompressor(double, PerturbExtras::Bad);
InstantiateRefOrbitCompressor(double, PerturbExtras::SimpleCompression);

InstantiateRefOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::Disable);
InstantiateRefOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::Bad);
InstantiateRefOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression);

InstantiateRefOrbitCompressor(HDRFloat<float>, PerturbExtras::Disable);
InstantiateRefOrbitCompressor(HDRFloat<float>, PerturbExtras::Bad);
InstantiateRefOrbitCompressor(HDRFloat<float>, PerturbExtras::SimpleCompression);

InstantiateRefOrbitCompressor(HDRFloat<double>, PerturbExtras::Disable);
InstantiateRefOrbitCompressor(HDRFloat<double>, PerturbExtras::Bad);
InstantiateRefOrbitCompressor(HDRFloat<double>, PerturbExtras::SimpleCompression);

InstantiateRefOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable);
InstantiateRefOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad);
InstantiateRefOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::SimpleCompression);

/////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename IterType, class T, PerturbExtras PExtras>
SimpleIntermediateOrbitCompressor<IterType, T, PExtras>::SimpleIntermediateOrbitCompressor(
    PerturbationResults<IterType, T, PExtras> &results, int32_t CompressionErrorExp)
    : results{results}, zx{}, zy{}, cx{}, cy{}, Two{}, CompressionError{}, ReducedZx{}, ReducedZy{},
      Temp{}, IntermediateCompressionErrorExp{}, CurCompressedIndex{}
{

    // This code can run even if compression is disabled, but it doesn't matter.

    mpf_init2(zx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(zx, *results.GetHiX().backendRaw());

    mpf_init2(zy, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(zy, *results.GetHiY().backendRaw());

    mpf_init2(cx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(cx, *results.GetHiX().backendRaw());

    mpf_init2(cy, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(cy, *results.GetHiY().backendRaw());

    mpf_init2(Two, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set_d(Two, 2);

    results.m_IntermediateCompressionErrorExp = CompressionErrorExp;

    mpf_init2(CompressionError, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set_d(CompressionError, 10);
    mpf_pow_ui(CompressionError, CompressionError, CompressionErrorExp);

    mpf_init2(ReducedZx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_init2(ReducedZy, AuthoritativeReuseExtraPrecisionInBits);

    for (size_t i = 0; i < 6; i++) {
        mpf_init2(Temp[i], AuthoritativeReuseExtraPrecisionInBits);
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
SimpleIntermediateOrbitCompressor<IterType, T, PExtras>::~SimpleIntermediateOrbitCompressor()
{
    mpf_clear(zx);
    mpf_clear(zy);
    mpf_clear(cx);
    mpf_clear(cy);
    mpf_clear(Two);
    mpf_clear(CompressionError);
    mpf_clear(ReducedZx);
    mpf_clear(ReducedZy);

    for (size_t i = 0; i < 6; i++) {
        mpf_clear(Temp[i]);
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
SimpleIntermediateOrbitCompressor<IterType, T, PExtras>::MaybeAddCompressedIteration(
    const mpf_t incomingZx, const mpf_t incomingZy, IterTypeFull index)
{

    mpf_set(ReducedZx, incomingZx);
    mpf_set(ReducedZy, incomingZy);

    {
        // auto errX = zx - ReducedZx;
        mpf_sub(Temp[0], zx, ReducedZx);

        // auto errY = zy - ReducedZy;
        mpf_sub(Temp[1], zy, ReducedZy);
    }

    // Temp[0] = errX
    // Temp[1] = errY

    // auto err = (errX * errX + errY * errY) * CompressionError;
    {
        mpf_mul(Temp[2], Temp[0], Temp[0]);
        mpf_mul(Temp[3], Temp[1], Temp[1]);
        mpf_add(Temp[4], Temp[2], Temp[3]);
        mpf_mul(Temp[5], Temp[4], CompressionError);
    }

    // Temp[5] = err

    // auto norm_z = ReducedZx * ReducedZx + ReducedZy * ReducedZy;
    {
        mpf_mul(Temp[2], ReducedZx, ReducedZx);
        mpf_mul(Temp[3], ReducedZy, ReducedZy);
        mpf_add(Temp[4], Temp[2], Temp[3]);
    }

    // Temp[4] = norm_z

    if (mpf_cmp(Temp[5], Temp[4]) >= 0) {
        results.AddUncompressedReusedEntry(ReducedZx, ReducedZy, index);

        mpf_set(zx, ReducedZx);
        mpf_set(zy, ReducedZy);

        // Corresponds to the entry just added
        CurCompressedIndex++;
        // assert(CurCompressedIndex == results.m_ReuseX.GetSize() - 1);
        // assert(CurCompressedIndex == results.m_ReuseY.GetSize() - 1);
    }

    // auto zx_old = zx;
    // zx = zx * zx - zy * zy + cx;
    // zy = Two * zx_old * zy + cy;

    {
        mpf_set(Temp[0], zx); // zx_old

        mpf_mul(Temp[2], zx, zx);
        mpf_mul(Temp[3], zy, zy);
        mpf_sub(zx, Temp[2], Temp[3]);
        mpf_add(zx, zx, cx);

        mpf_mul(Temp[2], Two, Temp[0]);
        mpf_mul(zy, Temp[2], zy);
        mpf_add(zy, zy, cy);
    }
}

#define InstantiateSimpleIntermediateOrbitCompressor(T, PExtras)                                        \
    template class SimpleIntermediateOrbitCompressor<uint32_t, T, PExtras>;                             \
    template class SimpleIntermediateOrbitCompressor<uint64_t, T, PExtras>;

InstantiateSimpleIntermediateOrbitCompressor(float, PerturbExtras::Disable);
InstantiateSimpleIntermediateOrbitCompressor(float, PerturbExtras::Bad);
InstantiateSimpleIntermediateOrbitCompressor(float, PerturbExtras::SimpleCompression);

InstantiateSimpleIntermediateOrbitCompressor(double, PerturbExtras::Disable);
InstantiateSimpleIntermediateOrbitCompressor(double, PerturbExtras::Bad);
InstantiateSimpleIntermediateOrbitCompressor(double, PerturbExtras::SimpleCompression);

InstantiateSimpleIntermediateOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::Disable);
InstantiateSimpleIntermediateOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::Bad);
InstantiateSimpleIntermediateOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression);

InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<float>, PerturbExtras::Disable);
InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<float>, PerturbExtras::Bad);
InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<float>, PerturbExtras::SimpleCompression);

InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<double>, PerturbExtras::Disable);
InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<double>, PerturbExtras::Bad);
InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<double>, PerturbExtras::SimpleCompression);

InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable);
InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad);
InstantiateSimpleIntermediateOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>,
                                             PerturbExtras::SimpleCompression);

/////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename IterType, class T, PerturbExtras PExtras>
MaxIntermediateOrbitCompressor<IterType, T, PExtras>::MaxIntermediateOrbitCompressor(
    PerturbationResults<IterType, T, PExtras> &results, int32_t CompressionErrorExp)
    : results{results}, zx{}, zy{}, cx{}, cy{}, Two{}, CompressionError{}, ReducedZx{}, ReducedZy{},
      Err{}, Constant1{}, Constant2{}, Threshold2{}, I{}, J{}, PrevWayPointIteration{},
      ItersSinceLastWrite{}, PhaseDone{}, Zx{}, Zy{}, Dzx{}, Dzy{}, DzxOld{}, Temp{}, NormInternalTemp{},
      NormTemp{}, IntermediateCompressionErrorExp{}, CurCompressedIndex{}
{

    // This code can run even if compression is disabled, but it doesn't matter.

    mpf_init2(zx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(zx, *results.GetHiX().backendRaw());

    mpf_init2(zy, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(zy, *results.GetHiY().backendRaw());

    mpf_init2(cx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(cx, *results.GetHiX().backendRaw());

    mpf_init2(cy, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(cy, *results.GetHiY().backendRaw());

    mpf_init2(Two, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set_d(Two, 2);

    results.m_IntermediateCompressionErrorExp = CompressionErrorExp;

    mpf_init2(CompressionError, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set_d(CompressionError, 10);
    mpf_pow_ui(CompressionError, CompressionError, CompressionErrorExp);

    mpf_init2(ReducedZx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_init2(ReducedZy, AuthoritativeReuseExtraPrecisionInBits);

    mpf_init2(Err, AuthoritativeReuseExtraPrecisionInBits);

    mpf_init2(Constant1, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set_d(Constant1, 0x1.0p-4); // TODO

    mpf_init2(Constant2, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set_d(Constant2, 0x1.000001p0); // TODO

    mpf_init2(Threshold2, AuthoritativeReuseExtraPrecisionInBits);
    mpf_set(Threshold2, CompressionError);

    mpf_init2(Zx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_init2(Zy, AuthoritativeReuseExtraPrecisionInBits);
    mpf_init2(Dzx, AuthoritativeReuseExtraPrecisionInBits);
    mpf_init2(Dzy, AuthoritativeReuseExtraPrecisionInBits);
    mpf_init2(DzxOld, AuthoritativeReuseExtraPrecisionInBits);

    for (auto &curTemp : Temp) {
        mpf_init2(curTemp, AuthoritativeReuseExtraPrecisionInBits);
    }

    for (auto &curTemp : NormTemp) {
        mpf_init2(curTemp, AuthoritativeReuseExtraPrecisionInBits);
    }

    for (auto &curTemp : NormInternalTemp) {
        mpf_init2(curTemp, AuthoritativeReuseExtraPrecisionInBits);
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
MaxIntermediateOrbitCompressor<IterType, T, PExtras>::~MaxIntermediateOrbitCompressor()
{
    mpf_clear(zx);
    mpf_clear(zy);
    mpf_clear(cx);
    mpf_clear(cy);
    mpf_clear(Two);
    mpf_clear(CompressionError);
    mpf_clear(ReducedZx);
    mpf_clear(ReducedZy);

    mpf_clear(Err);

    mpf_clear(Constant1);
    mpf_clear(Constant2);
    mpf_clear(Threshold2);

    mpf_clear(Zx);
    mpf_clear(Zy);
    mpf_clear(Dzx);
    mpf_clear(Dzy);
    mpf_clear(DzxOld);

    for (auto &curTemp : Temp) {
        mpf_clear(curTemp);
    }

    for (auto &curTemp : NormTemp) {
        mpf_clear(curTemp);
    }

    for (auto &curTemp : NormInternalTemp) {
        mpf_clear(curTemp);
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
MaxIntermediateOrbitCompressor<IterType, T, PExtras>::MaybeAddCompressedIteration(const mpf_t incomingZx,
                                                                                  const mpf_t incomingZy,
                                                                                  IterTypeFull index)
{

    // This code is broken.  It is not clear how to fix it without compromising runtime memory
    // consumption.  The initial thought was we could extend "max compression" (see ::CompressMax)
    // to runtime intermediate orbit compression, but this is not feasible.  The intermediate orbit
    // compression objective is to minimize the number of reference orbit entries that are
    // stored in memory.  But this compression algorithm relies on most of them being in memory
    // in order to achieve a decent compression ratio.

    assert(false); // Not implemented

    auto normZ = [&](mpf_t &out, const mpf_t x, const mpf_t y) -> void {
        // auto norm_z = x * x + y * y;
        mpf_mul(NormInternalTemp[0], x, x);
        mpf_mul(NormInternalTemp[1], y, y);
        mpf_add(out, NormInternalTemp[0], NormInternalTemp[1]);
    };

    auto normZTimesT = [&](mpf_t &out, const mpf_t x, const mpf_t y, const mpf_t t) -> void {
        // auto norm_z = (x * x + y * y) * t;
        mpf_mul(NormInternalTemp[0], x, x);
        mpf_mul(NormInternalTemp[1], y, y);
        mpf_add(NormInternalTemp[0], NormInternalTemp[0], NormInternalTemp[1]);
        mpf_mul(out, NormInternalTemp[0], t);
    };

    // I == i from original code

    if (PhaseDone == 0) {
        // const auto norm_z = normZ(m_FullOrbit[i].x, m_FullOrbit[i].y);
        normZ(NormTemp[0], incomingZx, incomingZy);

        // if (HdrCompareToBothPositiveReducedLT(norm_z, constant1)) {
        if (mpf_cmp(NormTemp[0], Constant1) < 0) {
            mpf_set(Zx, incomingZx);
            mpf_set(Zy, incomingZy);

            results.AddUncompressedReusedEntry(Zx, Zy, index);

            PhaseDone++;
        } else {
            // auto err = normZTimesT(zx - m_FullOrbit[i].x, zy - m_FullOrbit[i].y, threshold2);
            mpf_sub(Temp[0], Zx, incomingZx);
            mpf_sub(Temp[1], Zy, incomingZy);

            normZTimesT(NormTemp[1], Temp[0], Temp[1], Threshold2);
            if (mpf_cmp(NormTemp[1], NormTemp[0]) >= 0) {
                mpf_set(Zx, incomingZx);
                mpf_set(Zy, incomingZy);

                results.AddUncompressedReusedEntry(Zx, Zy, index);
            }
        }

        if (PhaseDone == 0) {
            // z = z * z + c;
            const auto &ZxOld = Temp[2];
            mpf_set(Temp[2], Zx);

            mpf_mul(Temp[0], Zx, Zx);
            mpf_mul(Temp[1], Zy, Zy);
            mpf_sub(Zx, Temp[0], Temp[1]);
            mpf_add(Zx, Zx, cx);

            mpf_mul(Temp[0], Two, ZxOld);
            mpf_mul(Zy, Temp[0], Zy);
            mpf_add(Zy, Zy, cy);
            I++;
        }

        return;
    }

    // Initialize persistent state
    if (PhaseDone == 1) {
        mpf_set(Dzx, zx);
        mpf_set(Dzy, zy);

        PrevWayPointIteration = I;
        mpf_set(DzxOld, Dzx);

        // Use Temp array for intermediate calculations
        // dzX = Two * cx * dzX - Two * cy * dzY + dzX * dzX - dzY * dzY;
        // dzY = Two * cx * dzY + Two * cy * dzX_old + Two * dzX_old * dzY;

        // Temp[1] = Two * cx * dzX
        mpf_mul(Temp[0], Two, cx);
        mpf_mul(Temp[1], Temp[0], Dzx);

        // Temp[3] = Two * cy * dzY
        mpf_mul(Temp[2], Two, cy);
        mpf_mul(Temp[3], Temp[2], Dzy);

        // Temp[4] = Two * cx * dzX - Two * cy * dzY
        mpf_sub(Temp[4], Temp[1], Temp[3]);

        // Temp[5] = dzX * dzX
        mpf_mul(Temp[5], Dzx, Dzx);

        // Temp[6] = dzY * dzY
        mpf_mul(Temp[6], Dzy, Dzy);

        // dzX = Two * cx * dzX - Two * cy * dzY + dzX * dzX - dzY * dzY;
        mpf_sub(Dzx, Temp[4], Temp[6]);
        mpf_add(Dzx, Dzx, Temp[5]);

        //////////////////////////////////////////////

        // Temp[8] = Two * cx * dzY
        mpf_mul(Temp[7], Two, cx);
        mpf_mul(Temp[8], Temp[7], Dzy);

        // Temp[10] = Two * cy * dzX_old
        mpf_mul(Temp[9], Two, cy);
        mpf_mul(Temp[10], Temp[9], DzxOld);

        // Temp[12] = Two * dzX_old * dzY
        mpf_mul(Temp[11], Two, DzxOld);
        mpf_mul(Temp[12], Temp[11], Dzy);

        // dzY = Two * cx * dzY + Two * cy * dzX_old + Two * dzX_old * dzY;
        mpf_add(Dzy, Temp[8], Temp[10]);
        mpf_add(Dzy, Dzy, Temp[12]);

        I++;
        J = 1;
        ItersSinceLastWrite = 0;

        PhaseDone++;
    }

    // Main loop
    if (PhaseDone == 2) {
        // TODO: wrong, m_FullOrbit[J] isn't the same as m_FullOrbit[I]
        // We could fix this by keeping everything in memory but then that would defeat the purpose
        mpf_add(Zx, Dzx, incomingZx);
        mpf_add(Zy, Dzy, incomingZy);

        // const auto norm_z_orig = normZ(zx, zy);
        normZ(NormTemp[0], Zx, Zy);

        // const auto norm_dz_orig = normZTimesT(dzX, dzY, constant2);
        normZTimesT(NormTemp[1], Dzx, Dzy, Constant2);

        // const auto err = normZTimesT(zx - m_FullOrbit[i].x, zy - m_FullOrbit[i].y, threshold2);
        mpf_sub(Temp[0], Zx, incomingZx);
        mpf_sub(Temp[1], Zy, incomingZy);
        normZTimesT(Err, Temp[0], Temp[1], Threshold2);

        // const bool condition1 = j >= PrevWayPointIteration;
        // const bool condition2 = HdrCompareToBothPositiveReducedGE(err, norm_z_orig);
        // const bool condition3 = itersSinceLastWrite >= MaxItersSinceLastWrite;
        const bool Condition1 = J >= PrevWayPointIteration;
        const bool Condition2 = mpf_cmp(Err, NormTemp[0]) >= 0;
        const bool Condition3 = ItersSinceLastWrite >= MaxItersSinceLastWrite;

        if (Condition1 || Condition2) {
            PrevWayPointIteration = I;
            mpf_set(Zx, incomingZx);
            mpf_set(Zy, incomingZy);

            // dzX = zx - m_FullOrbit[j].x;
            // dzY = zy - m_FullOrbit[j].y;
            //
            // TODO: mpf_sub(Dzx, Zx, ...
            // TODO: mpf_sub(Dzy, Zy, ...

            normZ(NormTemp[0], Zx, Zy);
            normZ(NormTemp[1], Dzx, Dzy);

            if (mpf_cmp(NormTemp[0], NormTemp[1]) < 0 || (I - J) * 4 < I) {
                mpf_set(Dzx, incomingZx);
                mpf_set(Dzy, incomingZy);
                J = 0;

                results.AddUncompressedReusedEntry(Dzx, Dzy, index);
                ItersSinceLastWrite = 0;
            } else {
                mpf_set(ReducedZx, incomingZx);
                mpf_set(ReducedZy, incomingZy);

                results.AddUncompressedReusedEntry(ReducedZx, ReducedZy, index);
                ItersSinceLastWrite = 0;
            }
        } else if (Condition3) {
            mpf_set(ReducedZx, incomingZx);
            mpf_set(ReducedZy, incomingZy);

            results.AddUncompressedReusedEntry(ReducedZx, ReducedZy, index);
            ItersSinceLastWrite = 0;
        } else if (mpf_cmp(NormTemp[0], NormTemp[1]) < 0) {
            mpf_set(Dzx, incomingZx);
            mpf_set(Dzy, incomingZy);
            J = 0;

            results.AddUncompressedRebase(I, index);
        }

        mpf_set(DzxOld, Dzx);

        // TODO: wrong, m_FullOrbit[J] isn't the same as m_FullOrbit[I]
        // dzX = Two * m_FullOrbit[j].x * dzX - Two * m_FullOrbit[j].y * dzY + dzX * dzX - dzY * dzY;
        // dzY = Two * m_FullOrbit[j].x * dzY + Two * m_FullOrbit[j].y * dzX_old2 + Two * dzX_old2 * dzY;
        mpf_mul(Temp[0], Two, cx);
        mpf_mul(Temp[1], Temp[0], Dzx);
        mpf_mul(Temp[2], Two, cy);
        mpf_mul(Temp[3], Temp[2], Dzy);
        mpf_sub(Temp[4], Temp[1], Temp[3]);
        mpf_mul(Temp[5], Two, DzxOld);
        mpf_mul(Temp[6], Two, cy);
        mpf_mul(Temp[7], Temp[6], DzxOld);
        mpf_mul(Temp[8], Two, DzxOld);
        mpf_mul(Temp[9], Temp[8], Dzy);
        mpf_add(Dzx, Temp[4], Temp[5]);
        mpf_add(Dzy, Temp[7], Temp[9]);

        ItersSinceLastWrite++;
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
MaxIntermediateOrbitCompressor<IterType, T, PExtras>::CompleteResults()
{
    assert(PhaseDone == 2);
    results.AddUncompressedReusedEntry(Dzx, Dzy, ~0ull);
    results.m_Rebases.push_back(~0ull);
}

#define InstantiateMaxIntermediateOrbitCompressor(T, PExtras)                                           \
    template class MaxIntermediateOrbitCompressor<uint32_t, T, PExtras>;                                \
    template class MaxIntermediateOrbitCompressor<uint64_t, T, PExtras>;

InstantiateMaxIntermediateOrbitCompressor(float, PerturbExtras::Disable);
InstantiateMaxIntermediateOrbitCompressor(float, PerturbExtras::Bad);
InstantiateMaxIntermediateOrbitCompressor(float, PerturbExtras::SimpleCompression);

InstantiateMaxIntermediateOrbitCompressor(double, PerturbExtras::Disable);
InstantiateMaxIntermediateOrbitCompressor(double, PerturbExtras::Bad);
InstantiateMaxIntermediateOrbitCompressor(double, PerturbExtras::SimpleCompression);

InstantiateMaxIntermediateOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::Disable);
InstantiateMaxIntermediateOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::Bad);
InstantiateMaxIntermediateOrbitCompressor(CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression);

InstantiateMaxIntermediateOrbitCompressor(HDRFloat<float>, PerturbExtras::Disable);
InstantiateMaxIntermediateOrbitCompressor(HDRFloat<float>, PerturbExtras::Bad);
InstantiateMaxIntermediateOrbitCompressor(HDRFloat<float>, PerturbExtras::SimpleCompression);

InstantiateMaxIntermediateOrbitCompressor(HDRFloat<double>, PerturbExtras::Disable);
InstantiateMaxIntermediateOrbitCompressor(HDRFloat<double>, PerturbExtras::Bad);
InstantiateMaxIntermediateOrbitCompressor(HDRFloat<double>, PerturbExtras::SimpleCompression);

InstantiateMaxIntermediateOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable);
InstantiateMaxIntermediateOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad);
InstantiateMaxIntermediateOrbitCompressor(HDRFloat<CudaDblflt<MattDblflt>>,
                                          PerturbExtras::SimpleCompression);

} // namespace FractalShark
