#pragma once

#include "ATInfo.h"
#include "GPU_LAInfoDeep.h"
#include "HDRFloatComplex.h"
#include "LAInfoI.h"
#include "LAReference.h"
#include "LAstep.h"
#include "Vectors.h"
#include <algorithm>
#include <cstddef>
#include <memory>

namespace FractalShark::LA {
enum class StorageLocation { DevicePreferred, Host };
}

namespace FractalShark {

template <typename IterType, class Float, class SubType> class GPU_LAReference {
private:
    static constexpr bool IsHDR = std::is_same<Float, HDRFloat<float>>::value ||
                                  std::is_same<Float, HDRFloat<double>>::value ||
                                  std::is_same<Float, HDRFloat<CudaDblflt<MattDblflt>>>::value;
    using HDRFloatComplex = std::conditional_t<IsHDR,
                                               FractalShark::HDRFloatComplex<SubType>,
                                               FractalShark::FloatComplex<SubType>>;

public:
    template <class T2, class SubType2, PerturbExtras OtherPExtras>
    __host__ GPU_LAReference(const LAReference<IterType, T2, SubType2, OtherPExtras> &other,
                             cudaStream_t stream);
    template <class T2, class SubType2, PerturbExtras OtherPExtras>
    __host__ GPU_LAReference(const LAReference<IterType, T2, SubType2, OtherPExtras> &other,
                             cudaStream_t stream,
                             FractalShark::LA::StorageLocation location);
    __host__ GPU_LAReference(const GPU_LAReference &other);
    __host__ GPU_LAReference(GPU_LAReference &&other);
    __host__ GPU_LAReference();
    ~GPU_LAReference();

    GPU_LAReference &operator=(const GPU_LAReference &other) = delete;
    GPU_LAReference &operator=(GPU_LAReference &&other) = delete;

private:
    bool m_UseAT;

    ATInfo<IterType, Float, SubType> m_AT;

public:
    IterType LAStageCount;

    bool isValid;

    cudaError_t m_Err;

    bool m_Owned;

    // Table-level eligibility is independent of a particular pixel's dc.
    __host__ bool
    HasUsableAT() const
    {
        return isValid && m_UseAT;
    }

    // Borrow the same uploaded rows for a transform-off control. The caller
    // must retain the owning descriptor through completion on its stream.
    __host__ GPU_LAReference
    WithoutTransform() const
    {
        GPU_LAReference view{*this};
        view.m_UseAT = false;
        return view;
    }

    uint32_t
    CheckValid() const
    {
        return m_Err;
    }

private:
    static constexpr int MaxLAStages = 1024;
    static constexpr int DEFAULT_SIZE = 10000;

    template <class Destination, class Source>
    static cudaError_t
    UploadConverted(Destination *destination, const GrowableVector<Source> &source, cudaStream_t stream)
    {
        constexpr size_t stagingBytes = 8 * 1024 * 1024;
        const size_t chunkSize = std::min(source.GetSize(), stagingBytes / sizeof(Destination));
        auto staging = std::make_unique<Destination[]>(chunkSize);
        for (size_t begin = 0; begin < source.GetSize(); begin += chunkSize) {
            const size_t count = std::min(chunkSize, source.GetSize() - begin);
            for (size_t i = 0; i < count; ++i) {
                staging[i] = source[begin + i];
            }
            const auto copied = cudaMemcpyAsync(destination + begin,
                                                staging.get(),
                                                count * sizeof(Destination),
                                                cudaMemcpyDefault,
                                                stream);
            // Synchronize even after an error so staging storage is never released in flight.
            const auto completed = cudaStreamSynchronize(stream);
            if (copied != cudaSuccess) {
                return copied;
            }
            if (completed != cudaSuccess) {
                return completed;
            }
        }
        return cudaSuccess;
    }

    GPU_LAInfoDeep<IterType, Float, SubType> *__restrict__ LAs;
    size_t NumLAs;
    // Directory words form a separately placed allocation. Keeping them on
    // the device is useful even when the coefficients require host mapping.
    LA::RowDirectory<IterType> m_Directory{};
    size_t m_IndexWords{};
    bool m_HostIndex{};

    LAStageInfo<IterType, Float> *__restrict__ LAStages;
    size_t NumLAStages;

    bool AllocHostLA;
    bool AllocHostLAStages;

    cudaStream_t m_Stream;

public:
    // The caller must be in the row allocation's address space. Diagnostics
    // use the same uploaded coefficients when replaying admission rules.
    CUDA_CRAP const GPU_LAInfoDeep<IterType, Float, SubType> &
    GetRow(IterType index) const
    {
        return LAs[m_Directory.Locate(index).Physical];
    }

    CUDA_CRAP const LAStageInfo<IterType, Float> &
    GetStage(IterType index) const
    {
        return LAStages[index];
    }

    CUDA_CRAP IterType
    NextAt(IterType index, IterType denseNext) const
    {
        return m_Directory.Locate(index).Next(denseNext);
    }

    size_t
    StorageBytes(bool host) const
    {
        return (AllocHostLA == host ? NumLAs * sizeof(*LAs) : 0) +
               (AllocHostLAStages == host ? NumLAStages * sizeof(*LAStages) : 0) +
               (m_HostIndex == host ? m_IndexWords * sizeof(uint32_t) : 0);
    }

    CUDA_CRAP bool
    IsValid() const
    {
        return isValid;
    }
    CUDA_CRAP IterType
    GetLAStageCount() const
    {
        return LAStageCount;
    }
    CUDA_CRAP void
    InitializePixel(IterType maxIterations,
                    const HDRFloatComplex &deltaC,
                    IterType &iterations,
                    HDRFloatComplex &deltaZ) const
    {
        m_AT.InitializePixel(isValid && m_UseAT,
                             maxIterations,
                             deltaC,
                             HDRFloatComplex{Float{0}, Float{0}},
                             iterations,
                             deltaZ);
    }

    template <class Observer>
    CUDA_CRAP void
    InitializeObserved(IterType limit,
                       const HDRFloatComplex &dc,
                       IterType &count,
                       HDRFloatComplex &delta,
                       Observer &observer) const
    {
        m_AT.InitializePixel(
            isValid && m_UseAT, limit, dc, HDRFloatComplex{Float{0}, Float{0}}, count, delta, observer);
    }

    CUDA_CRAP bool IsLAStageInvalid(IterType stageIndex, HDRFloatComplex dc) const;
    CUDA_CRAP IterType getLAIndex(IterType CurrentLAStage) const;
    CUDA_CRAP IterType getMacroItCount(IterType CurrentLAStage) const;
    CUDA_CRAP GPU_LAstep<IterType, Float, SubType> getLA(IterType laIndex,
                                                         HDRFloatComplex deltaZ,
                                                         const HDRFloatComplex &deltaC,
                                                         IterType stageIteration,
                                                         IterType iterations,
                                                         IterType maxIterations) const;
};

template <typename IterType, class Float, class SubType>
template <class T2, class SubType2, PerturbExtras OtherPExtras>
__host__
GPU_LAReference<IterType, Float, SubType>::GPU_LAReference<T2, SubType2, OtherPExtras>(
    const LAReference<IterType, T2, SubType2, OtherPExtras> &other, cudaStream_t stream)
    : GPU_LAReference{other, stream, FractalShark::LA::StorageLocation::DevicePreferred}
{
}

template <typename IterType, class Float, class SubType>
template <class T2, class SubType2, PerturbExtras OtherPExtras>
__host__
GPU_LAReference<IterType, Float, SubType>::GPU_LAReference<T2, SubType2, OtherPExtras>(
    const LAReference<IterType, T2, SubType2, OtherPExtras> &other,
    cudaStream_t stream,
    FractalShark::LA::StorageLocation location)
    : m_UseAT{other.m_UseAT}, m_AT{other.m_AT}, LAStageCount{other.GetLAStageCount()},
      isValid{other.IsValid()}, m_Err{}, m_Owned(true), LAs{}, NumLAs{}, LAStages{}, NumLAStages{},
      AllocHostLA{}, AllocHostLAStages{}, m_Stream{stream}
{

    if (other.GetLAs().GetSize() == 0 || other.GetLAStages().GetSize() == 0) {
        isValid = false;
        LAStageCount = 0;
        return;
    }

    const auto &index = other.GetRowIndex();
    if (index.WordCount()) {
        uint32_t *words{};
        const auto bytes = index.WordCount() * sizeof(uint32_t);
        m_Err = location == LA::StorageLocation::Host ? cudaErrorMemoryAllocation
                                                      : cudaMallocAsync(&words, bytes, stream);
        if (m_Err == cudaErrorMemoryAllocation) {
            if (location != LA::StorageLocation::Host)
                cudaGetLastError();
            m_Err = cudaMallocHost(&words, bytes);
            m_HostIndex = true;
        }
        if (m_Err != cudaSuccess)
            return;
        m_IndexWords = index.WordCount();
        m_Directory = {words, words + index.RecordWords()};
        m_Err = cudaMemcpyAsync(words, index.View().Records, bytes, cudaMemcpyDefault, stream);
        if (m_Err != cudaSuccess)
            return;
    }
    GPU_LAInfoDeep<IterType, Float, SubType> *tempLAs{};
    LAStageInfo<IterType, Float> *tempLAStages{};

    const auto LAMemToAllocate =
        other.GetLAs().GetSize() * sizeof(GPU_LAInfoDeep<IterType, Float, SubType>);
    m_Err = location == FractalShark::LA::StorageLocation::Host
                ? cudaErrorMemoryAllocation
                : cudaMallocAsync(&tempLAs, LAMemToAllocate, stream);
    if (m_Err != cudaSuccess) {
        if (m_Err != cudaErrorMemoryAllocation)
            return;
        if (location != LA::StorageLocation::Host)
            cudaGetLastError();
        AllocHostLA = true;
        m_Err = cudaMallocHost(&tempLAs, LAMemToAllocate);
        if (m_Err != cudaSuccess) {
            return;
        }
    }

    LAs = tempLAs;
    NumLAs = other.GetLAs().GetSize();

    const auto LAStageMemoryToAllocate =
        other.GetLAStages().GetSize() * sizeof(LAStageInfo<IterType, Float>);
    m_Err = location == FractalShark::LA::StorageLocation::Host
                ? cudaErrorMemoryAllocation
                : cudaMallocAsync(&tempLAStages, LAStageMemoryToAllocate, stream);
    if (m_Err != cudaSuccess) {
        if (m_Err != cudaErrorMemoryAllocation)
            return;
        if (location != LA::StorageLocation::Host)
            cudaGetLastError();
        AllocHostLAStages = true;
        m_Err = cudaMallocHost(&tempLAStages, LAStageMemoryToAllocate);
        if (m_Err != cudaSuccess) {
            return;
        }
    }

    LAStages = tempLAStages;
    NumLAStages = other.GetLAStages().GetSize();

    if constexpr (std::is_same<Float, T2>::value && std::is_same<SubType, SubType2>::value) {

        check_size<Float, T2>();
        check_size<SubType, SubType2>();
        check_size<typename GPU_LAInfoDeep<IterType, Float, SubType>::HDRFloatComplex,
                   typename LAInfoDeep<IterType, Float, SubType, OtherPExtras>::HDRFloatComplex>();
        check_size<typename GPU_LAInfoDeep<IterType, Float, SubType>::HDRFloat,
                   typename LAInfoDeep<IterType, Float, SubType, OtherPExtras>::HDRFloat>();

        FractalShark::LA::CheckRowLayout<LAInfoDeep<IterType, Float, SubType, OtherPExtras>,
                                         GPU_LAInfoDeep<IterType, Float, SubType>>();

        check_size<GPU_LAInfoDeep<IterType, Float, SubType>,
                   LAInfoDeep<IterType, Float, SubType, OtherPExtras>>();

        m_Err =
            cudaMemcpyAsync(LAs,
                            other.GetLAs().GetData(),
                            sizeof(GPU_LAInfoDeep<IterType, Float, SubType>) * other.GetLAs().GetSize(),
                            cudaMemcpyDefault,
                            stream);
        if (m_Err != cudaSuccess) {
            return;
        }
    } else {
        m_Err = UploadConverted(LAs, other.GetLAs(), stream);
        if (m_Err != cudaSuccess) {
            return;
        }
    }

    if constexpr (std::is_same_v<Float, T2>) {
        static_assert(std::is_standard_layout_v<LAStageInfo<IterType, Float>>);
        static_assert(std::is_trivially_copy_assignable_v<LAStageInfo<IterType, Float>>);
        m_Err = cudaMemcpyAsync(LAStages,
                                other.GetLAStages().GetData(),
                                sizeof(LAStageInfo<IterType, Float>) * other.GetLAStages().GetSize(),
                                cudaMemcpyDefault,
                                stream);
    } else {
        m_Err = UploadConverted(LAStages, other.GetLAStages(), stream);
    }
    if (m_Err != cudaSuccess) {
        return;
    }
}

template <typename IterType, class Float, class SubType>
GPU_LAReference<IterType, Float, SubType>::~GPU_LAReference()
{
    if (m_Owned) {
        if (AllocHostLA || AllocHostLAStages || m_HostIndex) {
            cudaStreamSynchronize(m_Stream);
        }
        if (auto *words = const_cast<uint32_t *>(m_Directory.Records)) {
            if (m_HostIndex)
                cudaFreeHost(words);
            else
                cudaFreeAsync(words, m_Stream);
        }
        if (LAs != nullptr) {
            if (AllocHostLA) {
                cudaFreeHost(LAs);
            } else {
                cudaFreeAsync(LAs, m_Stream);
            }

            LAs = nullptr;
        }

        if (LAStages != nullptr) {
            if (AllocHostLAStages) {
                cudaFreeHost(LAStages);
            } else {
                cudaFreeAsync(LAStages, m_Stream);
            }

            LAStages = nullptr;
        }
    }
}

template <typename IterType, class Float, class SubType>
__host__
GPU_LAReference<IterType, Float, SubType>::GPU_LAReference()
    : m_UseAT{false}, m_AT{}, LAStageCount{}, isValid{false}, m_Err{cudaSuccess}, m_Owned{true}, LAs{},
      NumLAs{}, LAStages{}, NumLAStages{}, AllocHostLA{}, AllocHostLAStages{}, m_Stream{}
{
}

template <typename IterType, class Float, class SubType>
__host__
GPU_LAReference<IterType, Float, SubType>::GPU_LAReference(GPU_LAReference &&other)
{
    m_UseAT = other.m_UseAT;
    m_AT = other.m_AT;
    LAStageCount = other.LAStageCount;
    isValid = other.isValid;
    m_Err = other.m_Err;
    m_Owned = other.m_Owned;
    LAs = other.LAs;
    NumLAs = other.NumLAs;
    m_Directory = other.m_Directory;
    m_IndexWords = other.m_IndexWords;
    m_HostIndex = other.m_HostIndex;
    LAStages = other.LAStages;
    NumLAStages = other.NumLAStages;
    AllocHostLA = other.AllocHostLA;
    AllocHostLAStages = other.AllocHostLAStages;
    m_Stream = other.m_Stream;

    other.m_UseAT = false;
    other.m_AT = ATInfo<IterType, Float, SubType>{};
    other.LAStageCount = 0;
    other.isValid = false;
    other.m_Err = cudaSuccess;
    other.m_Owned = false;
    other.LAs = nullptr;
    other.NumLAs = 0;
    other.m_Directory = {};
    other.m_IndexWords = 0;
    other.m_HostIndex = false;
    other.LAStages = nullptr;
    other.NumLAStages = 0;
    other.AllocHostLA = false;
    other.AllocHostLAStages = false;
    other.m_Stream = nullptr;
}

template <typename IterType, class Float, class SubType>
__host__
GPU_LAReference<IterType, Float, SubType>::GPU_LAReference(const GPU_LAReference &other)
    : m_UseAT{other.m_UseAT}, m_AT{other.m_AT}, LAStageCount{other.LAStageCount}, isValid{other.isValid},
      m_Err{cudaSuccess}, m_Owned{false}, LAs{other.LAs}, NumLAs{other.NumLAs},
      m_Directory{other.m_Directory}, m_IndexWords{other.m_IndexWords}, m_HostIndex{other.m_HostIndex},
      LAStages{other.LAStages}, NumLAStages{other.NumLAStages}, AllocHostLA{other.AllocHostLA},
      AllocHostLAStages{other.AllocHostLAStages}, m_Stream{other.m_Stream}
{
}

template <typename IterType, class Float, class SubType>
CUDA_CRAP bool
GPU_LAReference<IterType, Float, SubType>::IsLAStageInvalid(IterType stageIndex,
                                                            HDRFloatComplex dc) const
{
    return FractalShark::LA::IsThresholdExceeded(dc, GetStage(stageIndex).LAThresholdC);
}

template <typename IterType, class Float, class SubType>
CUDA_CRAP IterType
GPU_LAReference<IterType, Float, SubType>::getLAIndex(IterType CurrentLAStage) const
{
    return GetStage(CurrentLAStage).LAIndex;
}

template <typename IterType, class Float, class SubType>
CUDA_CRAP IterType
GPU_LAReference<IterType, Float, SubType>::getMacroItCount(IterType CurrentLAStage) const
{
    return GetStage(CurrentLAStage).MacroItCount;
}

template <typename IterType, class Float, class SubType>
CUDA_CRAP GPU_LAstep<IterType, Float, SubType>
GPU_LAReference<IterType, Float, SubType>::getLA(IterType laIndex,
                                                 HDRFloatComplex deltaZ,
                                                 const HDRFloatComplex &deltaC,
                                                 IterType stageIteration,
                                                 IterType iterations,
                                                 IterType maxIterations) const
{
    const IterType entryIndex = laIndex + stageIteration;
    const auto location = m_Directory.Locate(entryIndex);
    const auto &entry = LAs[location.Physical];
    const LAInfoI<IterType> &metadata = entry.GetLAi();
    GPU_LAstep<IterType, Float, SubType> las;
    const bool usable = iterations + metadata.StepLength <= maxIterations &&
                        !FractalShark::LA::IsThresholdExceeded(deltaC, entry.LAThresholdC);
    if (usable) {
        las = entry.Prepare(deltaZ);
        if (!las.unusable) {
            las.LAjdeep = &entry;
            las.Refp1Deep = GetRow(entryIndex + 1).getRef();
            las.step = metadata.StepLength;
        }
    }

    las.nextStageLAindex = location.Next(metadata.NextStageLAIndex);

    return las;
}

} // namespace FractalShark
