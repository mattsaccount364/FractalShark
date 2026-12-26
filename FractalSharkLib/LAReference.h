#pragma once

#include "TaskWorkers.h"

#include "BenchmarkData.h"
#include "HDRFloat.h"
#include "Introspection.h"
#include "LAInfoDeep.h"
#include "LAInfoI.h"
#include "LAstep.h"
#include "Vectors.h"
#include <cmath>
#include <cstring>

#include <thread>
#include <vector>

namespace FractalShark {

template <typename IterType, class HDRFloat, class SubType> class ATInfo;

template <typename IterType, class Float> class LAStageInfo;

class RefOrbitCalc;

// Only attached by native tests. Times are nanoseconds. Worker times share
// one origin just before launch. Stage zero includes merge and verification.
struct LAConstructionStudy {
    struct Worker {
        uint64_t Begin{};
        uint64_t End{};
        uint64_t BoundaryWait{};
        size_t Rows{};
    };
    std::vector<Worker> Workers;
    uint64_t Launched{};
    uint64_t Joined{};
    uint64_t Verification{};
    uint64_t Planning{};
    size_t ParallelStages{};
    size_t PeakStageWorkers{};
    uint64_t StageZero{};
    uint64_t Merge{};
    uint64_t Composition{};
    uint64_t Transform{};
    size_t Ranges{};
    size_t CopiedRows{};
    bool Identical{true};
};

template <typename IterType, class T, PerturbExtras PExtras> class RuntimeDecompressor;

template <typename IterType, class T, PerturbExtras PExtras> class PerturbationResults;

template <typename IterType, class T, class SubType> class GPU_LAReference;

void SetCopyThreadDescription();

// Note: The helper functions in this header cannot be moved to the .cpp file
// unless we can properly instantiate the template with CudaDblflt, which we
// currently cannot do.
template <typename IterType, class Float, class SubType, PerturbExtras PExtras> class LAReference {
private:
    static constexpr bool IsHDR =
        std::is_same<Float, FractalShark::HDRFloat<float>>::value ||
        std::is_same<Float, FractalShark::HDRFloat<double>>::value ||
        std::is_same<Float, FractalShark::HDRFloat<CudaDblflt<MattDblflt>>>::value ||
        std::is_same<Float, FractalShark::HDRFloat<CudaDblflt<dblflt>>>::value;
    using FloatComplexT = std::conditional<IsHDR,
                                           FractalShark::HDRFloatComplex<SubType>,
                                           FractalShark::FloatComplex<SubType>>::type;

    template <typename OtherIterType, class OtherFloat, class OtherSubType> friend class GPU_LAReference;

    // TODO this is overly broad -- many types don't need these friends
    friend class LAReference<IterType, float, float, PExtras>;
    friend class LAReference<IterType, double, double, PExtras>;
    friend class LAReference<IterType, CudaDblflt<dblflt>, CudaDblflt<dblflt>, PExtras>;
    friend class LAReference<IterType, FractalShark::HDRFloat<float>, float, PExtras>;
    friend class LAReference<IterType, FractalShark::HDRFloat<double>, double, PExtras>;
    friend class LAReference<IterType,
                             FractalShark::HDRFloat<CudaDblflt<MattDblflt>>,
                             CudaDblflt<MattDblflt>,
                             PExtras>;
    friend class LAReference<IterType,
                             FractalShark::HDRFloat<CudaDblflt<dblflt>>,
                             CudaDblflt<dblflt>,
                             PExtras>;

    static const int lowBound = 64;
    static const int periodDivisor;

public:
    LAReference() = delete;
    LAReference(const LAReference &other) = delete;
    LAReference &operator=(const LAReference &other) = delete;
    LAReference &operator=(LAReference &&other) = delete;
    LAReference(LAReference &&other) = delete;

    LAReference(LAParameters parameters,
                AddPointOptions addPointOptions,
                std::wstring lasFilename,
                std::wstring laStagesFilename)
    requires(Introspection::TestPExtras<PExtras>::value)
        : LAReference(
              parameters, false, addPointOptions, std::move(lasFilename), std::move(laStagesFilename))
    {
    }

    LAReference(LAParameters parameters,
                bool useLAv3,
                AddPointOptions addPointOptions,
                std::wstring lasFilename,
                std::wstring laStagesFilename)
    requires(Introspection::TestPExtras<PExtras>::value)
        : m_AddPointOptions(addPointOptions), m_UseLAv3{useLAv3}, m_UseAT{}, m_AT{}, m_LAStageCount{},
          m_LAParameters{parameters}, m_IsValid{}, m_LAs(addPointOptions, lasFilename.c_str()),
          m_LAStages(addPointOptions, laStagesFilename.c_str()), m_BenchmarkDataLA{}
    {

        static_assert(PExtras != PerturbExtras::MaxCompression,
                      "MaxCompression not supported in LAReference");
    }

    LAReference(AddPointOptions addPointOptions, std::wstring lasFilename, std::wstring laStagesFilename)
    requires(Introspection::TestPExtras<PExtras>::value)
        : m_AddPointOptions(addPointOptions), m_UseAT{}, m_AT{}, m_LAStageCount{}, m_LAParameters{},
          m_IsValid{}, m_LAs(addPointOptions, lasFilename.c_str()),
          m_LAStages(addPointOptions, laStagesFilename.c_str()), m_BenchmarkDataLA{}
    {

        static_assert(PExtras != PerturbExtras::MaxCompression,
                      "MaxCompression not supported in LAReference");
    }

    ~LAReference()
    requires(Introspection::TestPExtras<PExtras>::value)
    = default;

    // A source orbit built for conversion to double-float may have a
    // different usable AT even if all detection exponents are identical.
    bool
    MatchesConstruction(const LAParameters &parameters, bool useLAv3, bool smallExponents) const
    {
        return m_UseLAv3 == useLAv3 && m_UseSmallExponents == smallExponents &&
               m_LAParameters == parameters;
    }

    bool
    WriteMetadata(std::ofstream &metafile) const
    {
        metafile << "LAReference:" << std::endl;
        metafile << "Construction: " << (m_UseLAv3 ? 3 : 2) << ' ' << m_UseSmallExponents << ' '
                 << static_cast<int>(m_LAParameters.GetThreading()) << std::endl;
        metafile << "AddPointOptions: " << static_cast<uint64_t>(m_AddPointOptions) << std::endl;
        metafile << "UseAT(bool): " << static_cast<uint64_t>(m_UseAT) << std::endl;
        metafile << "LAStageCount: " << static_cast<uint64_t>(m_LAStageCount) << std::endl;
        metafile << "IsValid(bool): " << static_cast<uint64_t>(m_IsValid) << std::endl;

        bool res = m_LAParameters.WriteMetadata(metafile);
        if (!res) {
            return false;
        }

        return m_AT.WriteMetadata(metafile);
    }

    bool
    ReadMetadata(std::ifstream &metafile)
    {
        std::string descriptorJunk;

        int version, smallExponents, threading;
        if (!(metafile >> descriptorJunk) || descriptorJunk != "LAReference:" ||
            !(metafile >> descriptorJunk >> version >> smallExponents >> threading) ||
            descriptorJunk != "Construction:" || (version != 2 && version != 3) ||
            (smallExponents != 0 && smallExponents != 1) ||
            (threading != static_cast<int>(LAParameters::LAThreadingAlgorithm::SingleThreaded) &&
             threading != static_cast<int>(LAParameters::LAThreadingAlgorithm::MultiThreaded))) {
            return false;
        }
        m_UseLAv3 = version == 3;
        m_UseSmallExponents = smallExponents != 0;
        m_LAParameters.SetThreading(static_cast<LAParameters::LAThreadingAlgorithm>(threading));

        auto convert = []<typename T>(const std::string &str) {
            return static_cast<T>(std::stoll(str));
        };

        {
            std::string addPointOptions;
            metafile >> descriptorJunk;
            metafile >> addPointOptions;
            m_AddPointOptions = convert.template operator()<AddPointOptions>(addPointOptions);
        }

        {
            std::string useAt;
            metafile >> descriptorJunk;
            metafile >> useAt;
            m_UseAT = convert.template operator()<bool>(useAt);
        }

        {
            std::string laStageCount;
            metafile >> descriptorJunk;
            metafile >> laStageCount;
            const uint64_t count = std::stoull(laStageCount);
            if (count > MaxLAStages) {
                return false;
            }
            m_LAStageCount = static_cast<IterType>(count);
        }

        {
            std::string isValid;
            metafile >> descriptorJunk;
            metafile >> isValid;
            m_IsValid = convert.template operator()<bool>(isValid);
        }

        bool res = m_LAParameters.ReadMetadata(metafile);
        if (!res) {
            return false;
        }

        return m_AT.ReadMetadata(metafile) && ValidateTables();
    }

    bool
    ValidateTables() const
    {
        if (m_LAStageCount > MaxLAStages || m_LAStageCount > m_LAStages.GetSize()) {
            return false;
        }
        size_t nextIndex = 0;
        for (IterType stage = 0; stage < m_LAStageCount; ++stage) {
            const auto &descriptor = m_LAStages[stage];
            const size_t index = descriptor.LAIndex;
            const size_t count = descriptor.MacroItCount;
            if (index != nextIndex || index >= m_LAs.GetSize() || count == 0 ||
                count >= m_LAs.GetSize() - index) {
                return false;
            }
            nextIndex = index + count + 1;
        }
        return !m_IsValid || m_LAStageCount != 0;
    }

    template <class OtherT, class Other>
    void
    CopyLAReference(const LAReference<IterType, OtherT, Other, PExtras> &other)
    {
        CopyLAReference(m_StandaloneWorkers, other);
    }

    template <class OtherT, class Other>
    void
    CopyLAReference(Platform::TaskWorkers &team,
                    const LAReference<IterType, OtherT, Other, PExtras> &other)
    {
        // m_AddPointOptions is defined at construction time and not changed here.
        m_UseLAv3 = other.m_UseLAv3;
        m_UseSmallExponents = other.m_UseSmallExponents;
        m_UseAT = other.m_UseAT;
        m_AT = other.m_AT;
        m_LAStageCount = other.m_LAStageCount;
        m_IsValid = other.m_IsValid;
        m_LAParameters = other.m_LAParameters;

        m_LAs.MutableResize(other.m_LAs.GetSize());

        // Split other.m_LAs across multiple threads.
        // Use std::hardware_concurrency() to determine the number of threads.
        // Each thread will get a range of indices to copy.
        // Each thread will copy the range of indices to m_LAs.
        const auto workPerThread = 1'000'000;
        const auto altNumThreads = other.m_LAs.GetSize() / workPerThread;
        const auto maxThreads = std::thread::hardware_concurrency();
        const auto numThreadsMaybeZero = altNumThreads > maxThreads ? maxThreads : altNumThreads;
        const auto numThreads = numThreadsMaybeZero == 0 ? 1 : numThreadsMaybeZero;
        auto numElementsPerThread = other.m_LAs.GetSize() / numThreads;

        auto oneThread = [&](size_t start, size_t end) {
            SetCopyThreadDescription();
            for (size_t i = start; i < end; i++) {
                m_LAs[i] = other.m_LAs[i];
            }
        };

        if (numThreads == 1) {
            for (size_t i = 0; i < other.m_LAs.GetSize(); ++i)
                m_LAs[i] = other.m_LAs[i];
        } else {
            team.Run(numThreads, [&](size_t i) {
                const size_t start = i * numElementsPerThread;
                oneThread(start,
                          i + 1 == numThreads ? other.m_LAs.GetSize() : start + numElementsPerThread);
            });
        }

        m_LAStages.MutableResize(other.m_LAStages.GetSize());
        for (size_t i = 0; i < other.m_LAStages.GetSize(); i++) {
            m_LAStages[i] = other.m_LAStages[i];
        }

        m_BenchmarkDataLA = other.m_BenchmarkDataLA;
    }

    bool
    IsValid() const
    {
        return m_IsValid;
    }

    void
    InitializePixel(IterType maxIterations,
                    const FloatComplexT &deltaC,
                    IterType &iterations,
                    FloatComplexT &deltaZ) const
    {
        m_AT.InitializePixel(
            m_IsValid && m_UseAT, maxIterations, deltaC, FloatComplexT{}, iterations, deltaZ);
    }

    template <class Observer>
    void
    InitializePixel(IterType maxIterations,
                    const FloatComplexT &deltaC,
                    IterType &iterations,
                    FloatComplexT &deltaZ,
                    Observer &observer) const
    {
        m_AT.InitializePixel(
            m_IsValid && m_UseAT, maxIterations, deltaC, FloatComplexT{}, iterations, deltaZ, observer);
    }

    IterType
    GetLAStageCount() const
    {
        return m_LAStageCount;
    }

    GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>> &
    GetLAs()
    {
        return m_LAs;
    }

    const GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>> &
    GetLAs() const
    {
        return m_LAs;
    }

    GrowableVector<LAStageInfo<IterType, Float>> &
    GetLAStages()
    {
        return m_LAStages;
    }

    const GrowableVector<LAStageInfo<IterType, Float>> &
    GetLAStages() const
    {
        return m_LAStages;
    }

private:
    AddPointOptions m_AddPointOptions;
    bool m_UseLAv3{};
    bool m_UseSmallExponents{};
    bool m_UseAT;
    ATInfo<IterType, Float, SubType> m_AT;
    IterType m_LAStageCount;
    LAParameters m_LAParameters;
    bool m_IsValid;

    static constexpr int MaxLAStages = 1024;
    GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>> m_LAs;
    GrowableVector<LAStageInfo<IterType, Float>> m_LAStages;

    BenchmarkData m_BenchmarkDataLA;
    LAConstructionStudy *m_Study{};
    // Standalone builders have no enclosing calculator. Cached tables use
    // the calculator's teams instead, leaving this group empty.
    Platform::TaskWorkers m_StandaloneWorkers;

    using ConstructionEntry = LAConstructionEntry<IterType, Float, SubType, PExtras>;
    class ConstructionTable {
        GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>> &m_Rows;
        GrowableVector<LAConstructionInfo<Float>> m_Info;

    public:
        ConstructionTable(GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>> &rows,
                          AddPointOptions options,
                          const std::wstring &filename)
            : m_Rows{rows},
              m_Info{options == AddPointOptions::DontSave ? options : AddPointOptions::EnableWithoutSave,
                     filename.c_str()}
        {
        }
        ConstructionTable(ConstructionTable &&) = default;
        ConstructionTable(const ConstructionTable &) = delete;
        size_t
        GetSize() const
        {
            return m_Rows.GetSize();
        }
        ConstructionEntry
        operator[](size_t index) const
        {
            return {m_Rows[index], m_Info[index]};
        }
        void
        PushBack(const ConstructionEntry &entry)
        {
            if (m_Rows.GetSize() == m_Rows.GetCapacity()) {
                constexpr size_t growth = 256 * 1024 * 1024 /
                                          (sizeof(LAInfoDeep<IterType, Float, SubType, PExtras>) +
                                           sizeof(LAConstructionInfo<Float>));
                m_Rows.MutableReserveKeepFileSize(m_Rows.GetSize() + growth);
            }
            if (m_Info.GetCapacity() < m_Rows.GetCapacity()) {
                m_Info.MutableReserveKeepFileSize(m_Rows.GetCapacity());
            }
            m_Rows.PushBack(entry);
            m_Info.PushBack(entry.m_Construction);
        }
        void
        PopBack()
        {
            m_Rows.PopBack();
            m_Info.PopBack();
        }
        void
        ResizeBoth(size_t size)
        {
            m_Rows.MutableResize(size);
            m_Info.MutableResize(size);
        }

        // Keep the coefficient and construction metadata at the same offset.
        void
        CopyAt(const ConstructionTable &other, size_t begin)
        {
            if (other.GetSize() == 0)
                return;
            std::memcpy(m_Rows.GetData() + begin,
                        other.m_Rows.GetData(),
                        other.GetSize() * sizeof(LAInfoDeep<IterType, Float, SubType, PExtras>));
            std::memcpy(m_Info.GetData() + begin,
                        other.m_Info.GetData(),
                        other.GetSize() * sizeof(LAConstructionInfo<Float>));
        }

        bool
        MatchesAt(const ConstructionTable &other, size_t begin) const
        {
            return other.GetSize() == 0 ||
                   (std::memcmp(
                        m_Rows.GetData() + begin,
                        other.m_Rows.GetData(),
                        other.GetSize() * sizeof(LAInfoDeep<IterType, Float, SubType, PExtras>)) == 0 &&
                    std::memcmp(m_Info.GetData() + begin,
                                other.m_Info.GetData(),
                                other.GetSize() * sizeof(LAConstructionInfo<Float>)) == 0);
        }
        const LAConstructionInfo<Float> *
        Info() const
        {
            return m_Info.GetData();
        }

        // ResizeBoth must complete before workers read the child block or
        // write distinct slots in the new block. Neither mapping can move.
        void
        StoreAt(size_t index, const ConstructionEntry &entry)
        {
            m_Rows[index] = entry;
            m_Info[index] = entry.m_Construction;
        }
    };

    struct OrbitStageState {
        ConstructionEntry m_LA;
        LAInfoI<IterType> m_LAI;
        IterType m_Index{};
        IterType m_Period{};
        IterType m_PeriodBegin{};
        IterType m_PeriodEnd{};
    };

    void ComposePlannedStage(Platform::TaskWorkers &team,
                             const LAParametersRuntime<Float> &parameters,
                             ConstructionTable &table,
                             const LAStageInfo<IterType, Float> &children,
                             const OrbitStageState &seed,
                             IterType nextChild,
                             size_t workers);

    IterType LAsize();
    static IterType CalculatePeriod(IterType maxRefIteration, double ratio, IterType stepLength);
    template <typename PerturbType>
    bool InitializeOrbitStage(const LAParametersRuntime<Float> &parameters,
                              const PerturbationResults<IterType, PerturbType, PExtras> &results,
                              IterType maxRefIteration,
                              RuntimeDecompressor<IterType, Float, PExtras> &decompressor,
                              OrbitStageState &state,
                              ConstructionTable &constructionTable)
    requires(PExtras != PerturbExtras::MaxCompression);

    template <typename PerturbType>
    ConstructionEntry MakeOrbitEntry(const LAParametersRuntime<Float> &parameters,
                                     const PerturbationResults<IterType, PerturbType, PExtras> &results,
                                     RuntimeDecompressor<IterType, Float, PExtras> &decompressor,
                                     IterType index,
                                     bool appendNext);

    void
    AppendTerminalEntry(const LAParametersRuntime<Float> &parameters,
                        FloatComplexT ref,
                        ConstructionTable &constructionTable)
    {
        constructionTable.PushBack(ConstructionEntry{parameters, ref});
    }

    template <typename PerturbType>
    bool CreateLAFromOrbit(
        const LAParametersRuntime<Float> &parameters,
        const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
        IterType maxRefIteration,
        ConstructionTable &constructionTable)
    requires(PExtras != PerturbExtras::MaxCompression);
    template <typename PerturbType>
    bool CreateLAFromOrbitMT(
        Platform::TaskWorkers &team,
        const LAParametersRuntime<Float> &parameters,
        const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
        IterType maxRefIteration,
        ConstructionTable &constructionTable)
    requires(PExtras != PerturbExtras::MaxCompression);
    template <typename PerturbType>
    bool CreateNewLAStage(Platform::TaskWorkers &team,
                          const LAParametersRuntime<Float> &parameters,
                          const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
                          IterType maxRefIteration,
                          ConstructionTable &constructionTable);

public:
    // The caller keeps the observation alive for the duration of construction.
    void
    ObserveConstruction(LAConstructionStudy *study)
    {
        m_Study = study;
    }

    template <typename PerturbType>
    void
    GenerateApproximationData(const PerturbationResults<IterType, PerturbType, PExtras> &results,
                              Float radius,
                              bool useSmallExponents)
    requires(PExtras != PerturbExtras::MaxCompression)
    {
        GenerateApproximationData(m_StandaloneWorkers, results, radius, useSmallExponents);
    }

    template <typename PerturbType>
    void GenerateApproximationData(
        Platform::TaskWorkers &team,
        const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
        Float radius,
        bool UseSmallExponents)
    requires(PExtras != PerturbExtras::MaxCompression);

    const BenchmarkData &
    GetBenchmarkLA() const
    {
        return m_BenchmarkDataLA;
    }

private:
    void CreateATFromLA(Float radius, bool UseSmallExponents);

public:
    bool IsLAStageInvalid(IterType stageIndex, FloatComplexT dc) const;
    IterType getLAIndex(IterType CurrentLAStage);
    IterType getMacroItCount(IterType CurrentLAStage);

    // Make preparation visible to the shared traversal so the step stays in the pixel loop.
#if defined(_MSC_VER) && !defined(__CUDACC__)
    __forceinline
#endif
        LAstep<IterType, Float, SubType, PExtras>
        getLA(IterType laIndex,
              FloatComplexT deltaZ,
              const FloatComplexT &deltaC,
              IterType stageIteration,
              IterType iterations,
              IterType maxIterations)
    {
        const IterType entryIndex = laIndex + stageIteration;
        const auto &laEntry = m_LAs[entryIndex];
        const LAInfoI<IterType> &metadata = laEntry.GetLAi();
        LAstep<IterType, Float, SubType, PExtras> step;

        const IterType stepLength = metadata.StepLength;
        // The stage gate only checks its origin row. This limit belongs to the current row.
        const bool usable = iterations + stepLength <= maxIterations &&
                            !FractalShark::LA::IsThresholdExceeded(deltaC, laEntry.LAThresholdC);
        if (usable) {
            step = laEntry.Prepare(deltaZ);
            if (!step.unusable) {
                step.LAjdeep = &laEntry;
                step.Refp1Deep = (FloatComplexT)m_LAs[entryIndex + 1].getRef();
                step.step = metadata.StepLength;
            }
        } else {
            step = LAstep<IterType, Float, SubType, PExtras>();
            step.unusable = true;
        }

        step.nextStageLAindex = metadata.NextStageLAIndex;
        return step;
    }
};

} // namespace FractalShark
