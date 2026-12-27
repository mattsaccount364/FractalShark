#pragma once

#include "TaskWorkers.h"

#include "BenchmarkData.h"
#include "HDRFloat.h"
#include "Introspection.h"
#include "LAInfoDeep.h"
#include "LAInfoI.h"
#include "LARowStorage.h"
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
    size_t MergeBatches{};
    // Allow a small fixture to exercise the same staged release as large tables.
    size_t MergeRowLimit{SIZE_MAX};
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
        if (m_UseLAv3 != useLAv3 || m_UseSmallExponents != smallExponents)
            return false;
        // Default and the corresponding explicit divisor describe the same
        // table. For a large reference this distinction can save a complete
        // rebuild and re-upload in either renderer.
        constexpr bool waypoints = PExtras == PerturbExtras::SimpleCompression;
        if (m_LAParameters.PeriodDivisor(waypoints) != parameters.PeriodDivisor(waypoints))
            return false;
        auto comparable = parameters;
        comparable.SetGrouping(m_LAParameters.GetGrouping());
        return m_LAParameters == comparable;
    }

    bool
    WriteMetadata(std::ofstream &metafile) const
    {
        metafile << std::dec << "LAReference:" << std::endl;
        metafile << "Construction: " << (m_UseLAv3 ? 3 : 2) << ' ' << m_UseSmallExponents << ' '
                 << static_cast<int>(m_LAParameters.GetThreading()) << std::endl;
        metafile << "RowStorage: " << static_cast<int>(m_LAParameters.GetStorage()) << ' '
                 << LogicalRows() << ' ' << m_Index.RecordWords() << std::endl;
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
    ReadMetadata(std::ifstream &metafile, size_t orbitCount)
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

        int storage;
        size_t logical, records;
        if (!(metafile >> std::dec >> descriptorJunk >> storage >> logical >> records) ||
            descriptorJunk != "RowStorage:" ||
            (storage != static_cast<int>(LAParameters::Storage::Dense) &&
             storage != static_cast<int>(LAParameters::Storage::Deduplicated)))
            return false;
        m_LAParameters.SetStorage(static_cast<LAParameters::Storage>(storage));
        if (UsesDeduplication()) {
            if (!m_Index.Open(m_LAs.GetFilename(), logical, records, m_LAs.GetSize()))
                return false;
        } else if (records || logical != m_LAs.GetSize())
            return false;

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

        return m_AT.ReadMetadata(metafile) && ValidateTablesForOrbit(orbitCount);
    }

    bool
    ValidateTables() const
    {
        return ValidateTablesForOrbit(0);
    }

    // A zero count is used by isolated table checks. On a native cache
    // load the logical reference length is available, including z[0].
    bool
    ValidateTablesForOrbit(size_t orbitCount) const
    {
        if (m_LAStageCount > MaxLAStages || m_LAStageCount > m_LAStages.GetSize()) {
            return false;
        }
        size_t nextIndex = 0;
        for (IterType stage = 0; stage < m_LAStageCount; ++stage) {
            const auto &descriptor = m_LAStages[stage];
            const size_t index = descriptor.LAIndex;
            const size_t count = descriptor.MacroItCount;
            if (index != nextIndex || index >= LogicalRows() || count == 0 ||
                count >= LogicalRows() - index) {
                return false;
            }
            if (m_Index.RecordWords()) {
                // A valid address alone is insufficient. A fallback into the
                // wrong child still addresses memory but changes the pixel.
                // Verify every parent covers a consecutive sequence of whole
                // child rows. Each level is read at most twice, with O(1)
                // scratch, even for a large mapped sidecar.
                const size_t childBase = stage ? m_LAStages[stage - 1].LAIndex : 0;
                const size_t children =
                    stage ? m_LAStages[stage - 1].MacroItCount
                          : (orbitCount ? orbitCount - 1 : (std::numeric_limits<IterType>::max)());
                const auto directory = m_Index.View();
                size_t child = 0;
                for (size_t offset = 0; offset < count; ++offset) {
                    const auto location = directory.Locate(index + offset);
                    const auto &info = m_LAs[location.Physical].LAi;
                    if (!info.StepLength || child >= children ||
                        location.Next(info.NextStageLAIndex) != child)
                        return false;
                    if (!stage) {
                        if (info.StepLength > children - child)
                            return false;
                        child += info.StepLength;
                    } else {
                        size_t remaining = info.StepLength;
                        while (remaining) {
                            if (child >= children)
                                return false;
                            const auto length = Payload(childBase + child).LAi.StepLength;
                            if (!length || length > remaining)
                                return false;
                            remaining -= length;
                            ++child;
                        }
                    }
                }
                if ((stage || orbitCount) && child != children)
                    return false;
            }
            nextIndex = index + count + 1;
        }
        return !m_IsValid || (m_LAStageCount != 0 && nextIndex == LogicalRows());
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

        m_Index.Copy(other.m_Index, m_AddPointOptions, m_LAs.GetFilename());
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

    using Row = LAInfoDeep<IterType, Float, SubType, PExtras>;
    bool
    UsesDeduplication() const
    {
        return m_LAParameters.GetStorage() == LAParameters::Storage::Deduplicated;
    }
    size_t
    LogicalRows() const
    {
        return UsesDeduplication() ? m_Index.Logical() : m_LAs.GetSize();
    }
    const LA::RowIndex<IterType> &
    GetRowIndex() const
    {
        return m_Index;
    }
    // Materialize metadata only for host inspection. Per-pixel preparation
    // keeps the address of the physical coefficient row through evaluation.
    Row
    LogicalRow(size_t index) const
    {
        const auto location = m_Index.View().Locate(index);
        Row result;
        result = m_LAs[location.Physical];
        result.LAi.NextStageLAIndex = location.Next(result.LAi.NextStageLAIndex);
        return result;
    }
    const Row &
    Payload(size_t index) const
    {
        return m_LAs[m_Index.View().Locate(index).Physical];
    }

    // Physical storage, including any dense pages. Indexed clients should
    // use LogicalRows and LogicalRow for logical iteration.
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
    LA::RowIndex<IterType> m_Index;

    BenchmarkData m_BenchmarkDataLA;
    LAConstructionStudy *m_Study{};
    // Standalone builders have no enclosing calculator. Cached tables use
    // the calculator's teams instead, leaving this group empty.
    Platform::TaskWorkers m_StandaloneWorkers;

    using ConstructionEntry = LAConstructionEntry<IterType, Float, SubType, PExtras>;
    class ConstructionTable {
        GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>> &m_Rows;
        GrowableVector<LAConstructionInfo<Float>> m_Info;
        using Writer = LA::RowWriter<IterType, Row>;
        std::unique_ptr<LA::RowIndex<IterType>> m_ScratchIndex;
        std::unique_ptr<Writer> m_Writer;

    public:
        // Grow both stores by about 256 MiB in total. Use the same budget
        // for duplicate rows during the parallel stage-zero merge.
        static constexpr size_t GrowthRows =
            256 * 1024 * 1024 /
            (sizeof(LAInfoDeep<IterType, Float, SubType, PExtras>) + sizeof(LAConstructionInfo<Float>));

        ConstructionTable(GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>> &rows,
                          AddPointOptions options,
                          const std::wstring &filename,
                          bool indexed,
                          LA::RowIndex<IterType> *output)
            : m_Rows{rows},
              m_Info{options == AddPointOptions::DontSave ? options : AddPointOptions::EnableWithoutSave,
                     filename.c_str()}
        {
            if (indexed) {
                if (!output)
                    m_ScratchIndex = std::make_unique<LA::RowIndex<IterType>>();
                m_Writer = std::make_unique<Writer>(rows,
                                                    output ? *output : *m_ScratchIndex,
                                                    output ? Writer::MainSlots : Writer::WorkerSlots);
            }
        }
        bool
        Indexed() const
        {
            return m_Writer != nullptr;
        }
        void
        Seal()
        {
            if (m_Writer) {
                m_Writer->Seal();
                m_Writer.reset();
            }
            m_Info.CloseMapping();
        }
        ConstructionTable(ConstructionTable &&) = default;
        ConstructionTable(const ConstructionTable &) = delete;
        size_t
        GetSize() const
        {
            return m_Info.GetSize();
        }
        ConstructionEntry
        operator[](size_t index) const
        {
            if (m_Writer)
                return {m_Writer->Read(index), m_Info[index]};
            return {m_Rows[index], m_Info[index]};
        }
        void
        PushBack(const ConstructionEntry &entry)
        {
            if (m_Info.GetSize() == (std::numeric_limits<IterType>::max)())
                throw FractalSharkSeriousException("Too many logical LA rows for iteration width");
            if (m_Writer) {
                // Construction minima are per occurrence. They are never
                // folded into the reusable coefficient key.
                if (m_Info.GetSize() == m_Info.GetCapacity()) {
                    constexpr size_t chunk = 4 * 1024 * 1024 / sizeof(LAConstructionInfo<Float>);
                    m_Info.MutableReserveKeepFileSize(m_Info.GetSize() + chunk);
                }
                m_Writer->Push(entry);
                m_Info.PushBack(entry.m_Construction);
                return;
            }
            if (m_Rows.GetSize() == m_Rows.GetCapacity()) {
                m_Rows.MutableReserveKeepFileSize(m_Rows.GetSize() + GrowthRows);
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
            if (m_Writer)
                m_Writer->Pop();
            else
                m_Rows.PopBack();
            m_Info.PopBack();
        }
        void
        ResizeBoth(size_t size)
        {
            if (m_Writer)
                return;
            m_Rows.MutableResize(size);
            m_Info.MutableResize(size);
        }

        // Only worker scratch tables can be consumed this way. The main
        // table owns the canonical rows needed by all subsequent stages.
        void
        ReleaseScratch()
        {
            m_Writer.reset();
            m_ScratchIndex.reset();
            m_Rows.CloseMapping();
            m_Info.CloseMapping();
        }

        // Keep the coefficient and construction metadata at the same offset.
        void
        CopyAt(const ConstructionTable &other, size_t begin)
        {
            if (other.GetSize() == 0)
                return;
            if (m_Writer) {
                if (GetSize() != begin)
                    throw FractalSharkSeriousException("LA worker merge out of order");
                for (size_t i = 0; i < other.GetSize(); ++i)
                    PushBack(other[i]);
                return;
            }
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
            if (m_Writer) {
                for (size_t i = 0; i < other.GetSize(); ++i) {
                    const auto left = (*this)[begin + i];
                    const auto right = other[i];
                    if (LA::PayloadKey::Read(left) != LA::PayloadKey::Read(right) ||
                        left.LAi.NextStageLAIndex != right.LAi.NextStageLAIndex ||
                        LA::PayloadKey::Field(left.m_Construction.MinMag) !=
                            LA::PayloadKey::Field(right.m_Construction.MinMag))
                        return false;
                }
                return true;
            }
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
    IterType CalculatePeriod(IterType maxRefIteration, double ratio, IterType stepLength) const;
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
        const auto location = m_Index.View().Locate(entryIndex);
        const auto &laEntry = m_LAs[location.Physical];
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
                step.Refp1Deep = (FloatComplexT)Payload(entryIndex + 1).getRef();
                step.step = metadata.StepLength;
            }
        } else {
            step = LAstep<IterType, Float, SubType, PExtras>();
            step.unusable = true;
        }

        step.nextStageLAindex = location.Next(metadata.NextStageLAIndex);
        return step;
    }
};

} // namespace FractalShark
