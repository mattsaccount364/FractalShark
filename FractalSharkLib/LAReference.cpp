#include "stdafx.h"

#include "ConsoleLog.h"
#include "Environment.h"
#include "LAParameters.h"
#include "LAReference.h"
#include "PerturbationResults.h"
#include "RefOrbitCalc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <future>
#include <limits>
#include <thread>

namespace FractalShark {
namespace {
// One partition runs on the caller. All borrowed spans remain valid
// until the other workers signal completion, even if the caller unwinds.
template <class Work>
void
RunPartitions(Platform::TaskWorkers &team, size_t count, const Work &work)
{
    if (count == 1) {
        work(0);
        return;
    }
    Platform::TaskWorkers::Batch batch(team, count - 1, [&](size_t i) { work(i + 1); }, {});
    work(0);
    batch.Wait();
}

uint64_t
ElapsedNs(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
        .count();
}
} // namespace

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
IterType
LAReference<IterType, Float, SubType, PExtras>::LAsize()
{
    return static_cast<IterType>(LogicalRows());
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
IterType
LAReference<IterType, Float, SubType, PExtras>::CalculatePeriod(IterType maxRefIteration,
                                                                double ratio,
                                                                IterType stepLength) const
{
    // Both builders synthesize the target span the same way. The version's
    // detection exponents still decide where actual rows can end earlier.
    constexpr bool waypoints = PExtras == PerturbExtras::SimpleCompression;
    const int periodDivisor = m_LAParameters.PeriodDivisor(waypoints);
    const double nthRoot = std::round(std::log2(static_cast<double>(maxRefIteration)) / periodDivisor);
    return stepLength * static_cast<IterType>(std::round(std::pow(ratio, 1.0 / nthRoot)));
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
typename LAReference<IterType, Float, SubType, PExtras>::ConstructionEntry
LAReference<IterType, Float, SubType, PExtras>::MakeOrbitEntry(
    const LAParametersRuntime<Float> &parameters,
    const PerturbationResults<IterType, PerturbType, PExtras> &results,
    RuntimeDecompressor<IterType, Float, PExtras> &decompressor,
    IterType index,
    bool appendNext)
{
    ConstructionEntry entry{parameters, results.template GetComplex<SubType>(decompressor, index)};
    if (appendNext) {
        return entry.Step(parameters, results.template GetComplex<SubType>(decompressor, index + 1));
    }
    return entry;
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
bool
LAReference<IterType, Float, SubType, PExtras>::InitializeOrbitStage(
    const LAParametersRuntime<Float> &parameters,
    const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
    IterType maxRefIteration,
    RuntimeDecompressor<IterType, Float, PExtras> &decompressor,
    OrbitStageState &state,
    ConstructionTable &constructionTable)
requires(PExtras != PerturbExtras::MaxCompression)
{
    {
        m_IsValid = false;
        m_LAStages.MutableResize(MaxLAStages);

        m_UseAT = false;
        m_LAStageCount = 0;

        m_LAStages[0].LAIndex = 0;
    }

    auto &[LA, LAI, i, Period, PeriodBegin, PeriodEnd] = state;

    LA = ConstructionEntry{parameters, FloatComplexT{}};
    LA = LA.Step(parameters, PerturbationResults.template GetComplex<SubType>(decompressor, 1));

    LAI.NextStageLAIndex = 0;

    if (LA.isZCoeffZero()) {
        return false;
    }

    for (i = 2; i < maxRefIteration; i++) {

        ConstructionEntry NewLA;
        bool PeriodDetected = LA.Step(
            parameters, NewLA, PerturbationResults.template GetComplex<SubType>(decompressor, i));
        if (!PeriodDetected) {
            LA = NewLA;
            continue;
        }

        Period = i;
        LAI.StepLength = Period;

        LA.SetLAi(LAI);
        constructionTable.PushBack(LA);

        LAI.NextStageLAIndex = i;

        if (i + 1 < maxRefIteration) {
            LA = MakeOrbitEntry(parameters, PerturbationResults, decompressor, i, true);
            i += 2;
        } else {
            LA = MakeOrbitEntry(parameters, PerturbationResults, decompressor, i, false);
            i += 1;
        }
        break;
    }

    m_LAStageCount = 1;

    PeriodBegin = Period;
    PeriodEnd = PeriodBegin + Period;

    if (Period == 0) {
        if (maxRefIteration > lowBound) {
            LA = MakeOrbitEntry(parameters, PerturbationResults, decompressor, 0, true);
            LAI.NextStageLAIndex = 0;
            i = 2;

            Period = CalculatePeriod(maxRefIteration, static_cast<double>(maxRefIteration), IterType{1});

            PeriodBegin = 0;
            PeriodEnd = Period;
        } else {
            LAI.StepLength = maxRefIteration;

            LA.SetLAi(LAI);
            constructionTable.PushBack(LA);

            AppendTerminalEntry(
                parameters,
                PerturbationResults.template GetComplex<SubType>(decompressor, maxRefIteration),
                constructionTable);

            m_LAStages[0].MacroItCount = 1;

            return false;
        }
    } else if (Period > lowBound) {
        constructionTable.PopBack();

        LA = MakeOrbitEntry(parameters, PerturbationResults, decompressor, 0, true);
        LAI.NextStageLAIndex = 0;
        i = 2;

        Period = CalculatePeriod(maxRefIteration, static_cast<double>(maxRefIteration), IterType{1});

        PeriodBegin = 0;
        PeriodEnd = Period;
    }

    // No accepted step of this stage can cover more than Period
    // samples. Fail before launching workers when even the minimum row
    // count (including the sentinel) exceeds the reserved address range.
    // Paging can help with residency, never with a too-small mapping.
    const uint64_t minimumRows = 2 + (static_cast<uint64_t>(maxRefIteration) - 1) / Period;
    constexpr size_t rowBytes = sizeof(LAInfoDeep<IterType, Float, SubType, PExtras>);
    // Indexed storage may fit even when the hypothetical dense table
    // cannot be mapped. Its actual stores enforce their own growth limits.
    if (!constructionTable.Indexed() && minimumRows > m_LAs.GetGrowthLimitBytes() / rowBytes)
        throw FractalSharkSeriousException(std::format(
            "LA stage 0 requires at least {} rows of {} bytes each, exceeding the {} byte mapping. "
            "Select a larger LA step size or a perturbation-only renderer.",
            minimumRows,
            rowBytes,
            m_LAs.GetGrowthLimitBytes()));

    return true;
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
bool
LAReference<IterType, Float, SubType, PExtras>::CreateLAFromOrbit(
    const LAParametersRuntime<Float> &parameters,
    const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
    IterType maxRefIteration,
    ConstructionTable &constructionTable)
requires(PExtras != PerturbExtras::MaxCompression)
{

    auto compressionHelper{
        std::make_unique<RuntimeDecompressor<IterType, Float, PExtras>>(PerturbationResults)};

    OrbitStageState state{};
    if (!InitializeOrbitStage(parameters,
                              PerturbationResults,
                              maxRefIteration,
                              *compressionHelper,
                              state,
                              constructionTable)) {
        return false;
    }
    auto &[LA, LAI, i, Period, PeriodBegin, PeriodEnd] = state;

    for (; i < maxRefIteration; i++) {
        ConstructionEntry NewLA{};
        const bool PeriodDetected{LA.Step(
            parameters, NewLA, PerturbationResults.template GetComplex<SubType>(*compressionHelper, i))};

        if (!PeriodDetected && i < PeriodEnd) {
            LA = NewLA;
            continue;
        }

        LAI.StepLength = i - PeriodBegin;

        LA.SetLAi(LAI);
        constructionTable.PushBack(LA);

        LAI.NextStageLAIndex = i;
        PeriodBegin = i;
        PeriodEnd = PeriodBegin + Period;

        const IterType ip1{i + 1};
        const bool detected{NewLA.DetectPeriod(
            parameters, PerturbationResults.template GetComplex<SubType>(*compressionHelper, ip1))};

        if (detected || ip1 >= maxRefIteration) {
            LA = MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, i, false);
        } else {
            LA = MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, i, true);
            i++;
        }
    }

    LAI.StepLength = i - PeriodBegin;

    LA.SetLAi(LAI);
    constructionTable.PushBack(LA);

    m_LAStages[0].MacroItCount = LAsize();

    AppendTerminalEntry(
        parameters,
        PerturbationResults.template GetComplex<SubType>(*compressionHelper, maxRefIteration),
        constructionTable);

    return true;
}

//
// Based on e704d5b40895f453156e09d9542a589545cc6144 from fractal-zoomer, LAReference.java
// The function below has some comments in the style // l:<number>.
// These are references to the line numbers in the original Java code.
//

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
bool
LAReference<IterType, Float, SubType, PExtras>::CreateLAFromOrbitMT(
    Platform::TaskWorkers &team,
    const LAParametersRuntime<Float> &parameters,
    const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
    IterType maxRefIteration,
    ConstructionTable &constructionTable)
requires(PExtras != PerturbExtras::MaxCompression)
{

    // This is not supported.
    if (m_AddPointOptions == AddPointOptions::OpenExistingWithSave) {
        assert(false);
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << L"AddPointOptions::OpenExistingWithSave is not supported";
        return false;
    }

    // The idea here is to scale the number of threads according to the
    // expected work.  If the work is small, we don't want to use a lot
    // of threads.  If the work is large, we want to use a lot of threads.
    // The work is expected to be large if the number of iterations is large.
    constexpr size_t WorkThreshholdForThreads = 50000;

    const size_t availableThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
    size_t ThreadCount = std::max<size_t>(1, maxRefIteration / WorkThreshholdForThreads);
    ThreadCount = std::min(ThreadCount, availableThreads);

    if (ThreadCount == 1) {
        // If we only have one thread, then we don't need to do any
        // special handling.  We can just call the single-threaded
        // version of this function.
        return CreateLAFromOrbit(parameters, PerturbationResults, maxRefIteration, constructionTable);
    }

    auto compressionHelper{
        std::make_unique<RuntimeDecompressor<IterType, Float, PExtras>>(PerturbationResults)};

    OrbitStageState state{};
    if (!InitializeOrbitStage(parameters,
                              PerturbationResults,
                              maxRefIteration,
                              *compressionHelper,
                              state,
                              constructionTable)) {
        return false;
    }
    auto &[LA, LAI, i, Period, PeriodBegin, PeriodEnd] = state;

    std::deque<std::shared_future<int64_t>> StartIndexFuture(ThreadCount);
    std::deque<std::promise<int64_t>> StartIndexPromise(ThreadCount);
    std::vector<GrowableVector<LAInfoDeep<IterType, Float, SubType, PExtras>>> rowsPerThread;
    std::vector<ConstructionTable> LAsPerThread;
    rowsPerThread.reserve(ThreadCount);
    LAsPerThread.reserve(ThreadCount);
    std::vector<ConstructionEntry> LastLAPerThread(ThreadCount);
    std::deque<std::atomic_int64_t> FinishIndex(ThreadCount);

    // We don't ever save these files.  But we give the option of memory-only.
    AddPointOptions OptionsToUse = m_AddPointOptions;
    if (OptionsToUse == AddPointOptions::EnableWithSave) {
        OptionsToUse = AddPointOptions::EnableWithoutSave;
    }

    for (size_t k = 0; k < ThreadCount; k++) {
        std::wstring filename = L"LAsPerThread" + std::to_wstring(k) + L".dat";
        rowsPerThread.emplace_back(OptionsToUse, filename.c_str());
        LAsPerThread.emplace_back(rowsPerThread.back(),
                                  OptionsToUse,
                                  filename + L".construction",
                                  constructionTable.Indexed(),
                                  nullptr);
    }

    for (size_t threadIndex = 0; threadIndex < StartIndexPromise.size(); threadIndex++) {
        StartIndexFuture[threadIndex] = StartIndexPromise[threadIndex].get_future();
    }

    // Time only the handoff calls, never the individual orbit samples.
    const auto waitForBoundary = [&](size_t worker, size_t next) -> int64_t {
        if (!m_Study)
            return StartIndexFuture[next].get();
        const auto start = std::chrono::steady_clock::now();
        const auto boundary = StartIndexFuture[next].get();
        m_Study->Workers[worker].BoundaryWait += ElapsedNs(start);
        return boundary;
    };

    auto Starter = [ // MOAR VARIABLES
                       &parameters,
                       &constructionTable,
                       &i,
                       &LA,
                       &LAI,
                       &PeriodBegin,
                       &PeriodEnd,
                       &PerturbationResults,
                       Period,
                       &StartIndexFuture,
                       &waitForBoundary,
                       &FinishIndex,
                       &LastLAPerThread,
                       ThreadCount,
                       maxRefIteration,
                       this]() {
        FractalShark::Platform::SetCurrentThreadName(L"LAReference Starter Thread");

        auto compressionHelper{
            std::make_unique<RuntimeDecompressor<IterType, Float, PExtras>>(PerturbationResults)};

        const auto threadBoundary = maxRefIteration / ThreadCount;

        const auto ThreadID = 0;
        size_t NextThread = 1;

        // l:487
        for (; i < maxRefIteration; i++) {
            ConstructionEntry NewLA{};
            const bool PeriodDetected{
                LA.Step(parameters,
                        NewLA,
                        PerturbationResults.template GetComplex<SubType>(*compressionHelper, i))};

            if (!PeriodDetected && i < PeriodEnd) {
                LA = NewLA;
                continue;
            }

            LAI.StepLength = i - PeriodBegin;

            LA.SetLAi(LAI);
            constructionTable.PushBack(LA);

            LAI.NextStageLAIndex = i;
            PeriodBegin = i;
            PeriodEnd = PeriodBegin + Period;

            // l:504
            const IterType ip1{i + 1};
            const bool detected{NewLA.DetectPeriod(
                parameters, PerturbationResults.template GetComplex<SubType>(*compressionHelper, ip1))};

            if (detected || ip1 >= maxRefIteration) {
                LA = MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, i, false);
            } else {
                LA = MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, i, true);
                i++;
            }

            // l:520
            if (i > threadBoundary) {

                if (i >= maxRefIteration) {
                    break;
                }

                if (NextThread < StartIndexFuture.size()) {
                    auto nextStart = waitForBoundary(ThreadID, NextThread);

                    if (nextStart < 0) {
                        return;
                    }

                    if (static_cast<int64_t>(i) == nextStart - 1) {
                        i++;
                        break;
                    } else if (static_cast<int64_t>(i) >= nextStart) {
                        NextThread++;
                    }
                }
            }
        }

        FinishIndex[ThreadID] = static_cast<int64_t>(i);
        LAI.StepLength = i - PeriodBegin;

        // TODO I don't get this bit
        LA.SetLAi(LAI);
        LastLAPerThread[ThreadID] = LA;
    };

    auto Worker = [&parameters,
                   &PerturbationResults,
                   Period,
                   &StartIndexFuture,
                   &waitForBoundary,
                   &StartIndexPromise,
                   &FinishIndex,
                   &LAsPerThread,
                   &LastLAPerThread,
                   ThreadCount,
                   maxRefIteration,
                   this](size_t ThreadID) {
        // On an exception before publication, destruction breaks this one
        // promise and releases all preceding workers waiting on the boundary.
        auto boundary = std::move(StartIndexPromise[ThreadID]);
        FractalShark::Platform::SetCurrentThreadName(
            (L"LAReference Worker Thread " + std::to_wstring(ThreadID)).c_str());
        auto compressionHelper{
            std::make_unique<RuntimeDecompressor<IterType, Float, PExtras>>(PerturbationResults)};

        size_t NextThread = ThreadID + 1;
        const auto LastThread = ThreadCount - 1;

        const IterTypeFull intermediateBegin =
            static_cast<IterTypeFull>(maxRefIteration) * ThreadID / ThreadCount;
        const IterType Begin = static_cast<IterType>(intermediateBegin);
        auto j = Begin;

        const IterTypeFull intermediateEnd =
            static_cast<IterTypeFull>(maxRefIteration) * NextThread / ThreadCount;
        const IterType End = static_cast<IterType>(intermediateEnd);

        // l:586
        LAInfoI<IterType> workerLAI;
        workerLAI.NextStageLAIndex = j;

        ConstructionEntry candidateLA(
            parameters, PerturbationResults.template GetComplex<SubType>(*compressionHelper, j));
        candidateLA = candidateLA.Step(
            parameters, PerturbationResults.template GetComplex<SubType>(*compressionHelper, j + 1));
        auto j2 = j + 2;

        ConstructionEntry workerLA(
            parameters, PerturbationResults.template GetComplex<SubType>(*compressionHelper, j - 1));
        workerLA = workerLA.Step(
            parameters, PerturbationResults.template GetComplex<SubType>(*compressionHelper, j));
        auto j1 = j + 1;

        // l: 598
        IterType PeriodBegin = 0;
        IterType PeriodEnd = 0;
        bool PeriodDetected = false;
        bool PeriodDetected2 = false;

        // l:603
        for (; j2 < maxRefIteration || j1 < maxRefIteration; j1++, j2++) {
            ConstructionEntry NewLA{};
            PeriodDetected =
                workerLA.Step(parameters,
                              NewLA,
                              PerturbationResults.template GetComplex<SubType>(*compressionHelper, j1));

            if (PeriodDetected) {
                workerLAI.NextStageLAIndex = j1;
                PeriodBegin = j1;
                PeriodEnd = PeriodBegin + Period;

                if (j1 + 1 >= maxRefIteration) {
                    workerLA =
                        MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, j1, false);
                    j1 += 1;
                } else {
                    workerLA =
                        MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, j1, true);
                    j1 += 2;
                }
                break;
            }

            workerLA = NewLA;

            // l:626
            if (j2 < maxRefIteration) {
                ConstructionEntry NewLA2{};
                PeriodDetected2 = candidateLA.Step(
                    parameters,
                    NewLA2,
                    PerturbationResults.template GetComplex<SubType>(*compressionHelper, j2));

                if (PeriodDetected2) {
                    workerLAI.NextStageLAIndex = j2;
                    PeriodBegin = j2;
                    PeriodEnd = PeriodBegin + Period;

                    auto jp1 = j2 + 1;

                    if (jp1 >= maxRefIteration) {
                        candidateLA = MakeOrbitEntry(
                            parameters, PerturbationResults, *compressionHelper, j2, false);
                        j2++;
                    } else {
                        candidateLA = MakeOrbitEntry(
                            parameters, PerturbationResults, *compressionHelper, j2, true);
                        j2 += 2;
                    }
                    break;
                }

                candidateLA = NewLA2;
            }
        }

        // l:652
        if (PeriodDetected2) {
            workerLA = candidateLA;
            j = j2;
        } else if (PeriodDetected) {
            j = j1;
        } else {
            j = maxRefIteration;
        }

        // l:663
        // Just for protection
        if (ThreadID == LastThread || (j >= Begin && j < End)) {
            boundary.set_value(j);
        } else {
            auto nextStart = waitForBoundary(ThreadID, NextThread);

            if (nextStart < 0) {
                return;
            }

            // Abort the current thread and leave its task to the previous
            boundary.set_value(nextStart);
            FinishIndex[ThreadID].store(-1, std::memory_order_release);
            return;
        }

        // l:679
        for (; j < maxRefIteration; j++) {
            ConstructionEntry NewLA{};
            PeriodDetected =
                workerLA.Step(parameters,
                              NewLA,
                              PerturbationResults.template GetComplex<SubType>(*compressionHelper, j));

            if (!PeriodDetected && j < PeriodEnd) {
                workerLA = NewLA;
                continue;
            }

            workerLAI.StepLength = j - PeriodBegin;

            workerLA.SetLAi(workerLAI);
            LAsPerThread[ThreadID].PushBack(workerLA);

            workerLAI.NextStageLAIndex = j;
            PeriodBegin = j;
            PeriodEnd = PeriodBegin + Period;

            const IterType jp1{j + 1};
            const bool detected{NewLA.DetectPeriod(
                parameters, PerturbationResults.template GetComplex<SubType>(*compressionHelper, jp1))};

            if (detected || jp1 >= maxRefIteration) {
                workerLA = MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, j, false);
            } else {
                workerLA = MakeOrbitEntry(parameters, PerturbationResults, *compressionHelper, j, true);
                j++;
            }

            if (j > End) {
                if (ThreadID == LastThread) {
                    FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Thread finished unexpected";
                    FractalShark::Platform::DebugBreakpoint();
                }

                if (j >= maxRefIteration) {
                    break;
                }

                if (NextThread < StartIndexFuture.size()) {
                    auto nextStart = waitForBoundary(ThreadID, NextThread);

                    if (nextStart < 0) { // The next tread had an exception
                        return;
                    }

                    if (static_cast<int64_t>(j) == nextStart - 1) {
                        j++;
                        break;
                    } else if (static_cast<int64_t>(j) >= nextStart) {
                        NextThread++;
                    }
                }
            }
        }

        FinishIndex[ThreadID].store(static_cast<int64_t>(j), std::memory_order_release);

        workerLAI.StepLength = j - PeriodBegin;
        workerLA.SetLAi(workerLAI);
        LastLAPerThread[ThreadID] = workerLA;
    };

    if (m_Study)
        m_Study->Workers.resize(ThreadCount);
    const auto launch =
        m_Study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    Platform::TaskWorkers::Batch stageZero(team,
                                           ThreadCount,
                                           [&](size_t t) {
                                               if (m_Study)
                                                   m_Study->Workers[t].Begin = ElapsedNs(launch);
                                               if (t == 0)
                                                   Starter();
                                               else
                                                   Worker(t);
                                               if (m_Study) {
                                                   auto &worker = m_Study->Workers[t];
                                                   worker.End = ElapsedNs(launch);
                                                   worker.Rows = t == 0 ? constructionTable.GetSize()
                                                                        : LAsPerThread[t].GetSize();
                                               }
                                           },
                                           {});
    if (m_Study)
        m_Study->Launched = ElapsedNs(launch);
    stageZero.Wait();
    if (m_Study)
        m_Study->Joined = ElapsedNs(launch);

    {
        size_t lastThreadToAdd = 0;
        struct Range {
            size_t Worker;
            size_t Begin;
        };
        std::vector<Range> ranges;
        size_t end = constructionTable.GetSize();
        const auto start =
            m_Study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        size_t index = 0;
        auto j = index;
        while ((index < ThreadCount - 1) && (FinishIndex[j] > StartIndexFuture[index + 1].get())) {
            index++; // Skip, if there is a missalignment
        }
        index++;

        for (; index < ThreadCount; index++) {
            const auto &threadData = LAsPerThread[index];

            if (threadData.GetSize()) {
                ranges.push_back({index, end});
                end += threadData.GetSize();
            }

            // If this thread managed to search
            if (FinishIndex[index] > StartIndexFuture[index].get()) {
                lastThreadToAdd = index;
            }

            j = index;
            while ((index < ThreadCount - 1) && (FinishIndex[j] > StartIndexFuture[index + 1].get())) {
                index++; // Skip, if there is a missalignment
            }
        }

        // Offsets already reflect the original overlap policy. Grow the
        // destination only through the next batch, join its writers, then
        // release both arrays of each consumed worker. At most one growth
        // increment (or one larger indivisible worker range) needs copying
        // space, even for file-backed tables larger than available RAM.
        if (m_Study) {
            m_Study->MergeBatches = 0;
            m_Study->Verification = 0;
            m_Study->CopiedRows = 0;
        }
        const auto batchLimit = m_Study ? std::min(m_Study->MergeRowLimit, ConstructionTable::GrowthRows)
                                        : ConstructionTable::GrowthRows;
        for (size_t first = 0; first < ranges.size();) {
            size_t last = first;
            size_t rows = 0;
            do {
                const auto count = LAsPerThread[ranges[last].Worker].GetSize();
                if (last != first && rows + count > batchLimit)
                    break;
                rows += count;
                ++last;
            } while (last < ranges.size());
            constructionTable.ResizeBoth(ranges[first].Begin + rows);
            constexpr size_t rowsPerCopyWorker = 65536;
            // Dense ranges are disjoint. Indexed ranges must enter a single
            // ordered dictionary so later workers can reuse earlier payloads.
            const size_t copies = constructionTable.Indexed()
                                      ? 1
                                      : std::clamp(rows / rowsPerCopyWorker, size_t{1}, last - first);
            RunPartitions(team, copies, [&](size_t worker) {
                for (size_t k = first + worker; k < last; k += copies) {
                    const auto &range = ranges[k];
                    constructionTable.CopyAt(LAsPerThread[range.Worker], range.Begin);
                }
            });

            if (m_Study) {
                const auto verify = std::chrono::steady_clock::now();
                ++m_Study->MergeBatches;
                m_Study->CopiedRows += rows;
                for (size_t k = first; k < last; ++k) {
                    const auto &range = ranges[k];
                    m_Study->Identical &=
                        constructionTable.MatchesAt(LAsPerThread[range.Worker], range.Begin);
                }
                m_Study->Verification += ElapsedNs(verify);
            }
            for (size_t k = first; k < last; ++k)
                LAsPerThread[ranges[k].Worker].ReleaseScratch();
            first = last;
        }
        if (m_Study) {
            m_Study->Merge = ElapsedNs(start) - m_Study->Verification;
            m_Study->Ranges = ranges.size();
        }
        constructionTable.PushBack(LastLAPerThread[lastThreadToAdd]);
    }

    m_LAStages[0].MacroItCount = LAsize();

    AppendTerminalEntry(
        parameters,
        PerturbationResults.template GetComplex<SubType>(*compressionHelper, maxRefIteration),
        constructionTable);

    return true;
}

// After period discovery, method 1 depends only on the running minimum,
// child lengths and references. Plan boundaries serially with exactly the
// scalar detector, then replay each accepted span independently. Child
// indices are stage-relative. Times and deadlines count orbit iterations.
template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
void
LAReference<IterType, Float, SubType, PExtras>::ComposePlannedStage(
    Platform::TaskWorkers &team,
    const LAParametersRuntime<Float> &parameters,
    ConstructionTable &table,
    const LAStageInfo<IterType, Float> &children,
    const OrbitStageState &seed,
    IterType nextChild,
    size_t workers)
{
    const auto start =
        m_Study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t childBase = children.LAIndex;
    const IterType count = children.MacroItCount;
    std::vector<LAInfoI<IterType>> plan;
    constexpr size_t batchRows = 16384;
    plan.reserve(table.Indexed() ? batchRows : (count - seed.m_LAI.NextStageLAIndex) / 2 + 1);
    auto planningStart = start;
    if (m_Study)
        ++m_Study->ParallelStages;
    const auto commit = [&](IterType stop) {
        const size_t output = table.GetSize();
        std::vector<ConstructionEntry> parents;
        if (table.Indexed())
            parents.resize(plan.size());
        else
            table.ResizeBoth(output + plan.size());
        // Split by child work, rounding up to a whole parent. Long spans can
        // leave an empty partition. Never split or reassociate a rounded fold.
        const auto batchWorkers = std::min(workers, plan.size());
        const auto boundary = [&](size_t worker) -> size_t {
            const size_t first = plan.front().NextStageLAIndex;
            const size_t target = first + (stop - first) * worker / batchWorkers;
            return std::lower_bound(
                       plan.begin(),
                       plan.end(),
                       target,
                       [](const auto &span, size_t child) { return span.NextStageLAIndex < child; }) -
                   plan.begin();
        };
        if (m_Study) {
            m_Study->Planning += ElapsedNs(planningStart);
            m_Study->PeakStageWorkers = std::max(m_Study->PeakStageWorkers, batchWorkers);
        }
        RunPartitions(team, batchWorkers, [&](size_t worker) {
            const auto end = boundary(worker + 1);
            for (size_t k = boundary(worker); k < end; ++k) {
                auto child = plan[k].NextStageLAIndex;
                const auto limit = k + 1 == plan.size() ? stop : plan[k + 1].NextStageLAIndex;
                auto parent = table[childBase + child];
                while (++child < limit) {
                    parent = parent.Composite(parameters, table[childBase + child]);
                }
                parent.SetLAi(plan[k]);
                if (table.Indexed())
                    parents[k] = parent;
                else
                    table.StoreAt(output + k, parent);
            }
        });
        for (const auto &parent : parents)
            table.PushBack(parent);
        plan.clear();
        if (m_Study)
            planningStart = std::chrono::steady_clock::now();
    };
    {
        // Pending rows can straddle stages. Reacquire child values after
        // each commit rather than retaining pointers to the mutable tail.
        const auto childRow = [&](size_t child) { return table[childBase + child]; };
        auto first = seed.m_LAI.NextStageLAIndex;
        auto time = seed.m_Index;
        auto begin = seed.m_PeriodBegin;
        auto deadline = seed.m_PeriodEnd;
        auto minimum = seed.m_LA.m_Construction.MinMag;
        while (nextChild < count) {
            const auto index = nextChild++;
            Float combined;
            const auto current = childRow(index);
            const bool detected = ConstructionEntry::CompositeMinimum(parameters,
                                                                      minimum,
                                                                      current.Ref.chebychevNorm(),
                                                                      current.m_Construction.MinMag,
                                                                      combined);
            if (!detected && time < deadline) {
                minimum = combined;
                time += current.LAi.StepLength;
                continue;
            }

            plan.push_back({time - begin, first});
            if (table.Indexed() && plan.size() == batchRows)
                commit(index);
            first = index;
            begin = time;
            deadline = begin + seed.m_Period;
            minimum = current.m_Construction.MinMag;
            time += current.LAi.StepLength;

            // Look ahead using the rejected composite's minimum. A failed
            // lookahead forces a two-child seed, even across the deadline.
            if (nextChild < count) {
                const auto next = childRow(nextChild);
                const auto magnitude = next.Ref.chebychevNorm();
                if (!ConstructionEntry::DetectMinimum(parameters, combined, magnitude)) {
                    ConstructionEntry::CompositeMinimum(
                        parameters, minimum, magnitude, next.m_Construction.MinMag, minimum);
                    time += next.LAi.StepLength;
                    ++nextChild;
                }
            }
        }
        plan.push_back({time - begin, first});
    }

    commit(count);
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
bool
LAReference<IterType, Float, SubType, PExtras>::CreateNewLAStage(
    Platform::TaskWorkers &team,
    const LAParametersRuntime<Float> &parameters,
    const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
    IterType maxRefIteration,
    ConstructionTable &constructionTable)
{

    ConstructionEntry LA;
    LAInfoI<IterType> LAI{};
    IterType i;
    IterType PeriodBegin;
    IterType PeriodEnd;

    IterType PrevStage = m_LAStageCount - 1;
    IterType CurrentStage = m_LAStageCount;
    IterType PrevStageLAIndex = m_LAStages[PrevStage].LAIndex;
    IterType PrevStageMacroItCount = m_LAStages[PrevStage].MacroItCount;
    ConstructionEntry PrevStageLA = constructionTable[PrevStageLAIndex];
    const LAInfoI<IterType> PrevStageLAI = constructionTable[PrevStageLAIndex].GetLAi();

    ConstructionEntry PrevStageLAp1 = constructionTable[PrevStageLAIndex + 1];
    const LAInfoI<IterType> PrevStageLAIp1 = constructionTable[PrevStageLAIndex + 1].GetLAi();

    IterType Period = 0;

    auto compressionHelper{
        std::make_unique<RuntimeDecompressor<IterType, Float, PExtras>>(PerturbationResults)};

    if (PrevStage > MaxLAStages) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Too many stages :(";
    }

    if (CurrentStage >= MaxLAStages) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Too many stages 2 :(";
    }

    m_LAStages[CurrentStage].LAIndex = LAsize();

    LA = PrevStageLA.Composite(parameters, PrevStageLAp1);
    LAI.NextStageLAIndex = 0;
    i = PrevStageLAI.StepLength + PrevStageLAIp1.StepLength;
    IterType j;

    for (j = 2; j < PrevStageMacroItCount; j++) {
        ConstructionEntry NewLA;

        NewLA = ConstructionEntry();

        IterType PrevStageLAIndexj = PrevStageLAIndex + j;
        ConstructionEntry PrevStageLAj = constructionTable[PrevStageLAIndexj];
        const LAInfoI<IterType> *PrevStageLAIj = &PrevStageLAj.GetLAi();
        bool PeriodDetected = LA.Composite(parameters, NewLA, PrevStageLAj);

        if (PeriodDetected) {
            if (PrevStageLAj.isLAThresholdZero())
                break;
            Period = i;

            LAI.StepLength = Period;

            LA.SetLAi(LAI);
            constructionTable.PushBack(LA);

            LAI.NextStageLAIndex = j;

            IterType PrevStageLAIndexjp1 = PrevStageLAIndexj + 1;
            ConstructionEntry PrevStageLAjp1 = constructionTable[PrevStageLAIndexjp1];
            const LAInfoI<IterType> PrevStageLAIjp1 = constructionTable[PrevStageLAIndexjp1].GetLAi();

            if (NewLA.DetectPeriod(parameters, PrevStageLAjp1.getRef()) ||
                j + 1 >= PrevStageMacroItCount) {
                LA = PrevStageLAj;
                i += PrevStageLAIj->StepLength;
                j++;
            } else {
                LA = PrevStageLAj.Composite(parameters, PrevStageLAjp1);
                i += PrevStageLAIj->StepLength + PrevStageLAIjp1.StepLength;
                j += 2;
            }
            break;
        }
        LA = NewLA;
        i += PrevStageLAIj->StepLength;
    }
    m_LAStageCount++;
    if (m_LAStageCount > MaxLAStages) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Too many stages (3) :(";
    }

    PeriodBegin = Period;
    PeriodEnd = PeriodBegin + Period;

    if (Period == 0) {
        if (maxRefIteration > PrevStageLAI.StepLength * lowBound) {
            LA = PrevStageLA.Composite(parameters, PrevStageLAp1);
            i = PrevStageLAI.StepLength + PrevStageLAIp1.StepLength;
            LAI.NextStageLAIndex = 0;

            j = 2;

            const double ratio = static_cast<double>(maxRefIteration) / PrevStageLAI.StepLength;
            Period = CalculatePeriod(maxRefIteration, ratio, PrevStageLAI.StepLength);

            PeriodBegin = 0;
            PeriodEnd = Period;
        } else {
            LAI.StepLength = maxRefIteration;

            LA.SetLAi(LAI);
            constructionTable.PushBack(LA);

            AppendTerminalEntry(
                parameters,
                PerturbationResults.template GetComplex<SubType>(*compressionHelper, maxRefIteration),
                constructionTable);

            m_LAStages[CurrentStage].MacroItCount = 1;

            return false;
        }
    } else if (Period > PrevStageLAI.StepLength * lowBound) {
        constructionTable.PopBack();

        LA = PrevStageLA.Composite(parameters, PrevStageLAp1);
        i = PrevStageLAI.StepLength + PrevStageLAIp1.StepLength;
        LAI.NextStageLAIndex = 0;

        j = 2;

        const double ratio = static_cast<double>(Period) / PrevStageLAI.StepLength;
        Period = CalculatePeriod(maxRefIteration, ratio, PrevStageLAI.StepLength);

        PeriodBegin = 0;
        PeriodEnd = Period;
    }

    // Amortize the extra pass and thread launches over large child blocks.
    // Coefficient-based detection and single-threaded builds use the online fold.
    constexpr size_t childrenPerWorker = 32768;
    const size_t remaining = j < PrevStageMacroItCount ? PrevStageMacroItCount - j : 0;
    const size_t workers =
        remaining < 2 * childrenPerWorker
            ? 1
            : std::min<size_t>(std::thread::hardware_concurrency(), remaining / childrenPerWorker);
    if (parameters.m_DetectionMethod == 1 && workers > 1 &&
        m_LAParameters.GetThreading() == LAParameters::LAThreadingAlgorithm::MultiThreaded) {
        ComposePlannedStage(team,
                            parameters,
                            constructionTable,
                            m_LAStages[PrevStage],
                            {LA, LAI, i, Period, PeriodBegin, PeriodEnd},
                            j,
                            workers);
    } else {
        for (; j < PrevStageMacroItCount; j++) {
            ConstructionEntry NewLA;

            NewLA = ConstructionEntry();
            IterType PrevStageLAIndexj = PrevStageLAIndex + j;

            ConstructionEntry PrevStageLAj = constructionTable[PrevStageLAIndexj];
            bool PeriodDetected = LA.Composite(parameters, NewLA, PrevStageLAj);

            if (PeriodDetected || i >= PeriodEnd) {
                LAI.StepLength = i - PeriodBegin;

                LA.SetLAi(LAI);
                constructionTable.PushBack(LA);

                LAI.NextStageLAIndex = j;
                PeriodBegin = i;
                PeriodEnd = PeriodBegin + Period;

                ConstructionEntry PrevStageLAjp1 = constructionTable[PrevStageLAIndexj + 1];

                if (NewLA.DetectPeriod(parameters, PrevStageLAjp1.getRef()) ||
                    j + 1 >= PrevStageMacroItCount) {
                    LA = PrevStageLAj;
                } else {
                    LA = PrevStageLAj.Composite(parameters, PrevStageLAjp1);

                    const LAInfoI<IterType> PrevStageLAIj =
                        constructionTable[PrevStageLAIndexj].GetLAi();
                    i += PrevStageLAIj.StepLength;
                    j++;
                }
            } else {
                LA = NewLA;
            }
            const LAInfoI<IterType> PrevStageLAIj = constructionTable[PrevStageLAIndex + j].GetLAi();
            i += PrevStageLAIj.StepLength;
        }

        LAI.StepLength = i - PeriodBegin;

        LA.SetLAi(LAI);
        constructionTable.PushBack(LA);
    }

    m_LAStages[CurrentStage].MacroItCount = LAsize() - m_LAStages[CurrentStage].LAIndex;

    AppendTerminalEntry(
        parameters,
        PerturbationResults.template GetComplex<SubType>(*compressionHelper, maxRefIteration),
        constructionTable);
    return true;
}

namespace {
// AT is reused by every eligible pixel. Accumulate its selected prefix once
// with one binary64 residual per component. Sum recovers both addends' low
// parts, and fma recovers the rounding error of the leading product. The
// ordinary LA hierarchy and the reference samples remain immutable.
struct Compensated {
    double m_Main{}, m_Tail{};
    static Compensated
    Sum(double a, double b)
    {
        const double s = a + b;
        const double part = s - a;
        return {s, (a - (s - part)) + (b - part)};
    }

    Compensated
    Scale(int shift) const
    {
        if (shift == 0)
            return *this;
        return {std::scalbn(m_Main, shift), std::scalbn(m_Tail, shift)};
    }
    Compensated
    operator*(double b) const
    {
        const double product = m_Main * b;
        return Sum(product, std::fma(m_Main, b, -product) + m_Tail * b);
    }
    Compensated
    operator+(Compensated b) const
    {
        const auto s = Sum(m_Main, b.m_Main);
        return Sum(s.m_Main, s.m_Tail + (m_Tail + b.m_Tail));
    }
};

struct CompensatedCoefficient {
    Compensated m_X{1}, m_Y{};
    int32_t m_Exponent{};

    bool
    Step(const HDRFloatComplex<double> &z, bool addOne)
    {
        const auto re = z.getRe().getMantissa(), im = z.getIm().getMantissa();
        const auto x = m_X * re + m_Y * -im;
        const auto y = m_X * im + m_Y * re;
        // Use a wide temporary before aligning the +1 in B. Shifting
        // even the largest binary64 mantissa down by this span rounds
        // to zero. Bound the scalbn argument before narrowing it to int.
        constexpr int span = std::numeric_limits<double>::max_exponent -
                             std::numeric_limits<double>::min_exponent +
                             std::numeric_limits<double>::digits + 1;
        const int64_t exponent = int64_t{m_Exponent} + z.getExp() + 1;
        const auto common = addOne ? std::max<int64_t>(0, exponent) : exponent;
        const int shift = static_cast<int>(std::max<int64_t>(-span, exponent - common));
        m_X = x.Scale(shift);
        m_Y = y.Scale(shift);
        if (addOne && common < span)
            m_X = m_X + Compensated{std::scalbn(1., -static_cast<int>(common))};

        if (!std::isfinite(m_X.m_Main) || !std::isfinite(m_Y.m_Main))
            return false;
        const double largest = std::max(std::abs(m_X.m_Main), std::abs(m_Y.m_Main));
        if (largest == 0) {
            // A zero product stays zero in A, whereas B can recover at the next step.
            m_Exponent = 0;
            return addOne;
        }
        const int reduce = std::ilogb(largest);
        const auto normalized = common + reduce;
        // Respect the HDR zero sentinel and leave room for products,
        // their squared norms and the inverse in CreateAT.
        constexpr int32_t floor = HDRFloat<double>::MIN_BIG_EXPONENT();
        if (normalized <= floor || normalized >= -floor)
            return false;
        m_X = m_X.Scale(-reduce);
        m_Y = m_Y.Scale(-reduce);
        m_Exponent = static_cast<int32_t>(normalized);
        return true;
    }

    HDRFloatComplex<double>
    Value() const
    {
        return {m_X.m_Main, m_Y.m_Main, m_Exponent};
    }
};

template <typename IterType>
void
RefinePairedTransform(
    const PerturbationResults<IterType, HDRFloat<double>, PerturbExtras::Disable> &orbit,
    LAInfoDeep<IterType, HDRFloat<double>, double, PerturbExtras::Disable> row,
    const LAInfoDeep<IterType, HDRFloat<double>, double, PerturbExtras::Disable> &next,
    HDRFloat<double> radius,
    ATInfo<IterType, HDRFloat<double>, double> &at)
{
    // The first transition contributes A=B=1. Sample length is the
    // endpoint used for RefC, so it must not be multiplied into A or B.
    CompensatedCoefficient a, b;
    RuntimeDecompressor reader{orbit};
    for (IterType i = 1; i < at.StepLength; ++i) {
        const auto z = orbit.GetComplex(reader, i);
        if (!a.Step(z, false) || !b.Step(z, true))
            return;
    }
    if (b.m_X.m_Main == 0 && b.m_Y.m_Main == 0)
        return;

    // Only the local copy is replaced. Keep the original transform if
    // the refined coefficients fail the existing usability condition.
    row.ZCoeff = a.Value();
    row.CCoeff = b.Value();
    auto candidate = at;
    row.CreateAT(candidate, next, true, row.LAThresholdC);
    candidate.ThresholdC = HDRFloat<double>::minBothPositive(candidate.ThresholdC, at.ThresholdC);
    candidate.SqrEscapeRadius =
        HDRFloat<double>::minBothPositive(candidate.SqrEscapeRadius, at.SqrEscapeRadius);
    auto squared = radius.square();
    HdrReduce(squared);
    if (candidate.Usable(squared))
        at = candidate;
}
} // namespace

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
void
LAReference<IterType, Float, SubType, PExtras>::GenerateApproximationData(
    Platform::TaskWorkers &team,
    const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
    Float radius,
    bool UseSmallExponents)
requires(PExtras != PerturbExtras::MaxCompression)
{
    m_UseSmallExponents = UseSmallExponents;
    m_Index = {};
    m_LAs.MutableResize(0);
    m_LAStages.MutableResize(0);
    if (PerturbationResults.GetCountOrbitEntries() <= 1) {
        m_IsValid = false;
        m_UseAT = false;
        m_LAStageCount = 0;
        return;
    }
    const IterType maxRefIteration = PerturbationResults.GetCountOrbitEntries() - 1;

    ScopedBenchmarkStopper stopper(m_BenchmarkDataLA);
    auto last = m_Study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto lap = [&]() {
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count();
        last = now;
        return elapsed;
    };

    ConstructionTable constructionTable{
        m_LAs, m_AddPointOptions, m_LAs.GetFilename() + L".construction", UsesDeduplication(), &m_Index};
    const LAParametersRuntime<Float> parameters{m_LAParameters};
    bool PeriodDetected;
    if (m_LAParameters.GetThreading() == LAParameters::LAThreadingAlgorithm::MultiThreaded) {
        PeriodDetected = CreateLAFromOrbitMT(
            team, parameters, PerturbationResults, maxRefIteration, constructionTable);
    } else {
        PeriodDetected =
            CreateLAFromOrbit(parameters, PerturbationResults, maxRefIteration, constructionTable);
    }

    if (m_Study)
        m_Study->StageZero = lap();
    auto finish = [&]() {
        for (IterType stage = 0; stage < m_LAStageCount; ++stage) {
            m_LAStages[stage].LAThresholdC = Payload(m_LAStages[stage].LAIndex).LAThresholdC;
        }
        m_LAStages.MutableResize(m_LAStageCount);
        m_LAs.Trim();
        m_LAStages.Trim();
    };

    if (!PeriodDetected) {
        constructionTable.Seal();
        finish();
        return;
    }

    while (true) {
        PeriodDetected =
            CreateNewLAStage(team, parameters, PerturbationResults, maxRefIteration, constructionTable);
        if (!PeriodDetected)
            break;
    }

    constructionTable.Seal();
    for (IterType stage = 0; stage < m_LAStageCount; ++stage) {
        m_LAStages[stage].LAThresholdC = Payload(m_LAStages[stage].LAIndex).LAThresholdC;
    }
    if (m_Study)
        m_Study->Composition = lap();
    CreateATFromLA(radius, UseSmallExponents);
    if constexpr (PExtras == PerturbExtras::Disable && std::is_same_v<Float, HDRFloat<double>> &&
                  std::is_same_v<PerturbType, HDRFloat<double>>) {
        // Only the HDR double source for the paired renderer uses small
        // exponents here. Follow the same longest-first selection order
        // as CreateATFromLA, including stages with equal step lengths.
        if (m_UseLAv3 && UseSmallExponents && m_UseAT && m_AT.StepLength > 1 &&
            m_AT.StepLength <= maxRefIteration) {
            for (auto stage = m_LAStageCount; stage > 0;) {
                const auto index = m_LAStages[--stage].LAIndex;
                const auto &row = Payload(index);
                if (row.GetLAi().StepLength == m_AT.StepLength && row.ZCoeff == m_AT.ZCoeff) {
                    RefinePairedTransform(PerturbationResults, row, Payload(index + 1), radius, m_AT);
                    break;
                }
            }
        }
    }
    if (m_Study)
        m_Study->Transform = lap();
    m_IsValid = true;

    finish();
}

void
SetCopyThreadDescription()
{
    FractalShark::Platform::SetCurrentThreadName(L"LAReference::CopyLAReference");
}

// TODO - this is a mess
#define InitializeApproximationData(IterType, T, SubType, PExtras)                                      \
    template void LAReference<IterType, T, SubType, PExtras>::GenerateApproximationData<T>(             \
        Platform::TaskWorkers & team,                                                                   \
        const PerturbationResults<IterType, T, PExtras> &PerturbationResults,                           \
        T radius,                                                                                       \
        bool UseSmallExponents);

InitializeApproximationData(uint32_t, float, float, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, float, float, PerturbExtras::Disable);
InitializeApproximationData(uint32_t, double, double, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, double, double, PerturbExtras::Disable);
InitializeApproximationData(uint32_t, FractalShark::HDRFloat<float>, float, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, FractalShark::HDRFloat<float>, float, PerturbExtras::Disable);
InitializeApproximationData(uint32_t, FractalShark::HDRFloat<double>, double, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, FractalShark::HDRFloat<double>, double, PerturbExtras::Disable);

InitializeApproximationData(uint32_t, float, float, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t, float, float, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint32_t, double, double, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t, double, double, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint32_t,
                            FractalShark::HDRFloat<float>,
                            float,
                            PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t,
                            FractalShark::HDRFloat<float>,
                            float,
                            PerturbExtras::SimpleCompression);
InitializeApproximationData(uint32_t,
                            FractalShark::HDRFloat<double>,
                            double,
                            PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t,
                            FractalShark::HDRFloat<double>,
                            double,
                            PerturbExtras::SimpleCompression);

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
void
LAReference<IterType, Float, SubType, PExtras>::CreateATFromLA(Float radius, bool UseSmallExponents)
{
    Float SqrRadius;

    if constexpr (IsHDR) {
        SqrRadius = radius.square();
        SqrRadius.Reduce();
    } else {
        SqrRadius = radius * radius;
    }

    for (auto Stage = m_LAStageCount; Stage > 0;) {
        Stage--;
        IterType LAIndex = m_LAStages[Stage].LAIndex;
        auto row = LogicalRow(LAIndex);
        row.CreateAT(m_AT, Payload(LAIndex + 1), UseSmallExponents, m_LAStages[Stage].LAThresholdC);
        m_AT.StepLength = row.GetLAi().StepLength;
        if (m_AT.StepLength > 0 && m_AT.Usable(SqrRadius)) {
            m_UseAT = true;
            return;
        }
    }
    m_UseAT = false;
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
bool
LAReference<IterType, Float, SubType, PExtras>::IsLAStageInvalid(IterType stageIndex,
                                                                 FloatComplexT dc) const
{
    return FractalShark::LA::IsThresholdExceeded(dc, m_LAStages[stageIndex].LAThresholdC);
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
IterType
LAReference<IterType, Float, SubType, PExtras>::getLAIndex(IterType CurrentLAStage)
{
    return m_LAStages[CurrentLAStage].LAIndex;
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
IterType
LAReference<IterType, Float, SubType, PExtras>::getMacroItCount(IterType CurrentLAStage)
{
    return m_LAStages[CurrentLAStage].MacroItCount;
}

#define InitializeLAReference(IterType, T, SubType, PExtras)                                            \
    template class LAReference<IterType, T, SubType, PExtras>;

InitializeLAReference(uint32_t, float, float, PerturbExtras::Disable);
InitializeLAReference(uint64_t, float, float, PerturbExtras::Disable);
InitializeLAReference(uint32_t, double, double, PerturbExtras::Disable);
InitializeLAReference(uint64_t, double, double, PerturbExtras::Disable);

InitializeLAReference(uint32_t, float, float, PerturbExtras::SimpleCompression);
InitializeLAReference(uint64_t, float, float, PerturbExtras::SimpleCompression);
InitializeLAReference(uint32_t, double, double, PerturbExtras::SimpleCompression);
InitializeLAReference(uint64_t, double, double, PerturbExtras::SimpleCompression);

InitializeLAReference(uint32_t, HDRFloat<float>, float, PerturbExtras::Disable);
InitializeLAReference(uint64_t, HDRFloat<float>, float, PerturbExtras::Disable);
InitializeLAReference(uint32_t, HDRFloat<double>, double, PerturbExtras::Disable);
InitializeLAReference(uint64_t, HDRFloat<double>, double, PerturbExtras::Disable);

InitializeLAReference(uint32_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression);
InitializeLAReference(uint64_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression);
InitializeLAReference(uint32_t, HDRFloat<double>, double, PerturbExtras::SimpleCompression);
InitializeLAReference(uint64_t, HDRFloat<double>, double, PerturbExtras::SimpleCompression);

} // namespace FractalShark
