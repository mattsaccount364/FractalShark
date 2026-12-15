#include "stdafx.h"

#include "ConsoleLog.h"
#include "Environment.h"
#include "LAParameters.h"
#include "LAReference.h"
#include "PerturbationResults.h"
#include "RefOrbitCalc.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <future>

// Imagina uses 4 for this periodDivisor number instead.
// Smaller = generally better perf, but more memory usage.
// Larger = generally worse perf, but less memory usage.  The idea is that if compression
// is enabled, then the priority is to reduce memory usage, so we want to use a larger
// number here.
template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
const int LAReference<IterType, Float, SubType, PExtras>::periodDivisor =
    PExtras == PerturbExtras::SimpleCompression ? 8 : 2;

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
IterType
LAReference<IterType, Float, SubType, PExtras>::LAsize()
{
    return (IterType)m_LAs.GetSize();
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
IterType
LAReference<IterType, Float, SubType, PExtras>::CalculatePeriod(IterType maxRefIteration,
                                                                double ratio,
                                                                IterType stepLength)
{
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
    const LAParametersRuntime<Float> &parameters,
    const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
    IterType maxRefIteration,
    ConstructionTable &constructionTable)
requires(PExtras != PerturbExtras::MaxCompression)
{

    // This is not supported.
    if (m_AddPointOptions == AddPointOptions::OpenExistingWithSave) {
        assert(false);
        FractalSharkLog::LogLine(__FILE__, __LINE__)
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
        LAsPerThread.emplace_back(rowsPerThread.back(), OptionsToUse, filename + L".construction");
    }

    for (size_t threadIndex = 0; threadIndex < StartIndexPromise.size(); threadIndex++) {
        StartIndexFuture[threadIndex] = StartIndexPromise[threadIndex].get_future();
    }

    // l:477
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
                       &FinishIndex,
                       &LastLAPerThread,
                       ThreadCount,
                       maxRefIteration,
                       this]() {
        Environment::SetCurrentThreadName(L"LAReference Starter Thread");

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
                    auto nextStart = StartIndexFuture[NextThread].get();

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
                   &StartIndexPromise,
                   &FinishIndex,
                   &LAsPerThread,
                   &LastLAPerThread,
                   ThreadCount,
                   maxRefIteration,
                   this](size_t ThreadID) {
        Environment::SetCurrentThreadName(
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
            StartIndexPromise[ThreadID].set_value(j);
        } else {
            auto nextStart = StartIndexFuture[NextThread].get();

            if (nextStart < 0) {
                return;
            }

            // Abort the current thread and leave its task to the previous
            StartIndexPromise[ThreadID].set_value(nextStart);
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
                    FractalSharkLog::LogLine(__FILE__, __LINE__) << L"Thread finished unexpected";
                    Environment::DebugBreakpoint();
                }

                if (j >= maxRefIteration) {
                    break;
                }

                if (NextThread < StartIndexFuture.size()) {
                    auto nextStart = StartIndexFuture[NextThread].get();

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

    std::vector<std::thread> threads;
    threads.reserve(ThreadCount);
    threads.emplace_back(Starter);
    for (size_t t = 1; t < ThreadCount; t++) {
        threads.emplace_back(Worker, t);
    }

    for (auto &thread : threads) {
        thread.join();
    }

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
        while ((index < threads.size() - 1) && (FinishIndex[j] > StartIndexFuture[index + 1].get())) {
            index++; // Skip, if there is a missalignment
        }
        index++;

        for (; index < threads.size(); index++) {
            const auto &threadData = LAsPerThread[index];

            if (m_Study && threadData.GetSize()) {
                ranges.push_back({index, end});
                end += threadData.GetSize();
            }
            constructionTable.Append(threadData);

            // If this thread managed to search
            if (FinishIndex[index] > StartIndexFuture[index].get()) {
                lastThreadToAdd = index;
            }

            j = index;
            while ((index < threads.size() - 1) &&
                   (FinishIndex[j] > StartIndexFuture[index + 1].get())) {
                index++; // Skip, if there is a missalignment
            }
        }

        if (m_Study) {
            m_Study->Merge = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
            m_Study->Ranges = ranges.size();
            for (const auto &range : ranges) {
                m_Study->CopiedRows += LAsPerThread[range.Worker].GetSize();
                m_Study->Identical &=
                    constructionTable.MatchesAt(LAsPerThread[range.Worker], range.Begin);
            }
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

// #pragma optimize( "", off )
template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
bool
LAReference<IterType, Float, SubType, PExtras>::CreateNewLAStage(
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
        FractalSharkLog::LogLine(__FILE__, __LINE__) << L"Too many stages :(";
    }

    if (CurrentStage >= MaxLAStages) {
        FractalSharkLog::LogLine(__FILE__, __LINE__) << L"Too many stages 2 :(";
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
        PrevStageLAIj = &m_LAs[PrevStageLAIndex + j].GetLAi();
        i += PrevStageLAIj->StepLength;
    }
    m_LAStageCount++;
    if (m_LAStageCount > MaxLAStages) {
        FractalSharkLog::LogLine(__FILE__, __LINE__) << L"Too many stages (3) :(";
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

                const LAInfoI<IterType> PrevStageLAIj = constructionTable[PrevStageLAIndexj].GetLAi();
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

    m_LAStages[CurrentStage].MacroItCount = LAsize() - m_LAStages[CurrentStage].LAIndex;

    AppendTerminalEntry(
        parameters,
        PerturbationResults.template GetComplex<SubType>(*compressionHelper, maxRefIteration),
        constructionTable);
    return true;
}

template <typename IterType, class Float, class SubType, PerturbExtras PExtras>
template <typename PerturbType>
void
LAReference<IterType, Float, SubType, PExtras>::GenerateApproximationData(
    const PerturbationResults<IterType, PerturbType, PExtras> &PerturbationResults,
    Float radius,
    bool UseSmallExponents)
requires(PExtras != PerturbExtras::MaxCompression)
{
    m_UseSmallExponents = UseSmallExponents;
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
        m_LAs, m_AddPointOptions, m_LAs.GetFilename() + L".construction"};
    const LAParametersRuntime<Float> parameters{m_LAParameters};
    bool PeriodDetected;
    if (m_LAParameters.GetThreading() == LAParameters::LAThreadingAlgorithm::MultiThreaded) {
        PeriodDetected =
            CreateLAFromOrbitMT(parameters, PerturbationResults, maxRefIteration, constructionTable);
    } else {
        PeriodDetected =
            CreateLAFromOrbit(parameters, PerturbationResults, maxRefIteration, constructionTable);
    }

    if (m_Study)
        m_Study->StageZero = lap();
    auto finish = [&]() {
        for (IterType stage = 0; stage < m_LAStageCount; ++stage) {
            m_LAStages[stage].LAThresholdC = m_LAs[m_LAStages[stage].LAIndex].LAThresholdC;
        }
        m_LAStages.MutableResize(m_LAStageCount);
        m_LAs.Trim();
        m_LAStages.Trim();
    };

    if (!PeriodDetected) {
        finish();
        return;
    }

    while (true) {
        PeriodDetected =
            CreateNewLAStage(parameters, PerturbationResults, maxRefIteration, constructionTable);
        if (!PeriodDetected)
            break;
    }

    for (IterType stage = 0; stage < m_LAStageCount; ++stage) {
        m_LAStages[stage].LAThresholdC = m_LAs[m_LAStages[stage].LAIndex].LAThresholdC;
    }
    if (m_Study)
        m_Study->Composition = lap();
    CreateATFromLA(radius, UseSmallExponents);
    if (m_Study)
        m_Study->Transform = lap();
    m_IsValid = true;

    finish();
}

void
SetCopyThreadDescription()
{
    Environment::SetCurrentThreadName(L"LAReference::CopyLAReference");
}

// TODO - this is a mess
#define InitializeApproximationData(IterType, T, SubType, PExtras)                                      \
    template void LAReference<IterType, T, SubType, PExtras>::GenerateApproximationData<T>(             \
        const PerturbationResults<IterType, T, PExtras> &PerturbationResults,                           \
        T radius,                                                                                       \
        bool UseSmallExponents);

InitializeApproximationData(uint32_t, float, float, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, float, float, PerturbExtras::Disable);
InitializeApproximationData(uint32_t, double, double, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, double, double, PerturbExtras::Disable);
InitializeApproximationData(uint32_t, ::HDRFloat<float>, float, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, ::HDRFloat<float>, float, PerturbExtras::Disable);
InitializeApproximationData(uint32_t, ::HDRFloat<double>, double, PerturbExtras::Disable);
InitializeApproximationData(uint64_t, ::HDRFloat<double>, double, PerturbExtras::Disable);

InitializeApproximationData(uint32_t, float, float, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t, float, float, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint32_t, double, double, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t, double, double, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint32_t, ::HDRFloat<float>, float, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t, ::HDRFloat<float>, float, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint32_t, ::HDRFloat<double>, double, PerturbExtras::SimpleCompression);
InitializeApproximationData(uint64_t, ::HDRFloat<double>, double, PerturbExtras::SimpleCompression);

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
        m_LAs[LAIndex].CreateAT(
            m_AT, m_LAs[LAIndex + 1], UseSmallExponents, m_LAStages[Stage].LAThresholdC);
        m_AT.StepLength = m_LAs[LAIndex].GetLAi().StepLength;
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
