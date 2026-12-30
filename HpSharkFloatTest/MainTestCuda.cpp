#include "CommandLineOptions.h"
#include "Conversion.h"
#include "DbgHeap.h"
#include "GpuPrecisionDispatch.h"
#include "HpSharkFloat.h"
#include "HpSharkTestConfig.h"
#include "KernelInvoke.h"
#include "TestParams.h"
#include "TestTracker.h"
#include "Tests.h"

#include "HDRFloat.h"
#include "LaunchParams.h"
#include "MainTestCuda.h"
#include "heap_allocator/include/HeapCpp.h"

#include <cuda_runtime.h>

#include "Environment.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdarg.h>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

// -----------------------------------------------------------------------------
// The numeric enum is the CLI contract. Keep descriptions, view selection and
// option applicability together so the menu cannot drift from dispatch.
namespace HpShark::Tests {

enum class ModeKind { Exit, Correctness, Sweep, View, FeatureFinder, Random };
struct ModeDescription {
    BasicCorrectnessMode mode;
    const char *label;
    ModeKind kind;
    size_t view;
};
constexpr ModeDescription Modes[] = {
    {BasicCorrectnessMode::Error, "Error", ModeKind::Exit, 0},
    {BasicCorrectnessMode::Correctness_P1, "Correctness (Params1)", ModeKind::Correctness, 0},
    {BasicCorrectnessMode::CorrectnessFeatureFinder, "Correctness NR", ModeKind::Correctness, 0},
    {BasicCorrectnessMode::PerfSweep, "Performance Sweep", ModeKind::Sweep, 0},
    {BasicCorrectnessMode::PerfSingleView5, "Performance Single View5", ModeKind::View, 5},
    {BasicCorrectnessMode::PerfSingleView30, "Performance Single View30", ModeKind::View, 30},
    {BasicCorrectnessMode::PerfSingleView32, "Performance Single View32", ModeKind::View, 32},
    {BasicCorrectnessMode::PerfSingleFeatureFinderView5,
     "Performance Single NR View5",
     ModeKind::FeatureFinder,
     5},
    {BasicCorrectnessMode::PerfSingleFeatureFinderView30,
     "Performance Single NR View30",
     ModeKind::FeatureFinder,
     30},
    {BasicCorrectnessMode::PerfSingleFeatureFinderView32,
     "Performance Single NR View32",
     ModeKind::FeatureFinder,
     32},
    {BasicCorrectnessMode::Correctness_P1_to_P5, "Correctness (Params1..5)", ModeKind::Correctness, 0},
    {BasicCorrectnessMode::PerfSingleRef, "Performance Single Reference Orbit", ModeKind::Random, 0},
    {BasicCorrectnessMode::PerfSingleViewAny, "Performance Single View (any)", ModeKind::View, 0},
};

static const ModeDescription &
DescribeMode(BasicCorrectnessMode mode)
{
    for (const auto &entry : Modes)
        if (entry.mode == mode)
            return entry;
    return Modes[0];
}

// Test base IDs (remove magic numbers)
// -----------------------------------------------------------------------------
namespace TestIds {
constexpr int kConversion = 0;

constexpr int kFullCorrectness = 2000;

constexpr int kFullPerf = 14000;

constexpr int kPerfView30 = 16020;
constexpr int kPerfView32 = 16030;
constexpr int kPerfView5 = 16010;
constexpr int kPerfViewAny = 16100;

constexpr int kPerfSweepStart = 1000;
} // namespace TestIds

// -----------------------------------------------------------------------------
// Utilities
// -----------------------------------------------------------------------------
static bool waitForKey = true;

static char
PressKey()
{
    if (!waitForKey)
        return 'q';
    std::cout << "Press any key to continue...";
    return static_cast<char>(FractalShark::Platform::ConsoleReadCharBlocking());
}

static bool
ContinueAfterFailure(bool res)
{
    if (res)
        return true;
    return PressKey() != 'q';
}

/// Robust console line input using Environment console input (no std::getline mixing).
/// - If user provides any input (even invalid), interactive mode becomes true.
/// - If interactive mode is true, subsequent prompts wait indefinitely.
/// - On timeout:
///     * if buffer empty -> returns defaultValue
///     * if buffer non-empty (user started typing but didn't press Enter) -> accepts buffer
struct PromptResult {
    int value = 0;
    bool gotAnyInput = false; // user typed something (even if invalid)
    bool parsed = false;
    std::string input;
};

static std::string_view
TrimPromptText(std::string_view text)
{
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
        text.remove_suffix(1);
    }
    return text;
}

static std::optional<CommandLineValueKind>
TryParseLimbSelectionKeyword(std::string_view text)
{
    text = TrimPromptText(text);
    if (text == "auto") {
        return CommandLineValueKind::Auto;
    }
    if (text == "production") {
        return CommandLineValueKind::Production;
    }
    return std::nullopt;
}

static bool
TryParsePromptInt(std::string_view text, int &value)
{
    if (text.empty()) {
        return false;
    }

    const char *first = text.data();
    const char *last = first + text.size();
    while (first != last && (*first == ' ' || *first == '\t')) {
        ++first;
    }

    if (first == last) {
        return false;
    }

    if (*first == '+') {
        ++first;
        if (first == last || *first == '-') {
            return false;
        }
    }

    int parsedValue = 0;
    const auto parseResult = std::from_chars(first, last, parsedValue, 10);
    if (parseResult.ec != std::errc{} || parseResult.ptr == first) {
        return false;
    }

    for (const char *ptr = parseResult.ptr; ptr != last; ++ptr) {
        if (*ptr != ' ' && *ptr != '\t') {
            return false;
        }
    }

    value = parsedValue;
    return true;
}

static PromptResult
PromptIntWithTimeout(const std::string &promptText,
                     int defaultValue,
                     int timeoutSec,
                     bool &interactiveMode,
                     int sleepIntervalMs = 50)
{
    std::cout << promptText << " " << std::flush;

    bool waitForever = interactiveMode;

    auto deadline = std::chrono::steady_clock::now() + (waitForever ? std::chrono::hours(24 * 365 * 100)
                                                                    : std::chrono::seconds(timeoutSec));

    std::string buf;
    bool pressedEnter = false;
    while (waitForever || std::chrono::steady_clock::now() < deadline) {
        if (FractalShark::Platform::ConsoleKeyAvailable()) {
            int ch = FractalShark::Platform::ConsoleReadCharBlocking();

            if (ch == '\r' || ch == '\n') {
                pressedEnter = true;
                std::cout << "\n";
                break;
            }

            // Backspace
            if (ch == '\b' || ch == 0x7f) {
                waitForever = true;     // <-- new: don't timeout mid-edit
                interactiveMode = true; // optional: make prompts sticky globally now

                if (!buf.empty()) {
                    buf.pop_back();
                    std::cout << "\b \b" << std::flush;
                }
                continue;
            }

            // Ctrl+C etc: ignore
            if (ch < 32) {
                continue;
            }

            waitForever = true;     // <-- new
            interactiveMode = true; // optional (see note below)

            buf.push_back((char)ch);
            std::cout << (char)ch << std::flush;
        } else {
            FractalShark::Platform::SleepMs(sleepIntervalMs);
        }
    }

    PromptResult out;
    out.gotAnyInput = !buf.empty();
    out.input = buf;

    // Timeout case: only possible if we never went waitForever
    if (!pressedEnter && !waitForever && std::chrono::steady_clock::now() >= deadline) {
        std::cout << "\n(no input in " << timeoutSec << "s, defaulting to " << defaultValue << ")\n";
        out.value = defaultValue;
        return out;
    }

    if (buf.empty()) {
        out.value = defaultValue;
        return out;
    }

    int value = 0;
    if (TryParsePromptInt(buf, value)) {
        out.value = value;
        out.parsed = true;
    } else if (TryParseLimbSelectionKeyword(buf)) {
        out.value = defaultValue;
    } else {
        std::cout << "(could not parse \"" << buf << "\", defaulting to " << defaultValue << ")\n";
        out.value = defaultValue;
    }
    return out;
}

template <typename T>
static bool
IsCommandLineSupplied(const CommandLineOptionValue<T> &option)
{
    return option.m_Kind != CommandLineValueKind::Omitted;
}

static int
ResolveIntOption(const CommandLineOptionValue<int> &option,
                 const std::string &promptText,
                 int defaultValue,
                 int timeoutInSec,
                 bool &interactiveMode)
{
    if (option.m_Kind == CommandLineValueKind::Explicit) {
        return option.m_Value;
    }
    if (option.m_Kind == CommandLineValueKind::Auto) {
        return defaultValue;
    }
    return PromptIntWithTimeout(promptText, defaultValue, timeoutInSec, interactiveMode).value;
}

static bool
ResolveBooleanOption(const CommandLineOptionValue<int> &option,
                     const std::string &promptText,
                     bool defaultValue,
                     int timeoutInSec,
                     bool &interactiveMode,
                     bool &value)
{
    const int defaultInt = defaultValue ? 1 : 0;
    const int resolved = ResolveIntOption(option, promptText, defaultInt, timeoutInSec, interactiveMode);
    if (resolved != 0 && resolved != 1) {
        std::cerr << "Boolean test option must be 0 or 1.\n";
        return false;
    }
    value = resolved != 0;
    return true;
}

static bool
ApplyMpirThreadingOption(int value, HpShark::TestParams::MpirThreadingMode &threadingMode)
{
    switch (value) {
        case -1:
            threadingMode = HpShark::TestParams::MpirThreadingMode::Disabled;
            return true;
        case 0:
            threadingMode = HpShark::TestParams::MpirThreadingMode::MultiThreaded;
            return true;
        case 1:
            threadingMode = HpShark::TestParams::MpirThreadingMode::SingleThreaded;
            return true;
        default:
            std::cerr << "MPIR threading must be off (-1), MT (0), or ST (1).\n";
            return false;
    }
}

static bool
IsRunPerfModesMode(BasicCorrectnessMode mode)
{
    const auto kind = DescribeMode(mode).kind;
    return kind == ModeKind::Sweep || kind == ModeKind::View || kind == ModeKind::FeatureFinder;
}

static bool
IsRunPerfBasicOpMode(BasicCorrectnessMode mode)
{
    const auto kind = DescribeMode(mode).kind;
    return kind == ModeKind::Random;
}

static bool
IsCorrectnessMode(BasicCorrectnessMode mode)
{
    const auto kind = DescribeMode(mode).kind;
    return kind == ModeKind::Correctness;
}

static bool
IsFullReferenceViewMode(BasicCorrectnessMode mode)
{
    const auto kind = DescribeMode(mode).kind;
    return kind == ModeKind::View;
}

static bool
ValidateCommandLineApplicability(const CommandLineOptions &options, BasicCorrectnessMode mode)
{
    const bool isPerfModesMode = IsRunPerfModesMode(mode);
    const bool isBasicOpMode = IsRunPerfBasicOpMode(mode);
    const bool isSweepMode = mode == BasicCorrectnessMode::PerfSweep;
    const bool isViewMode = IsFullReferenceViewMode(mode) || isSweepMode;

    if ((IsCommandLineSupplied(options.m_CudaIterations) || IsCommandLineSupplied(options.m_NumIters) ||
         IsCommandLineSupplied(options.m_NumBlocks) || IsCommandLineSupplied(options.m_NumThreads)) &&
        !isPerfModesMode && !isBasicOpMode) {
        std::cerr << "Performance options require a performance mode.\n";
        return false;
    }

    if (IsCommandLineSupplied(options.m_MpirThreading) && !isPerfModesMode && !isBasicOpMode) {
        std::cerr << "--mpir-threading is only valid for the view/operator performance modes.\n";
        return false;
    }

    if (IsCommandLineSupplied(options.m_Infinite) && !IsCorrectnessMode(mode)) {
        std::cerr << "--infinite is only valid for a correctness mode.\n";
        return false;
    }

    if (IsCommandLineSupplied(options.m_View) && mode != BasicCorrectnessMode::PerfSingleViewAny) {
        std::cerr << "--view is only valid with mode 12 (PerfSingle View Any).\n";
        return false;
    }

    const bool isFeatureFinderView5 = mode == BasicCorrectnessMode::PerfSingleFeatureFinderView5;
    if ((IsCommandLineSupplied(options.m_StorageLimbs) ||
         IsCommandLineSupplied(options.m_EffectiveLimbs)) &&
        !isViewMode && !isFeatureFinderView5) {
        std::cerr
            << "Limb options require a full-reference view mode, NR view 5, or the performance sweep.\n";
        return false;
    }

    return true;
}

struct FullReferencePerfLimbOptions {
    CommandLineOptionValue<uint32_t> m_StorageLimbs;
    CommandLineOptionValue<uint32_t> m_EffectiveLimbs;
};

static bool
IsProductionLimbSelectionRequested(const FullReferencePerfLimbOptions &options)
{
    return options.m_StorageLimbs.m_Kind == CommandLineValueKind::Production ||
           options.m_EffectiveLimbs.m_Kind == CommandLineValueKind::Production;
}

static FullReferencePerfLimbSelection
ResolveAutomaticLimbSelection(Operator referenceOperator,
                              const FullReferencePerfPrecision &precision,
                              const FullReferencePerfLimbOptions &options)
{
    const FullReferencePerfLimbSelection &defaultSelection = IsProductionLimbSelectionRequested(options)
                                                                 ? precision.m_ProductionSelection
                                                                 : precision.m_DefaultSelection;
    FullReferencePerfLimbSelection selection = defaultSelection;

    if (options.m_StorageLimbs.m_Kind == CommandLineValueKind::Explicit) {
        selection.m_StorageLimbs = options.m_StorageLimbs.m_Value;
        if (options.m_EffectiveLimbs.m_Kind != CommandLineValueKind::Explicit) {
            selection.m_EffectiveLimbs = GetFullReferencePerfEffectiveLimbs(
                referenceOperator, precision.m_RequestedPrecisionLimbs, selection.m_StorageLimbs);
        }
    }
    if (options.m_EffectiveLimbs.m_Kind == CommandLineValueKind::Explicit) {
        selection.m_EffectiveLimbs = options.m_EffectiveLimbs.m_Value;
    }

    return selection;
}

static bool
PromptSupportedLimbCount(const std::string &promptText,
                         uint32_t defaultValue,
                         int timeoutInSec,
                         bool &interactiveMode,
                         CommandLineOptionValue<uint32_t> &option)
{
    for (;;) {
        const PromptResult prompt = PromptIntWithTimeout(
            promptText, static_cast<int>(defaultValue), timeoutInSec, interactiveMode);
        if (!prompt.gotAnyInput) {
            option.m_Kind = CommandLineValueKind::Auto;
            option.m_Value = defaultValue;
            return true;
        }

        if (const auto keyword = TryParseLimbSelectionKeyword(prompt.input)) {
            option.m_Kind = *keyword;
            option.m_Value = defaultValue;
            return true;
        }

        if (prompt.parsed && prompt.value >= 0 &&
            HpShark::IsSupportedLimbCount(static_cast<uint32_t>(prompt.value))) {
            option.m_Kind = CommandLineValueKind::Explicit;
            option.m_Value = static_cast<uint32_t>(prompt.value);
            return true;
        }

        std::cout << "Storage limbs must be one of 256, 512, 1024, 2048, 4096, 8192, "
                     "16384, 32768, 65536, 131072, 262144, or 524288; enter auto or "
                     "production for a preset.\n";
    }
}

static bool
PromptEffectiveLimbCount(const std::string &promptText,
                         uint32_t defaultValue,
                         uint32_t minimumValue,
                         uint32_t maximumValue,
                         int timeoutInSec,
                         bool &interactiveMode,
                         CommandLineOptionValue<uint32_t> &option)
{
    for (;;) {
        const PromptResult prompt = PromptIntWithTimeout(
            promptText, static_cast<int>(defaultValue), timeoutInSec, interactiveMode);
        if (!prompt.gotAnyInput) {
            option.m_Kind = CommandLineValueKind::Auto;
            option.m_Value = defaultValue;
            return true;
        }

        if (const auto keyword = TryParseLimbSelectionKeyword(prompt.input)) {
            option.m_Kind = *keyword;
            option.m_Value = defaultValue;
            return true;
        }

        if (prompt.parsed && prompt.value >= 0 && static_cast<uint32_t>(prompt.value) >= minimumValue &&
            static_cast<uint32_t>(prompt.value) <= maximumValue) {
            option.m_Kind = CommandLineValueKind::Explicit;
            option.m_Value = static_cast<uint32_t>(prompt.value);
            return true;
        }

        std::cout << "Effective limbs must be in the range " << minimumValue << ".." << maximumValue
                  << "; enter auto or production for a preset.\n";
    }
}

static bool
PromptSweepLimbCount(const std::string &promptText,
                     bool storageLimbs,
                     int timeoutInSec,
                     bool &interactiveMode,
                     CommandLineOptionValue<uint32_t> &option)
{
    for (;;) {
        const PromptResult prompt = PromptIntWithTimeout(promptText, 0, timeoutInSec, interactiveMode);
        if (!prompt.gotAnyInput) {
            option.m_Kind = CommandLineValueKind::Auto;
            option.m_Value = 0;
            return true;
        }

        if (const auto keyword = TryParseLimbSelectionKeyword(prompt.input)) {
            option.m_Kind = *keyword;
            option.m_Value = 0;
            return true;
        }

        if (prompt.parsed && prompt.value > 0 &&
            (!storageLimbs || HpShark::IsSupportedLimbCount(static_cast<uint32_t>(prompt.value)))) {
            option.m_Kind = CommandLineValueKind::Explicit;
            option.m_Value = static_cast<uint32_t>(prompt.value);
            return true;
        }

        if (storageLimbs) {
            std::cout << "Enter a supported storage limb count, auto, or production.\n";
        } else {
            std::cout << "Enter a positive effective limb count, auto, or production.\n";
        }
    }
}

template <Operator referenceOperator>
static bool
ResolveSingleViewLimbSelection(const CommandLineOptions &options,
                               size_t view,
                               int timeoutInSec,
                               bool &interactiveMode,
                               FullReferencePerfLimbSelection &selection)
{
    const auto precision = GetFullReferencePerfPrecision(referenceOperator, view);
    FullReferencePerfLimbOptions limbOptions{options.m_StorageLimbs, options.m_EffectiveLimbs};

    const bool productionDefault = IsProductionLimbSelectionRequested(limbOptions);
    const auto &defaultSelection =
        productionDefault ? precision.m_ProductionSelection : precision.m_DefaultSelection;
    if (limbOptions.m_StorageLimbs.m_Kind == CommandLineValueKind::Omitted) {
        std::ostringstream prompt;
        prompt << "Storage limbs? Default " << defaultSelection.m_StorageLimbs;
        if (!productionDefault && precision.m_DefaultIsBenchmarkPreset) {
            prompt << " (benchmark preset; production-derived storage "
                   << precision.m_ProductionSelection.m_StorageLimbs << ", effective "
                   << precision.m_ProductionSelection.m_EffectiveLimbs << ')';
        } else {
            prompt << " (production-derived)";
        }
        prompt << " (supported powers of two 256..524288):";
        if (view == 5)
            prompt << " view 5 low-limb=256..1024, high-limb=2048+";
        PromptSupportedLimbCount(prompt.str(),
                                 defaultSelection.m_StorageLimbs,
                                 timeoutInSec,
                                 interactiveMode,
                                 limbOptions.m_StorageLimbs);
    }

    if (limbOptions.m_EffectiveLimbs.m_Kind == CommandLineValueKind::Omitted) {
        FullReferencePerfLimbOptions automaticOptions = limbOptions;
        automaticOptions.m_EffectiveLimbs.m_Kind = CommandLineValueKind::Auto;
        const auto automaticSelection =
            ResolveAutomaticLimbSelection(referenceOperator, precision, automaticOptions);
        std::ostringstream prompt;
        prompt << "Effective limbs? Default " << automaticSelection.m_EffectiveLimbs << " (range "
               << GetMinimumFullReferencePerfEffectiveLimbs(referenceOperator,
                                                            automaticSelection.m_StorageLimbs)
               << ".." << automaticSelection.m_StorageLimbs;
        const bool effectiveProductionDefault = IsProductionLimbSelectionRequested(limbOptions);
        if (!effectiveProductionDefault && precision.m_DefaultIsBenchmarkPreset &&
            limbOptions.m_StorageLimbs.m_Kind != CommandLineValueKind::Explicit) {
            prompt << "; benchmark preset; production-derived "
                   << precision.m_ProductionSelection.m_EffectiveLimbs;
        } else if (effectiveProductionDefault) {
            prompt << "; production-derived";
        }
        prompt << "):";
        PromptEffectiveLimbCount(prompt.str(),
                                 automaticSelection.m_EffectiveLimbs,
                                 GetMinimumFullReferencePerfEffectiveLimbs(
                                     referenceOperator, automaticSelection.m_StorageLimbs),
                                 automaticSelection.m_StorageLimbs,
                                 timeoutInSec,
                                 interactiveMode,
                                 limbOptions.m_EffectiveLimbs);
    }

    selection = ResolveAutomaticLimbSelection(referenceOperator, precision, limbOptions);
    if (!IsValidFullReferencePerfLimbSelection(referenceOperator, selection)) {
        std::cerr << "Invalid limb selection for the selected reference implementation: storage="
                  << selection.m_StorageLimbs << ", effective=" << selection.m_EffectiveLimbs << ".\n";
        return false;
    }
    return true;
}

static bool
ResolveSweepLimbOverride(const CommandLineOptions &options,
                         int timeoutInSec,
                         bool &interactiveMode,
                         FullReferencePerfLimbOptions &limbOptions)
{
    limbOptions = FullReferencePerfLimbOptions{options.m_StorageLimbs, options.m_EffectiveLimbs};
    if (limbOptions.m_StorageLimbs.m_Kind == CommandLineValueKind::Omitted) {
        PromptSweepLimbCount(
            "Storage limbs override for all sweep views? Default auto (saved benchmark presets):",
            true,
            timeoutInSec,
            interactiveMode,
            limbOptions.m_StorageLimbs);
    }
    if (limbOptions.m_EffectiveLimbs.m_Kind == CommandLineValueKind::Omitted) {
        PromptSweepLimbCount(
            "Effective limbs override for all sweep views? Default auto (saved benchmark presets):",
            false,
            timeoutInSec,
            interactiveMode,
            limbOptions.m_EffectiveLimbs);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Correctness tests
// -----------------------------------------------------------------------------
template <typename TestSharkParams>
static bool
CorrectnessTests(const HpShark::TestParams &testParams, bool &allPassed)
{
    const bool conversionsPassed = TestConversion<TestSharkParams>(TestIds::kConversion, testParams);
    allPassed &= conversionsPassed;
    if (!ContinueAfterFailure(conversionsPassed))
        return false;
    const bool res = TestAllBinaryOp<TestSharkParams, Operator::ReferenceOrbit2>(
        TestIds::kFullCorrectness, testParams);
    allPassed &= res;
    if (!ContinueAfterFailure(res))
        return false;

    return true;
}

bool
RunCorrectnessTest(BasicCorrectnessMode mode, const HpShark::TestParams &testParams)
{
    // Only run for correctness modes.
    // (Assumes these enum values exist elsewhere)
    if (!IsCorrectnessMode(mode) || mode == BasicCorrectnessMode::CorrectnessFeatureFinder) {
        return false;
    }

    bool allPassed = true;
    do {
        if (!CorrectnessTests<TestCorrectnessSharkParams1>(testParams, allPassed))
            return false;

        if (mode == BasicCorrectnessMode::Correctness_P1_to_P5) {
            if (!CorrectnessTests<TestCorrectnessSharkParams2>(testParams, allPassed))
                return false;
            if (!CorrectnessTests<TestCorrectnessSharkParams3>(testParams, allPassed))
                return false;
            if (!CorrectnessTests<TestCorrectnessSharkParams4>(testParams, allPassed))
                return false;
            if (!CorrectnessTests<TestCorrectnessSharkParams5>(testParams, allPassed))
                return false;
        }

    } while (testParams.m_TestInfiniteCorrectness);

    PressKey();
    return allPassed;
}

// -----------------------------------------------------------------------------
// Performance modes (split into smaller dispatchable functions)
// -----------------------------------------------------------------------------

template <Operator referenceOperator>
static bool
RunPerfFullSweep(int numIters,
                 int internalTestLoopCount,
                 const FullReferencePerfLimbOptions &limbOptions,
                 const HpShark::TestParams &testParams)
{
    static_assert(IsReferenceOrbitOperator<referenceOperator>);

    bool res = true;
    TestTracker Tests(testParams);

    int testBaseLocal = TestIds::kPerfSweepStart;
    constexpr std::pair<int, int> blockThreadPairs[] = {
        {64, 128},
        {64, 256},
        {64, 512},

        {65, 256},

        {128, 128},
        {128, 256},
        {128, 512},

        {129, 256},

        {256, 128},
        {256, 256},

        {170, 128},
        {170, 256},
        {170, 512},

        {340, 128},
        {340, 256},
    };

    // Resolve every view before launching any work so an invalid override cannot leave a partial sweep.
    struct SweepView {
        size_t view;
        FullReferencePerfLimbSelection selection;
    };
    SweepView views[] = {{30, {}}, {32, {}}, {5, {}}};
    for (auto &[view, selection] : views) {
        const auto precision = GetFullReferencePerfPrecision(referenceOperator, view);
        selection = ResolveAutomaticLimbSelection(referenceOperator, precision, limbOptions);
        if (!IsValidFullReferencePerfLimbSelection(referenceOperator, selection)) {
            std::cerr << "Invalid sweep limb selection for view " << view
                      << ": storage=" << selection.m_StorageLimbs
                      << ", effective=" << selection.m_EffectiveLimbs << "\n";
            return false;
        }
    }
    for (const auto &[numBlocks, numThreads] : blockThreadPairs) {
        for (const auto &[view, selection] : views) {
            res = TestFullReferencePerfView<referenceOperator>(Tests,
                                                               numBlocks,
                                                               numThreads,
                                                               testBaseLocal,
                                                               numIters,
                                                               internalTestLoopCount,
                                                               view,
                                                               selection);
            if (!ContinueAfterFailure(res))
                return false;
            testBaseLocal += std::max(100, numIters);
        }
    }

    return Tests.CheckAllTestsPassed();
}

template <Operator referenceOperator>
static bool
RunPerfModes(BasicCorrectnessMode mode,
             int timeoutInSec,
             bool &interactiveMode,
             const CommandLineOptions &options,
             const HpShark::TestParams &baseTestParams)
{
    static_assert(IsReferenceOrbitOperator<referenceOperator>);

    // Only run for perf modes.
    if (!IsRunPerfModesMode(mode)) {
        return false;
    }

    bool allPassed = true;
    const bool isFeatureFinderMode = DescribeMode(mode).kind == ModeKind::FeatureFinder;
    const int internalTestLoopCount =
        ResolveIntOption(options.m_CudaIterations,
                         "CUDA iteration count? Default 1000 (NR: 0=convergence)",
                         1000,
                         timeoutInSec,
                         interactiveMode);

    // NumIters: skip for NR convergence mode (internalTestLoopCount == 0)
    int numIters = 1;
    if (!(isFeatureFinderMode && internalTestLoopCount == 0)) {
        numIters = ResolveIntOption(
            options.m_NumIters, "NumIters? Default 5", 5, timeoutInSec, interactiveMode);
    }

    const int numBlocks = ResolveIntOption(
        options.m_NumBlocks, "NumBlocks? Default 65, 0 for auto", 65, timeoutInSec, interactiveMode);
    const int numThreads = ResolveIntOption(
        options.m_NumThreads, "NumThreads? Default 256, 0 for auto", 256, timeoutInSec, interactiveMode);
    if (numIters <= 0 || numIters > (INT_MAX - 20000) / 45 || internalTestLoopCount < 0 ||
        (mode == BasicCorrectnessMode::PerfSingleRef && internalTestLoopCount == 0) || numBlocks < 0 ||
        numThreads < 0 || numThreads > 1024 || numThreads % 32 != 0 ||
        (numBlocks > 0 && (numThreads == 0 || numBlocks > INT_MAX / numThreads))) {
        std::cerr
            << "Invalid iteration count or CUDA launch dimensions. Use 0 blocks for automatic launch.\n";
        return false;
    }
    const HpShark::LaunchParams launchParams{numBlocks, numThreads};

    // MPIR threading option for view modes
    const int mpirThreading = ResolveIntOption(options.m_MpirThreading,
                                               "MPIR threading? -1=off(default), 0=MT, 1=ST:",
                                               -1,
                                               timeoutInSec,
                                               interactiveMode);
    HpShark::TestParams testParams = baseTestParams;
    if (!ApplyMpirThreadingOption(mpirThreading, testParams.m_MpirThreading))
        return false;

    size_t selectedView = DescribeMode(mode).view;
    FullReferencePerfLimbSelection selectedLimbSelection;
    if (IsFullReferenceViewMode(mode)) {
        if (selectedView == 0) {
            const int view = ResolveIntOption(options.m_View,
                                              "View number (1..34)?  5/30/32 use verified baselines",
                                              5,
                                              timeoutInSec,
                                              interactiveMode);
            if (view < 1 || view > 34) {
                std::cerr << "View number must be in the range 1..34.\n";
                return false;
            }
            selectedView = static_cast<size_t>(view);
        }

        if (!ResolveSingleViewLimbSelection<referenceOperator>(
                options, selectedView, timeoutInSec, interactiveMode, selectedLimbSelection)) {
            return false;
        }
    } else if (mode == BasicCorrectnessMode::PerfSingleFeatureFinderView5) {
        selectedView = 5;
        if (!ResolveSingleViewLimbSelection<referenceOperator>(
                options, selectedView, timeoutInSec, interactiveMode, selectedLimbSelection)) {
            return false;
        }
    }

    FullReferencePerfLimbOptions sweepLimbOptions;
    if (mode == BasicCorrectnessMode::PerfSweep &&
        !ResolveSweepLimbOverride(options, timeoutInSec, interactiveMode, sweepLimbOptions)) {
        return false;
    }
    if (IsFullReferenceViewMode(mode)) {
        TestTracker Tests(testParams);
        auto res = TestFullReferencePerfView<referenceOperator>(
            Tests,
            launchParams.NumBlocks,
            launchParams.ThreadsPerBlock,
            static_cast<int>(mode == BasicCorrectnessMode::PerfSingleView30   ? TestIds::kPerfView30
                             : mode == BasicCorrectnessMode::PerfSingleView32 ? TestIds::kPerfView32
                             : mode == BasicCorrectnessMode::PerfSingleView5  ? TestIds::kPerfView5
                                                                              : TestIds::kPerfViewAny),
            numIters,
            internalTestLoopCount,
            selectedView,
            selectedLimbSelection);
        allPassed &= res;
        if (!ContinueAfterFailure(res))
            return false;
    }

    if (mode == BasicCorrectnessMode::PerfSingleFeatureFinderView5) {
        TestTracker Tests(testParams);
        bool res = true;
        auto runFeatureFinderView5 = [&]<class SharkFloatParams>() {
            res = TestFeatureFinderView5<SharkFloatParams, referenceOperator>(
                Tests,
                0,
                launchParams,
                static_cast<uint64_t>(internalTestLoopCount),
                selectedLimbSelection.m_EffectiveLimbs,
                numIters);
        };
        HpShark::DispatchByLimbCount<HpShark::SharkParamsFeatureFinderFamily>(
            selectedLimbSelection.m_StorageLimbs, runFeatureFinderView5);
        allPassed &= res;
        if (!ContinueAfterFailure(res))
            return false;
    }

    if (mode == BasicCorrectnessMode::PerfSingleFeatureFinderView30) {
        TestTracker Tests(testParams);
        auto res = TestFeatureFinderView30<SharkParamsFeatureFinder7, referenceOperator>(
            Tests, 0, launchParams, static_cast<uint64_t>(internalTestLoopCount), numIters);
        allPassed &= res;
        if (!ContinueAfterFailure(res))
            return false;
    }

    if (mode == BasicCorrectnessMode::PerfSingleFeatureFinderView32) {
        TestTracker Tests(testParams);
        auto res = TestFeatureFinderView32<SharkParamsFeatureFinder9, referenceOperator>(
            Tests, 0, launchParams, static_cast<uint64_t>(internalTestLoopCount), numIters);
        allPassed &= res;
        if (!ContinueAfterFailure(res))
            return false;
    }

    if (mode == BasicCorrectnessMode::PerfSweep) {
        const bool sweepPassed = RunPerfFullSweep<referenceOperator>(
            numIters, internalTestLoopCount, sweepLimbOptions, testParams);
        allPassed &= sweepPassed;
        if (!sweepPassed)
            return false;
    }

    return allPassed;
}

template <Operator op>
static bool
RunPerfBasicOp(int testBase,
               BasicCorrectnessMode mode,
               int timeoutInSec,
               bool &interactiveMode,
               const CommandLineOptions &options,
               const HpShark::TestParams &baseTestParams)
{
    if (!IsRunPerfBasicOpMode(mode)) {
        return false;
    }

    const int numIters =
        ResolveIntOption(options.m_NumIters, "NumIters? Default 5", 5, timeoutInSec, interactiveMode);
    const int internalTestLoopCount = ResolveIntOption(options.m_CudaIterations,
                                                       "CUDA iteration count? Default 1000",
                                                       1000,
                                                       timeoutInSec,
                                                       interactiveMode);
    const int numBlocks = ResolveIntOption(
        options.m_NumBlocks, "NumBlocks? Default 65, 0 for auto", 65, timeoutInSec, interactiveMode);
    const int numThreads = ResolveIntOption(
        options.m_NumThreads, "NumThreads? Default 256, 0 for auto", 256, timeoutInSec, interactiveMode);
    if (numIters <= 0 || numIters > (INT_MAX - 20000) / 45 || internalTestLoopCount < 0 ||
        (mode == BasicCorrectnessMode::PerfSingleRef && internalTestLoopCount == 0) || numBlocks < 0 ||
        numThreads < 0 || numThreads > 1024 || numThreads % 32 != 0 ||
        (numBlocks > 0 && (numThreads == 0 || numBlocks > INT_MAX / numThreads))) {
        std::cerr
            << "Invalid iteration count or CUDA launch dimensions. Use 0 blocks for automatic launch.\n";
        return false;
    }
    const HpShark::LaunchParams launchParams{numBlocks, numThreads};

    const int mpirThreading = ResolveIntOption(options.m_MpirThreading,
                                               "MPIR threading? -1=off(default), 0=MT, 1=ST:",
                                               -1,
                                               timeoutInSec,
                                               interactiveMode);
    HpShark::TestParams testParams = baseTestParams;
    if (!ApplyMpirThreadingOption(mpirThreading, testParams.m_MpirThreading))
        return false;

    auto res = TestBinaryOperatorPerf<op>(
        launchParams, testBase, numIters, internalTestLoopCount, mode, testParams);
    if (!ContinueAfterFailure(res))
        return false;

    return res;
}

// -----------------------------------------------------------------------------
// main
// -----------------------------------------------------------------------------
int
RunApplication(int argc, char **argv)
{
    const CommandLineParseResult commandLine = ParseCommandLine(argc, argv);
    if (commandLine.m_ShowHelp) {
        std::cout << CommandLineUsage();
        return 0;
    }
    if (!commandLine.m_Error.empty()) {
        std::cerr << commandLine.m_Error << "\n\n" << CommandLineUsage();
        return 1;
    }

    const CommandLineOptions &options = commandLine.m_Options;
    waitForKey = !IsCommandLineSupplied(options.m_Mode);
    FractalShark::Platform::RegisterHeapCleanup();

    constexpr int kTimeoutInSec = 3;
    bool interactiveMode = false; // becomes true after any user input, making later prompts wait forever

    // Mode prompt: keep default consistent with the enum value
    const int defaultModeInt = static_cast<int>(BasicCorrectnessMode::PerfSingleView5);
    std::ostringstream modePrompt;

    modePrompt << "Mode? Default=" << defaultModeInt << "\n";
    for (const auto &entry : Modes) {
        if (entry.kind != ModeKind::Exit)
            modePrompt << static_cast<int>(entry.mode) << "=" << entry.label << "\n";
    }
    modePrompt << "anything else=Exit\nEnter choice:";

    const int rawMode = ResolveIntOption(
        options.m_Mode, modePrompt.str(), defaultModeInt, kTimeoutInSec, interactiveMode);

    const auto mode = DescribeMode(static_cast<BasicCorrectnessMode>(rawMode)).mode;
    if (mode == BasicCorrectnessMode::Error && IsCommandLineSupplied(options.m_Mode)) {
        std::cerr << "Invalid command-line mode " << rawMode << " (valid range: 1..12).\n";
        return 1;
    }
    if (mode != BasicCorrectnessMode::Error && !ValidateCommandLineApplicability(options, mode)) {
        return 1;
    }

    std::cout << "Selected mode: " << static_cast<int>(mode) << " (" << DescribeMode(mode).label
              << ")\n";

    HpShark::TestParams testParams;
    if (mode != BasicCorrectnessMode::Error) {
        bool verbose = false;
        if (!ResolveBooleanOption(options.m_Verbose,
                                  "Verbose? Default=0 (0=No, 1=Yes):",
                                  false,
                                  kTimeoutInSec,
                                  interactiveMode,
                                  verbose)) {
            return 1;
        }
        testParams.m_VerboseMode =
            verbose ? HpShark::TestParams::VerboseMode::Debug : HpShark::TestParams::VerboseMode::None;

        if (!ResolveBooleanOption(options.m_TestReference,
                                  "Full host reference implementation? Default=0 (0=No, 1=Yes):",
                                  false,
                                  kTimeoutInSec,
                                  interactiveMode,
                                  testParams.m_TestReferenceImpl)) {
            return 1;
        }

        if (IsCorrectnessMode(mode) &&
            !ResolveBooleanOption(options.m_Infinite,
                                  "Repeat correctness tests? Default=1 (0=No, 1=Yes):",
                                  true,
                                  kTimeoutInSec,
                                  interactiveMode,
                                  testParams.m_TestInfiniteCorrectness)) {
            return 1;
        }
    }

    bool runSucceeded = true;

    // Explicit dispatch (don’t “call both and early-out”)
    switch (mode) {
        case BasicCorrectnessMode::Correctness_P1:
        case BasicCorrectnessMode::Correctness_P1_to_P5:
            runSucceeded = RunCorrectnessTest(mode, testParams);
            break;

        case BasicCorrectnessMode::CorrectnessFeatureFinder: {
            bool allPassed = true;
            do {
                if (!CorrectnessTests<SharkParamsFeatureFinder1>(testParams, allPassed)) {
                    runSucceeded = false;
                    break;
                }
            } while (testParams.m_TestInfiniteCorrectness);
            runSucceeded &= allPassed;
            break;
        }

        case BasicCorrectnessMode::PerfSweep:
        case BasicCorrectnessMode::PerfSingleView30:
        case BasicCorrectnessMode::PerfSingleView32:
        case BasicCorrectnessMode::PerfSingleView5:
        case BasicCorrectnessMode::PerfSingleFeatureFinderView5:
        case BasicCorrectnessMode::PerfSingleFeatureFinderView30:
        case BasicCorrectnessMode::PerfSingleFeatureFinderView32:
        case BasicCorrectnessMode::PerfSingleViewAny:
            runSucceeded = RunPerfModes<Operator::ReferenceOrbit2>(
                mode, kTimeoutInSec, interactiveMode, options, testParams);
            break;
        case BasicCorrectnessMode::PerfSingleRef:
            runSucceeded = RunPerfBasicOp<Operator::ReferenceOrbit2>(
                TestIds::kFullPerf, mode, kTimeoutInSec, interactiveMode, options, testParams);
            break;

        default:
            break;
    }

    return runSucceeded ? 0 : 1;
}

} // namespace HpShark::Tests

// OS process entry point.
int
main(int argc, char **argv)
{
    return HpShark::Tests::RunApplication(argc, argv);
}
