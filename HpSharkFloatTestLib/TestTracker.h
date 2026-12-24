#pragma once

#include "TestParams.h"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace HpShark {
struct LaunchParams;
} // namespace HpShark

namespace HpShark::Tests {

class TestTracker {
public:
    enum class VariantStatus : uint8_t { NotRun, Passed, Failed };

    struct VariantResult {
        VariantStatus status = VariantStatus::NotRun;
        std::string relativeError;
        std::string acceptableError;
    };

    struct PerTest {
        PerTest();

        // Per-variant results for this test index
        std::map<std::string, VariantResult> Variants;

        uint64_t TestMs = 0;

        // Launch config (optional, but useful for reporting)
        int NumBlocks = 0;
        int ThreadsPerBlock = 0;

        // Explicit "ran" bit; avoids inferring from map emptiness / launch params
        bool RanAnyVariant = false;
    };

    explicit TestTracker(const HpShark::TestParams &testParams);

    bool CheckAllTestsPassed() const;

    const HpShark::TestParams &GetTestParams() const;

    void AddTime(size_t testIndex, uint64_t ms);

    void MarkSuccess(const HpShark::LaunchParams *launchParams,
                     size_t testIndex,
                     const std::string &description);

    void MarkFailed(const HpShark::LaunchParams *launchParams,
                    size_t testIndex,
                    const std::string &description,
                    const std::string &relativeError,
                    const std::string &acceptableError);

private:
    std::map<size_t, PerTest> m_Tests;
    HpShark::TestParams m_TestParams;
};

} // namespace HpShark::Tests
