#include "TestFramework.h"

#include <stdexcept>

namespace FractalShark::Tests {

TEST(TestFramework_WildcardsMatchFullNames)
{
    ASSERT_TRUE(TestFramework::Matches("LA*", "LAEvaluation_ZeroBudget"));
    ASSERT_TRUE(TestFramework::Matches("*Zero?udget", "LAEvaluation_ZeroBudget"));
    ASSERT_TRUE(TestFramework::Matches("a**?c*", "abccc"));
    ASSERT_TRUE(TestFramework::Matches("*", ""));
    ASSERT_TRUE(TestFramework::Matches("Exact", "Exact"));
    ASSERT_FALSE(TestFramework::Matches("Exact", "ExactSuffix"));
    ASSERT_FALSE(TestFramework::Matches("LA*", "OtherLA"));
    ASSERT_FALSE(TestFramework::Matches("la*", "LAEvaluation"));
    ASSERT_FALSE(TestFramework::Matches("?", ""));
    ASSERT_FALSE(TestFramework::Matches("*abc", "ab"));
}

TEST(TestFramework_ArgumentParsingAndExclusionPrecedence)
{
    const char *arguments[] = {
        "tests", "--filter", "LA*", "--filter=HDR*", "--exclude=LA_Slow", "--list-tests", "--fail-fast"};
    TestFramework::RunOptions options;
    std::string error;
    ASSERT_TRUE(TestFramework::ParseArguments(7, arguments, options, error));
    ASSERT_TRUE(options.ListTests);
    ASSERT_TRUE(options.FailFast);
    ASSERT_TRUE(TestFramework::IsSelected("LA_Fast", options));
    ASSERT_TRUE(TestFramework::IsSelected("HDR_Fast", options));
    ASSERT_FALSE(TestFramework::IsSelected("LA_Slow", options));
    ASSERT_FALSE(TestFramework::IsSelected("Other", options));
    const char *invalid[] = {"tests", "--filter", "--list-tests"};
    ASSERT_FALSE(TestFramework::ParseArguments(3, invalid, options, error));
    const char *empty[] = {"tests", "--exclude="};
    ASSERT_FALSE(TestFramework::ParseArguments(2, empty, options, error));
    const char *unknown[] = {"tests", "--unknown"};
    ASSERT_FALSE(TestFramework::ParseArguments(2, unknown, options, error));
    const char *positional[] = {"tests", "LA*"};
    ASSERT_FALSE(TestFramework::ParseArguments(2, positional, options, error));
    const char *none[] = {"tests"};
    ASSERT_TRUE(TestFramework::ParseArguments(1, none, options, error));
    ASSERT_TRUE(TestFramework::IsSelected("Anything", options));
    const char *help[] = {"tests", "--help"};
    ASSERT_TRUE(TestFramework::ParseArguments(2, help, options, error));
    ASSERT_TRUE(options.Help);
}

TEST(TestFramework_LongCasesRequireAnExplicitSingleName)
{
    int calls = 0;
    const std::vector<TestFramework::TestCase> tests = {
        {"Slow", [&] { ++calls; }, true, {}, false, true},
        {"Other", [&] { ++calls; }, true, {}, false, true}};
    TestFramework::RunOptions options;
    std::ostringstream output, errors;
    options.UseGpu = true;
    for (const char *pattern : {"*", "Slow", "Slo?"}) {
        options.Filters = {pattern};
        ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 0);
        ASSERT_EQ(calls, 0);
    }
    std::string error;
    const char *withoutGpu[] = {"tests", "--run-long=Slow"};
    const char *wildcard[] = {"tests", "--use-gpu", "--run-long=*"};
    const char *twice[] = {"tests", "--use-gpu", "--run-long=Slow", "--run-long=Other"};
    const char *goldens[] = {"tests", "--use-gpu", "--generate-goldens", "--run-long=Slow"};
    const char *mixed[] = {"tests", "--use-gpu", "--filter=*", "--run-long=Slow"};
    ASSERT_FALSE(TestFramework::ParseArguments(2, withoutGpu, options, error));
    ASSERT_FALSE(TestFramework::ParseArguments(3, wildcard, options, error));
    ASSERT_FALSE(TestFramework::ParseArguments(4, twice, options, error));
    ASSERT_FALSE(TestFramework::ParseArguments(4, goldens, options, error));
    ASSERT_FALSE(TestFramework::ParseArguments(4, mixed, options, error));
    const char *explicitName[] = {"tests", "--use-gpu", "--run-long", "Slow"};
    ASSERT_TRUE(TestFramework::ParseArguments(4, explicitName, options, error));
#if defined(_DEBUG) || !defined(NDEBUG)
    ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 2);
    ASSERT_EQ(calls, 0);
#else
    ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 0);
    ASSERT_EQ(calls, 1);
#endif
}

TEST(TestFramework_ListingAndEmptySelectionsNeverExecute)
{
    int calls = 0;
    const std::vector<TestFramework::TestCase> tests = {{"LA_Fast", [&]() { ++calls; }},
                                                        {"Other", [&]() { ++calls; }}};
    TestFramework::RunOptions options;
    options.Filters = {"LA*"};
    options.ListTests = true;
    std::ostringstream output;
    std::ostringstream errors;
    ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 0);
    ASSERT_EQ(output.str(), std::string{"LA_Fast\n"});
    ASSERT_EQ(calls, 0);
    options.Exclusions = {"*"};
    ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 2);
    ASSERT_EQ(calls, 0);
    ASSERT_TRUE(errors.str().find("no tests selected") != std::string::npos);
}

TEST(TestFramework_FailFastAndExceptionBoundaries)
{
    int calls = 0;
    const std::vector<TestFramework::TestCase> tests = {
        {"Pass", [&]() { ++calls; }},
        {"Assert", []() { TestFramework::Fail("fixture", 1, "expected failure"); }},
        {"Exception", []() { throw std::runtime_error("expected exception"); }},
        {"Unknown", []() { throw 42; }},
        {"Last", [&]() { ++calls; }}};
    TestFramework::RunOptions options;
    options.FailFast = true;
    std::ostringstream output;
    std::ostringstream errors;
    ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 1);
    ASSERT_EQ(calls, 1);
    ASSERT_TRUE(output.str().find("2 executed, 1 passed, 1 failed") != std::string::npos);
    ASSERT_TRUE(output.str().find("3 selected but unexecuted") != std::string::npos);
    options.FailFast = false;
    output.str("");
    errors.str("");
    calls = 0;
    ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 1);
    ASSERT_EQ(calls, 2);
    ASSERT_TRUE(output.str().find("5 executed, 2 passed, 3 failed") != std::string::npos);
    ASSERT_TRUE(errors.str().find("expected exception") != std::string::npos);
    ASSERT_TRUE(errors.str().find("Unknown exception") != std::string::npos);
}
TEST(TestFramework_GpuAndDisabledCasesDoNotExecuteByDefault)
{
    int calls = 0;
    const std::vector<TestFramework::TestCase> tests = {
        {"Cpu", [&] { ++calls; }, false, "", false},
        {"CpuGolden", [&] { ++calls; }, false, "", true},
        {"Gpu", [&] { ++calls; }, true, "", true},
        {"Incomplete", [&] { ++calls; }, true, "INCOMPLETE", true}};
    TestFramework::RunOptions options;
    std::ostringstream output, errors;
    // GPU opt-in and golden generation must not bypass the Debug CRC policy.
    // Synthetic callbacks exercise CPU and GPU case accounting without rendering.
    for (const bool useGpu : {false, true}) {
        for (const bool generateGoldens : {false, true}) {
            calls = 0;
            output.str("");
            errors.str("");
            options.UseGpu = useGpu;
            options.GenerateGoldens = generateGoldens;
            ASSERT_EQ(TestFramework::RunTests(tests, options, output, errors), 0);
#if defined(_DEBUG) || !defined(NDEBUG)
            ASSERT_EQ(calls, 1);
            ASSERT_TRUE(output.str().find("2 skipped, 1 disabled") != std::string::npos);
            ASSERT_TRUE(output.str().find("SKIP: CpuGolden - CRC baseline tests run only in Release") !=
                        std::string::npos);
            ASSERT_TRUE(output.str().find("SKIP: Gpu - CRC baseline tests run only in Release") !=
                        std::string::npos);
            ASSERT_TRUE(output.str().find("GENERATED:") == std::string::npos);
#else
            ASSERT_EQ(calls, useGpu ? 3 : 2);
            ASSERT_TRUE(output.str().find(useGpu ? "0 skipped, 1 disabled" : "1 skipped, 1 disabled") !=
                        std::string::npos);
            if (generateGoldens) {
                ASSERT_TRUE(output.str().find("GENERATED: CpuGolden") != std::string::npos);
                ASSERT_EQ(output.str().find("GENERATED: Gpu") != std::string::npos, useGpu);
            } else {
                ASSERT_TRUE(output.str().find("GENERATED:") == std::string::npos);
            }
#endif
            ASSERT_TRUE(errors.str().empty());
            if (generateGoldens) {
                ASSERT_TRUE(output.str().find("GENERATION COMPLETED") != std::string::npos);
            }
        }
    }
}

TEST(TestFramework_RenderOptionsParse)
{
    const char *arguments[] = {"tests", "--use-gpu", "--generate-goldens", "--output-dir", "images"};
    TestFramework::RunOptions options;
    std::string error;
    ASSERT_TRUE(TestFramework::ParseArguments(5, arguments, options, error));
    ASSERT_TRUE(options.UseGpu);
    ASSERT_TRUE(options.GenerateGoldens);
    ASSERT_EQ(options.OutputDirectory, std::string{"images"});
    const char *invalid[] = {"tests", "--output-dir="};
    ASSERT_FALSE(TestFramework::ParseArguments(2, invalid, options, error));
}

} // namespace FractalShark::Tests
