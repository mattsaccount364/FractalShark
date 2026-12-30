#include "DbgHeap.h"
#include "TestParams.h"

// #include <cuda_runtime.h>

#include "BenchmarkTimer.h"
#include "HpSharkFloat.h"
#include "TestTracker.h"

#include "Arithmetic.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include <assert.h>

// Function to convert uint64_t array to mpf_t
// pow2Exponent is the exponent in base 2
namespace HpShark::Tests {

void
Uint64ToMpf(
    const uint64_t *array, size_t numElts, int32_t pow64Exponent, mpf_t &mpf_val, bool isNegative)
{
    const size_t spaceAvailable = mpf_val[0]._mp_prec + 1;
    const auto entriesToCopy = std::min(numElts, spaceAvailable);

    // Copy the data into mpf_value[0]._mp_d
    for (size_t i = 0; i < entriesToCopy; ++i) {
        mpf_val[0]._mp_d[i] = array[i];
    }

    // Set the exponent
    mpf_val[0]._mp_exp = pow64Exponent;

    // Set the size accoring to the number of entries copied
    mpf_val[0]._mp_size = static_cast<int>(entriesToCopy);

    if (isNegative) {
        mpf_val[0]._mp_size = -mpf_val[0]._mp_size;
    }
}

template <class SharkFloatParams>
void
TestConvertNumber(TestTracker &Tests, int testNum, mpf_t mpf_x)
{
    // ---------------- Lambdas ----------------
    auto mpf_init_prec = [&](mpf_t &v) {
        mpf_init2(v, HpSharkFloat<SharkFloatParams>::DefaultMpirBits);
    };

    // set v = 2^k  (k can be negative)
    auto set_two_pow = [&](mpf_t v, long k) {
        mpf_set_ui(v, 1);
        if (k >= 0)
            mpf_mul_2exp(v, v, static_cast<unsigned long>(k));
        else
            mpf_div_2exp(v, v, static_cast<unsigned long>(-k));
    };

    auto compare_within_eps =
        [&](const mpf_t a, const mpf_t b, const mpf_t eps, const char *label) -> bool {
        mpf_t diff, adiff;
        mpf_init_prec(diff);
        mpf_init_prec(adiff);
        mpf_sub(diff, a, b);
        mpf_abs(adiff, diff);

        const bool ok = (mpf_cmp(adiff, eps) <= 0);

        if (Tests.GetTestParams().IsVerbose()) {
            std::cout << "\n[" << label << "] |delta| = "
                      << MpfToString<SharkFloatParams>(adiff,
                                                       HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                      << "  <=?  eps = "
                      << MpfToString<SharkFloatParams>(eps,
                                                       HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                      << (ok ? "  [OK]\n" : "  [FAIL]\n");
        }

        mpf_clear(adiff);
        mpf_clear(diff);
        return ok;
    };

    // ---------------- Build HpSharkFloat from mpf ----------------
    auto x_num = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    x_num->MpfToHpGpu(mpf_x, InjectNoiseInLowOrder::Disable);

    if (Tests.GetTestParams().IsVerbose()) {
        std::cout << "\nHighPrecisionNumber representations:\n";
        std::cout << "  X: " << x_num->ToString() << "\n";
        std::cout << "  X hex(base16 digits, exponent): " << x_num->ToHexString() << "\n";
    }

    long e2 = 0;
    if (mpf_sgn(mpf_x) != 0) {
        (void)mpf_get_d_2exp(&e2, mpf_x); // |x| ≈ m * 2^e2, m in [0.5, 1)
    } else {
        // For zero, fall back to a small absolute epsilon based on precision
        e2 = 0; // we'll still build eps from p below
    }

    // ---------------- Convert HpSharkFloat back to mpf (full path) ----------------
    mpf_t mpf_x_gpu;
    mpf_init_prec(mpf_x_gpu);
    x_num->HpGpuToMpf(mpf_x_gpu);

    // ---------------- HDR round-trips ----------------
    const auto hdrFloat = x_num->template ToHDRFloat<float>();
    const auto hdrDouble = x_num->template ToHDRFloat<double>();

    auto from_hdr_f_ptr = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto from_hdr_d_ptr = std::make_unique<HpSharkFloat<SharkFloatParams>>();

    auto &from_hdr_f = *from_hdr_f_ptr;
    auto &from_hdr_d = *from_hdr_d_ptr;
    from_hdr_f.FromHDRFloat(hdrFloat);
    from_hdr_d.FromHDRFloat(hdrDouble);

    mpf_t mpf_x_hdrf;
    mpf_init_prec(mpf_x_hdrf);
    mpf_t mpf_x_hdrd;
    mpf_init_prec(mpf_x_hdrd);
    from_hdr_f.HpGpuToMpf(mpf_x_hdrf);
    from_hdr_d.HpGpuToMpf(mpf_x_hdrd);

    if (Tests.GetTestParams().IsVerbose()) {
        std::cout << "\nHDRFloat representations:\n";
        std::cout << "  FractalShark::HDRFloat<float>  : " << hdrFloat.template ToString<false>()
                  << "\n";
        std::cout << "  FractalShark::HDRFloat<double> : " << hdrDouble.template ToString<false>()
                  << "\n";

        std::cout << "\nRound-trip via HDR -> HpSharkFloat -> mpf:\n";
        std::cout << "  from HDR<float>  : "
                  << MpfToString<SharkFloatParams>(mpf_x_hdrf,
                                                   HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                  << "\n";
        std::cout << "  from HDR<double> : "
                  << MpfToString<SharkFloatParams>(mpf_x_hdrd,
                                                   HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                  << "\n";
    }

    // ---------------- Epsilons based on magnitude (ULP-scaled) ----------------
    constexpr long P_full =
        static_cast<long>(HpSharkFloat<SharkFloatParams>::DefaultMpirBits - 1); // working precision
    constexpr long P_f = 23;                                                    // float fraction bits
    constexpr long P_d = 52;                                                    // double fraction bits

    mpf_t eps_full;
    mpf_init_prec(eps_full);
    mpf_t eps_hdrf;
    mpf_init_prec(eps_hdrf);
    mpf_t eps_hdrd;
    mpf_init_prec(eps_hdrd);

    // Use ~1 ULP for each path. For stricter 0.5 ULP, subtract 1 from the exponent below.
    set_two_pow(eps_full, e2 - P_full);
    set_two_pow(eps_hdrf, e2 - P_f);
    set_two_pow(eps_hdrd, e2 - P_d);

    if (Tests.GetTestParams().IsVerbose()) {
        std::cout << "\nEpsilons (ULP-scaled at |x|):\n";
        std::cout << "  e2(|x|)   : " << e2 << "\n";
        std::cout << "  eps_full  : "
                  << MpfToString<SharkFloatParams>(eps_full,
                                                   HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                  << "  (~1 ULP @ " << P_full << " bits)\n";
        std::cout << "  eps_hdrf  : "
                  << MpfToString<SharkFloatParams>(eps_hdrf,
                                                   HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                  << "  (~1 ULP @ float)\n";
        std::cout << "  eps_hdrd  : "
                  << MpfToString<SharkFloatParams>(eps_hdrd,
                                                   HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                  << "  (~1 ULP @ double)\n";
    }

    // ---------------- Three independent absolute-error checks ----------------
    const bool ok_full = compare_within_eps(mpf_x, mpf_x_gpu, eps_full, "conversion/full");
    const bool ok_hdr_f = compare_within_eps(mpf_x, mpf_x_hdrf, eps_hdrf, "conversion/hdr_float");
    const bool ok_hdr_d = compare_within_eps(mpf_x, mpf_x_hdrd, eps_hdrd, "conversion/hdr_double");

    // ---------------- Mark results ----------------
    if (!ok_full) {
        Tests.MarkFailed(
            nullptr,
            testNum,
            "conversion/full",
            "abs error exceeded eps",
            MpfToString<SharkFloatParams>(eps_full, HpSharkFloat<SharkFloatParams>::DefaultPrecBits));
        assert(false);
    } else {
        Tests.MarkSuccess(nullptr, testNum, "conversion/full");
    }

    if (!ok_hdr_f) {
        Tests.MarkFailed(
            nullptr,
            testNum,
            "conversion/hdr_float",
            "abs error exceeded eps",
            MpfToString<SharkFloatParams>(eps_hdrf, HpSharkFloat<SharkFloatParams>::DefaultPrecBits));
        assert(false);
    } else {
        Tests.MarkSuccess(nullptr, testNum, "conversion/hdr_float");
    }

    if (!ok_hdr_d) {
        Tests.MarkFailed(
            nullptr,
            testNum,
            "conversion/hdr_double",
            "abs error exceeded eps",
            MpfToString<SharkFloatParams>(eps_hdrd, HpSharkFloat<SharkFloatParams>::DefaultPrecBits));
        assert(false);
    } else {
        Tests.MarkSuccess(nullptr, testNum, "conversion/hdr_double");
    }

    // Now we'll convert the number to a hex string and back
    {
        std::string hexStr = FractalShark::MpfToHex64StringInvertable(mpf_x);

        if (Tests.GetTestParams().IsVerbose()) {
            std::cout << "\nHex string conversion:\n";
            std::cout << "  Hex string(base16 limbs, counts/exponent): " << hexStr << "\n";
        }

        mpf_t outX;
        FractalShark::Hex64StringToMpf_Exact(hexStr, outX);

        if (Tests.GetTestParams().IsVerbose()) {
            std::cout << "  RoundTripX hex(base16 limbs, counts/exponent): "
                      << FractalShark::MpfToHex64StringInvertable(outX) << "\n";
        }

        const bool ok_hex = compare_within_eps(mpf_x, outX, eps_full, "conversion/full");
        mpf_clear(outX);
        if (!ok_hex) {
            Tests.MarkFailed(nullptr,
                             testNum,
                             "conversion/hex_string_roundtrip",
                             "abs error exceeded eps",
                             MpfToString<SharkFloatParams>(
                                 eps_full, HpSharkFloat<SharkFloatParams>::DefaultPrecBits));
            assert(false);
        } else {
            Tests.MarkSuccess(nullptr, testNum, "conversion/hex_string_roundtrip");
        }
    }

    // Now normalize the number and verify it's the same
    {
        mpf_t mpf_x_normalized;
        mpf_init_prec(mpf_x_normalized);
        mpf_set(mpf_x_normalized, mpf_x);
        FractalShark::MpfNormalize(mpf_x_normalized);

        const bool ok_normalize =
            compare_within_eps(mpf_x, mpf_x_normalized, eps_full, "conversion/normalize");

        if (Tests.GetTestParams().IsVerbose()) {
            std::cout << "Original X hex(base16 limbs, counts/exponent): "
                      << FractalShark::MpfToHex64StringInvertable(mpf_x) << "\n";
            std::cout << "Normalized X hex(base16 limbs, counts/exponent): "
                      << FractalShark::MpfToHex64StringInvertable(mpf_x_normalized) << "\n";
            std::cout << "Normalized str: "
                      << MpfToString<SharkFloatParams>(mpf_x_normalized,
                                                       HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                      << "\n";
        }

        if (!ok_normalize) {
            Tests.MarkFailed(nullptr,
                             testNum,
                             "conversion/normalize",
                             "abs error exceeded eps",
                             MpfToString<SharkFloatParams>(
                                 eps_full, HpSharkFloat<SharkFloatParams>::DefaultPrecBits));
            assert(false);
        } else {
            Tests.MarkSuccess(nullptr, testNum, "conversion/normalize");
        }

        mpf_clear(mpf_x_normalized);
    }

    // ---------------- Cleanup ----------------
    mpf_clear(eps_hdrd);
    mpf_clear(eps_hdrf);
    mpf_clear(eps_full);
    mpf_clear(mpf_x_hdrd);
    mpf_clear(mpf_x_hdrf);
    mpf_clear(mpf_x_gpu);
}

template <class SharkFloatParams>
void
TestConvertNumber(TestTracker &Tests, int testNum, const char *numberStr)
{
    mpf_set_default_prec(HpSharkFloat<SharkFloatParams>::DefaultMpirBits);

    if (Tests.GetTestParams().IsVerbose()) {
        std::cout << "\n\n=== Test " << testNum
                  << ": Convert number string to HpSharkFloat and back ===\n";
    }

    // ---------------- Parse input ----------------
    mpf_t mpf_x;
    mpf_init2(mpf_x, HpSharkFloat<SharkFloatParams>::DefaultMpirBits);
    if (mpf_set_str(mpf_x, numberStr, 10) == -1) {
        std::cout << "Error setting mpf_x from input string\n";
    }

    if (Tests.GetTestParams().IsVerbose()) {
        std::cout << "Original input values:\n";
        std::cout << "  numberStr: " << numberStr << "\n";
        std::cout << "  X (mpf): "
                  << MpfToString<SharkFloatParams>(mpf_x,
                                                   HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                  << "\n";
        std::cout << "  X hex(base16 limbs, exponent): " << FractalShark::MpfToHex32String(mpf_x)
                  << "\n";
    }

    // ---------------- Test conversion ----------------
    TestConvertNumber<SharkFloatParams>(Tests, testNum, mpf_x);

    mpf_clear(mpf_x);
}

template <class SharkFloatParams>
void
TestConvertNumber(
    TestTracker &Tests, int testNum, std::vector<uint64_t> limbs, int32_t exponent, bool isNegative)
{
    mpf_set_default_prec(HpSharkFloat<SharkFloatParams>::DefaultMpirBits);

    if (Tests.GetTestParams().IsVerbose()) {
        std::cout << "\n\n=== Test " << testNum
                  << ": Convert number string to HpSharkFloat and back ===\n";
    }

    // ---------------- Parse input ----------------
    mpf_t mpf_x;
    mpf_init2(mpf_x, HpSharkFloat<SharkFloatParams>::DefaultMpirBits);
    Uint64ToMpf(limbs.data(), limbs.size(), exponent, mpf_x, isNegative);

    if (Tests.GetTestParams().IsVerbose()) {
        std::cout << "Original input values:\n";
        std::cout << "  numberStr: " << UintArrayToHexString(limbs.data(), limbs.size())
                  << " * 2^exponent " << exponent << (isNegative ? " (negative)" : " (positive)")
                  << "\n";
        std::cout << "  X (mpf): "
                  << MpfToString<SharkFloatParams>(mpf_x,
                                                   HpSharkFloat<SharkFloatParams>::DefaultPrecBits)
                  << "\n";
        std::cout << "  X hex(base16 limbs, exponent): " << FractalShark::MpfToHex32String(mpf_x)
                  << "\n";
    }

    // ---------------- Test conversion ----------------
    TestConvertNumber<SharkFloatParams>(Tests, testNum, mpf_x);

    mpf_clear(mpf_x);
}

template <class SharkFloatParams>
bool
TestConversion(int testBase, const HpShark::TestParams &testParams)
{
    TestTracker Tests(testParams);

    const auto set1 = testBase + 10;
    TestConvertNumber<SharkFloatParams>(Tests, set1 + 1, "0.0");
    TestConvertNumber<SharkFloatParams>(Tests, set1 + 2, "1.0");
    TestConvertNumber<SharkFloatParams>(Tests, set1 + 3, "2.0");
    TestConvertNumber<SharkFloatParams>(Tests, set1 + 4, "3.0");

    const auto set2 = testBase + 20;
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 1, "0.1");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 2, "0.2");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 3, "0.3");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 4, "0.4");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 5, "0.5");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 6, "0.6");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 7, "0.7");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 8, "0.8");
    TestConvertNumber<SharkFloatParams>(Tests, set2 + 9, "0.9");

    const auto set3 = testBase + 30;
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 1, "1e-50");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 2, "1e-100");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 3, "1e-150");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 4, "1e-500");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 5, "1e-1000");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 6, "-1e-50");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 7, "-1e-100");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 8, "-1e-150");
    TestConvertNumber<SharkFloatParams>(Tests, set3 + 9, "-1e-500");

    const auto set4 = testBase + 40;
    TestConvertNumber<SharkFloatParams>(Tests, set4 + 1, "-1");
    TestConvertNumber<SharkFloatParams>(Tests, set4 + 2, "-2");
    TestConvertNumber<SharkFloatParams>(Tests, set4 + 3, "-3");
    TestConvertNumber<SharkFloatParams>(Tests, set4 + 4, "-4");

    const auto set5 = testBase + 50;
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 1, "-0.1");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 2, "-0.2");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 3, "-0.3");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 4, "-0.4");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 5, "-0.5");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 6, "-0.6");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 7, "-0.7");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 8, "-0.8");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 9, "-0.9");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 10, "1.999999999");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 11, "1.99999999999999999999999999999");
    TestConvertNumber<SharkFloatParams>(
        Tests, set5 + 12, "1.9999999999999999999999999999999999999999999999");

    TestConvertNumber<SharkFloatParams>(Tests, set5 + 13, "0.00000000000000000000000000000000000001");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 14, "0.000000000000000000000000000000000000001");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 15, "0.0000000000000000000000000000000000000001");
    TestConvertNumber<SharkFloatParams>(Tests, set5 + 16, "0.00000000000000000000000000000000000000001");
    TestConvertNumber<SharkFloatParams>(
        Tests, set5 + 17, "-0.000000000000000000000000000000000000000000000000000000002");
    TestConvertNumber<SharkFloatParams>(Tests,
                                        set5 + 18,
                                        "0."
                                        "000000000000000000000000000000000000000000000000000000000000000"
                                        "000000000000000200000000000000000");
    TestConvertNumber<SharkFloatParams>(
        Tests, set5 + 19, "-0.000000000000000000000000000000000000000000000000000000000000000002e100");
    TestConvertNumber<SharkFloatParams>(
        Tests, set5 + 20, "-0.000000000000000000000000000000000000000000000000000000000000000002e-100");

    if constexpr (SharkFloatParams::GlobalNumUint32 == 8) {
        const auto set6 = testBase + 90;
        constexpr auto testExp = 5;
        constexpr auto testNeg = false;
        std::vector<uint64_t> limbs = {0, 0, 1, 0, 0, 0, 0};
        TestConvertNumber<SharkFloatParams>(Tests, set6 + 21, limbs, testExp, testNeg);
    }

    const auto set7 = testBase + 100;
    TestConvertNumber<SharkFloatParams>(Tests, set7 + 1, "4294967297");
    TestConvertNumber<SharkFloatParams>(Tests, set7 + 2, "18446744073709551617");
    TestConvertNumber<SharkFloatParams>(Tests, set7 + 3, "55340232221128654849"); // 2^65 + 2^64 + 1
    TestConvertNumber<SharkFloatParams>(Tests, set7 + 4, "-4294967297");
    TestConvertNumber<SharkFloatParams>(Tests, set7 + 5, "-18446744073709551617");
    TestConvertNumber<SharkFloatParams>(Tests, set7 + 6, "-55340232221128654849");
    TestConvertNumber<SharkFloatParams>(Tests, set7 + 7, "18446744073709551615");

    const auto set8 = testBase + 110;
    TestConvertNumber<SharkFloatParams>(
        Tests, set8 + 1, "4294967297.0000152587890625"); // 2^32 + 1 + 1/2^16
    TestConvertNumber<SharkFloatParams>(Tests, set8 + 2, "18446744073709551617.0000152587890625");
    TestConvertNumber<SharkFloatParams>(Tests, set8 + 3, "55340232221128654849.0000152587890625");

    return Tests.CheckAllTestsPassed();
}

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template bool TestConversion<SharkFloatParams>(int testBase, const HpShark::TestParams &testParams);

ExplicitInstantiateAll();
ExplicitlyInstantiate(SharkParamsFeatureFinder1);
ExplicitlyInstantiate(SharkParamsFeatureFinder7);
ExplicitlyInstantiate(SharkParamsFeatureFinder9);

} // namespace HpShark::Tests
