#include "HDRFloat.h"
#include "HighPrecision.h"
#include "TestFramework.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

// Alias for convenience
namespace FractalShark::Tests {

using HDRd = HDRFloat<double>;
using HDRf = HDRFloat<float>;
using HRReal = Imagina::HRReal; // HDRFloat<double, HDROrder::Left, int64_t>

namespace {

uint32_t
FloatBits(float value)
{
    return std::bit_cast<uint32_t>(value);
}

uint64_t
DoubleBits(double value)
{
    return std::bit_cast<uint64_t>(value);
}

void
AssertHdrFloatBits(const HDRf &value, int32_t exponent, uint32_t mantissaBits)
{
    ASSERT_EQ(value.getExp(), exponent);
    ASSERT_EQ(FloatBits(value.getMantissa()), mantissaBits);
}

void
AssertHdrDoubleBits(const HDRd &value, int32_t exponent, uint64_t mantissaBits)
{
    ASSERT_EQ(value.getExp(), exponent);
    ASSERT_EQ(DoubleBits(value.getMantissa()), mantissaBits);
}

} // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

TEST(HDR_DefaultConstruction)
{
    HDRd x;
    ASSERT_NEAR(x.getMantissa(), 0.0, 1e-15);
    ASSERT_EQ(x.getExp(), HDRd::MIN_BIG_EXPONENT());
}

TEST(HDR_FromMantissaOnly)
{
    // Constructing from a scalar auto-reduces.
    // 8.0 = 1.0 × 2^3 → mantissa ∈ [1,2), exp adjusted by +3
    HDRd x(8.0);
    ASSERT_NEAR(x.getMantissa(), 1.0, 1e-15);
    ASSERT_EQ(x.getExp(), 3);
}

TEST(HDR_FromDouble)
{
    HDRd x(1.5);
    // 1.5 is already in [1,2) → mantissa=1.5, exp=0
    ASSERT_NEAR(x.getMantissa(), 1.5, 1e-15);
    ASSERT_EQ(x.getExp(), 0);
}

TEST(HDR_FromFloat)
{
    HDRf x(4.0f);
    // 4.0 = 1.0 × 2^2 → mantissa=1.0, exp=2
    ASSERT_NEAR(x.getMantissa(), 1.0f, 1e-6f);
    ASSERT_EQ(x.getExp(), 2);
}

TEST(HDR_FromInt)
{
    HDRd x(16);
    // 16 = 1.0 × 2^4
    ASSERT_NEAR(x.getMantissa(), 1.0, 1e-10);
    ASSERT_EQ(x.getExp(), 4);
}

TEST(HDR_FromExponentAndMantissa)
{
    // Direct (exp, mantissa) constructor: no normalization
    HDRd x(10, 3.14);
    ASSERT_NEAR(x.getMantissa(), 3.14, 1e-15);
    ASSERT_EQ(x.getExp(), 10);
}

TEST(HDR_ZeroScalar)
{
    // HDRd(0.0) selects the HDRFloat(T mant) constructor (non-template, exact match),
    // which sets exp=0 and calls HdrReduce (no-op for zero mantissa).
    // The scalar template constructor HDRFloat(const U number) would set MIN_BIG_EXPONENT,
    // but it's a worse overload match when U==T.
    HDRd x(0.0);
    ASSERT_NEAR(x.getMantissa(), 0.0, 1e-15);
    ASSERT_EQ(x.getExp(), 0);

    // Default constructor DOES use MIN_BIG_EXPONENT
    HDRd def;
    ASSERT_EQ(def.getExp(), HDRd::MIN_BIG_EXPONENT());

    // Scalar constructor from int uses MIN_BIG_EXPONENT for zero
    HDRd fromInt(0);
    ASSERT_EQ(fromInt.getExp(), HDRd::MIN_BIG_EXPONENT());
}

TEST(HDR_CrossOrderCopy)
{
    using HDRdR = HDRFloat<double, HDROrder::Right>;
    HDRd left(1.5);
    HDRdR right(left);
    ASSERT_NEAR(right.getMantissa(), left.getMantissa(), 1e-15);
    ASSERT_EQ(right.getExp(), left.getExp());
}

TEST(HDR_FromHighPrecision)
{
    HighPrecision hp(256.0);
    HDRd x(hp);
    // The mpf_t constructor uses GMP's mantissa convention [0.5, 1.0),
    // so the (mantissa, exp) decomposition differs from the double constructor.
    // Verify the numeric value is correct regardless.
    ASSERT_NEAR(static_cast<double>(x), 256.0, 1e-10);
}

// ---------------------------------------------------------------------------
// Reduce / Normalization
// ---------------------------------------------------------------------------

TEST(HDR_Reduce_AlreadyNormalized)
{
    HDRd x(10, 1.5); // mantissa in [1,2), already normalized
    auto origExp = x.getExp();
    x.Reduce();
    ASSERT_NEAR(x.getMantissa(), 1.5, 1e-15);
    ASSERT_EQ(x.getExp(), origExp); // exp unchanged
}

TEST(HDR_Reduce_Denormalized)
{
    HDRd x(0, 8.0); // 8.0 = 1.0 × 2^3 → after Reduce: mantissa=1.0, exp=3
    x.Reduce();
    ASSERT_NEAR(x.getMantissa(), 1.0, 1e-15);
    ASSERT_EQ(x.getExp(), 3);
}

TEST(HDR_Reduce_Zero)
{
    HDRd x(42, 0.0); // Zero mantissa: Reduce is a no-op
    x.Reduce();
    ASSERT_NEAR(x.getMantissa(), 0.0, 1e-15);
    ASSERT_EQ(x.getExp(), 42); // exp unchanged
}

TEST(HDR_Reduce_GetExpAmt)
{
    HDRd x(5, 16.0); // 16.0 = 1.0 × 2^4
    int32_t extracted = 0;
    x.Reduce<true>(&extracted);
    ASSERT_EQ(extracted, 4);
    ASSERT_NEAR(x.getMantissa(), 1.0, 1e-15);
    ASSERT_EQ(x.getExp(), 9); // 5 + 4
}

TEST(HDR_Reduce_Idempotent)
{
    HDRd x(100.0);
    HDRd after1 = x;
    after1.Reduce();
    HDRd after2 = after1;
    after2.Reduce();
    ASSERT_NEAR(after1.getMantissa(), after2.getMantissa(), 1e-15);
    ASSERT_EQ(after1.getExp(), after2.getExp());
}

TEST(HDR_Reduce_SmallValue)
{
    // A very small double: 2^-100
    double small = std::ldexp(1.0, -100);
    HDRd x(small);
    // After construction (which calls Reduce): mantissa should be ~1.0, exp ~ -100
    ASSERT_NEAR(x.getMantissa(), 1.0, 1e-10);
    ASSERT_EQ(x.getExp(), -100);
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

TEST(HDR_Addition)
{
    HDRd a(1.0); // 1.0 × 2^0
    HDRd b(1.0); // 1.0 × 2^0
    HDRd c = a + b;
    // 1+1 = 2 = 1.0 × 2^1
    double result = static_cast<double>(c);
    ASSERT_NEAR(result, 2.0, 1e-10);
}

TEST(HDR_Subtraction)
{
    HDRd a(3.0);
    HDRd b(1.0);
    HDRd c = a - b;
    double result = static_cast<double>(c);
    ASSERT_NEAR(result, 2.0, 1e-10);
}

TEST(HDR_Multiplication)
{
    HDRd a(3.0);
    HDRd b(4.0);
    HDRd c = a * b;
    double result = static_cast<double>(c);
    ASSERT_NEAR(result, 12.0, 1e-10);
}

TEST(HDR_Division)
{
    HDRd a(12.0);
    HDRd b(4.0);
    HDRd c = a / b;
    double result = static_cast<double>(c);
    ASSERT_NEAR(result, 3.0, 1e-10);
}

TEST(HDR_Negation)
{
    HDRd a(5.0);
    HDRd neg = a.negate();
    ASSERT_NEAR(neg.getMantissa(), -a.getMantissa(), 1e-15);
    ASSERT_EQ(neg.getExp(), a.getExp());
    ASSERT_NEAR(static_cast<double>(neg), -5.0, 1e-10);
}

TEST(HDR_Square)
{
    HDRd a(3.0);
    HDRd sq = a.square();
    double result = static_cast<double>(sq);
    ASSERT_NEAR(result, 9.0, 1e-10);
}

TEST(HDR_Multiply2_Divide2)
{
    HDRd a(5.0); // 5.0 = 1.25 × 2^2

    HDRd m2 = a.multiply2();
    ASSERT_NEAR(static_cast<double>(m2), 10.0, 1e-10);
    ASSERT_EQ(m2.getExp(), a.getExp() + 1);

    HDRd d2 = a.divide2();
    ASSERT_NEAR(static_cast<double>(d2), 2.5, 1e-10);
    ASSERT_EQ(d2.getExp(), a.getExp() - 1);

    HDRd m4 = a.multiply4();
    ASSERT_NEAR(static_cast<double>(m4), 20.0, 1e-10);

    HDRd d4 = a.divide4();
    ASSERT_NEAR(static_cast<double>(d4), 1.25, 1e-10);

    // Mutable variants
    HDRd am = a;
    am.multiply2_mutable();
    ASSERT_NEAR(static_cast<double>(am), 10.0, 1e-10);

    HDRd ad = a;
    ad.divide2_mutable();
    ASSERT_NEAR(static_cast<double>(ad), 2.5, 1e-10);

    HDRd ad4 = a;
    ad4.divide4_mutable();
    ASSERT_NEAR(static_cast<double>(ad4), 1.25, 1e-10);
}

TEST(HDR_ExponentDiffIgnored)
{
    // When exponent difference > 120, the smaller value is ignored in addition
    HDRd big(0, 1.5); // 1.5 × 2^0
    HDRd tiny(0, 1.0);
    tiny.setExp(-200); // 1.0 × 2^-200 (negligible compared to big)

    HDRd sum = big + tiny;
    // tiny should be ignored because |0 - (-200)| = 200 > 120
    ASSERT_NEAR(static_cast<double>(sum), static_cast<double>(big), 1e-15);
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

TEST(HDR_CompareTo_Basic)
{
    HDRd a(10.0);
    HDRd b(5.0);
    HDRd c(10.0);

    ASSERT_TRUE(a.compareTo(b) > 0); // 10 > 5
    ASSERT_TRUE(b.compareTo(a) < 0); // 5 < 10
    ASSERT_EQ(a.compareTo(c), 0);    // 10 == 10
}

TEST(HDR_CompareTo_Negative)
{
    HDRd pos(3.0);
    HDRd neg(-3.0);
    HDRd zero(0.0);

    ASSERT_TRUE(pos.compareTo(neg) > 0);
    ASSERT_TRUE(neg.compareTo(pos) < 0);
    ASSERT_TRUE(pos.compareTo(zero) > 0);
    ASSERT_TRUE(neg.compareTo(zero) < 0);
}

TEST(HDR_UnnormalizedEquality)
{
    // Same numeric value (512), different (exp, mantissa) decomposition
    HDRd a(0, 1.0);
    a.setExp(9); // 1.0 × 2^9 = 512

    HDRd b(0, 0.5);
    b.setExp(10); // 0.5 × 2^10 = 512

    // operator== compares raw fields → NOT equal
    ASSERT_FALSE(a == b);

    // After Reduce, both should be normalized to same representation
    a.Reduce();
    b.Reduce();
    ASSERT_TRUE(a == b);
}

TEST(HDR_MaxMin)
{
    HDRd a(3.0);
    HDRd b(7.0);

    HDRd mx = HDRd::HDRMax(a, b);
    HDRd mn = HDRd::HDRMin(a, b);

    ASSERT_NEAR(static_cast<double>(mx), 7.0, 1e-10);
    ASSERT_NEAR(static_cast<double>(mn), 3.0, 1e-10);
}

TEST(HDR_ZeroComparisons)
{
    HDRd zero(0.0);
    HDRd pos(1.0);
    HDRd neg(-1.0);

    ASSERT_TRUE(zero.compareTo(pos) < 0);
    ASSERT_TRUE(zero.compareTo(neg) > 0);
    ASSERT_EQ(zero.compareTo(HDRd(0.0)), 0);
}

// ---------------------------------------------------------------------------
// Conversion
// ---------------------------------------------------------------------------

TEST(HDR_ToDouble_Roundtrip)
{
    double original = 123.456;
    HDRd x(original);
    double back = static_cast<double>(x);
    ASSERT_NEAR(back, original, 1e-10);
}

TEST(HDR_ToDoubleSub)
{
    HDRd x(0, 1.5);
    x.setExp(10); // 1.5 × 2^10

    // toDoubleSub(3) = mantissa × 2^(exp - 3) = 1.5 × 2^7 = 192
    double result = x.toDoubleSub(3);
    ASSERT_NEAR(result, 192.0, 1e-10);
}

TEST(HDR_Conversion_Underflow)
{
    // Very large negative exponent → toDouble returns 0
    HDRd x(0, 1.5);
    x.setExp(-2000);
    double result = static_cast<double>(x);
    ASSERT_NEAR(result, 0.0, 1e-300);
}

TEST(HDR_Conversion_Overflow)
{
    // Very large positive exponent → toDouble returns inf (not max)
    // because getMultiplier returns max, and max * mantissa(>1) overflows to inf
    HDRd x(0, 1.5);
    x.setExp(2000);
    double result = static_cast<double>(x);
    ASSERT_TRUE(result == std::numeric_limits<double>::infinity() ||
                result == std::numeric_limits<double>::max());
}

TEST(HDR_GetHighPrecision_Roundtrip)
{
    HDRd original(42.5);
    HighPrecision hp;
    original.GetHighPrecision(hp);

    // Verify the HighPrecision value is correct
    ASSERT_NEAR(static_cast<double>(hp), 42.5, 1e-10);

    // Round-trip: the (mantissa, exp) decomposition may differ due to GMP's
    // [0.5, 1.0) mantissa convention vs HDRFloat's [1.0, 2.0), but the
    // numeric value should be preserved.
    HDRd back(hp);
    ASSERT_NEAR(static_cast<double>(back), 42.5, 1e-10);
}

// ---------------------------------------------------------------------------
// I/O Round-Trip
// ---------------------------------------------------------------------------

TEST(HDR_IO_DecimalRoundtrip)
{
    HDRd original(1.5);
    original.setExp(10);

    std::string s = original.ToString<false>();
    std::istringstream iss(s);

    HDRd restored;
    restored.FromIStream<false>(iss);

    ASSERT_NEAR(restored.getMantissa(), original.getMantissa(), 1e-10);
    ASSERT_EQ(restored.getExp(), original.getExp());
}

TEST(HDR_IO_HexRoundtrip)
{
    HDRd original(1.23456789012345);
    original.setExp(42);

    std::string s = original.ToString<true>();
    std::istringstream iss(s);

    HDRd restored;
    restored.FromIStream<true>(iss);

    // Hex format preserves exact bit pattern
    ASSERT_EQ(restored.getMantissa(), original.getMantissa());
    ASSERT_EQ(restored.getExp(), original.getExp());
}

// ---------------------------------------------------------------------------
// Static Helpers: getMultiplier
// ---------------------------------------------------------------------------

TEST(HDR_GetMultiplier_ValidRange)
{
    // getMultiplier(0) = 2^0 = 1.0
    ASSERT_NEAR(HDRd::getMultiplier(0), 1.0, 1e-15);

    // getMultiplier(10) = 2^10 = 1024.0
    ASSERT_NEAR(HDRd::getMultiplier(10), 1024.0, 1e-10);

    // getMultiplier(-3) = 2^-3 = 0.125
    ASSERT_NEAR(HDRd::getMultiplier(-3), 0.125, 1e-15);
}

TEST(HDR_GetMultiplier_Underflow)
{
    // For double: exp ≤ -1023 → returns 0
    double result = HDRd::getMultiplier(-1023);
    ASSERT_NEAR(result, 0.0, 1e-300);

    result = HDRd::getMultiplier(-2000);
    ASSERT_NEAR(result, 0.0, 1e-300);
}

TEST(HDR_GetMultiplier_Overflow)
{
    // For double: exp ≥ 1024 → returns max
    double result = HDRd::getMultiplier(1024);
    ASSERT_EQ(result, std::numeric_limits<double>::max());

    result = HDRd::getMultiplier(5000);
    ASSERT_EQ(result, std::numeric_limits<double>::max());
}

TEST(HDR_GetMultiplier_FloatBitPatterns)
{
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(-128)), 0x00000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(-127)), 0x00000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(-126)), 0x00800000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(-1)), 0x3F000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(0)), 0x3F800000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(1)), 0x40000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(127)), 0x7F000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplier(128)), 0x7F7FFFFFU);
}

TEST(HDR_GetMultiplier_DoubleBitPatterns)
{
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(-1024)), 0x0000000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(-1023)), 0x0000000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(-1022)), 0x0010000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(-1)), 0x3FE0000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(0)), 0x3FF0000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(1)), 0x4000000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(1023)), 0x7FE0000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplier(1024)), 0x7FEFFFFFFFFFFFFFULL);
}

TEST(HDR_GetMultiplierNeg_CheckedBitPatterns)
{
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg(-128)), 0x00000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg(-127)), 0x00000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg(-126)), 0x00800000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg(0)), 0x3F800000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg(127)), 0x7F000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg(128)), 0x7F800000U);

    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg(-1024)), 0x0000000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg(-1023)), 0x0000000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg(-1022)), 0x0010000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg(0)), 0x3FF0000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg(1023)), 0x7FE0000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg(1024)), 0x7FF0000000000000ULL);
}

TEST(HDR_GetMultiplierNeg_UncheckedBitPatterns)
{
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg<false>(-150)), 0x00000000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg<false>(-149)), 0x00000001U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg<false>(-127)), 0x00400000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg<false>(-126)), 0x00800000U);
    ASSERT_EQ(FloatBits(HDRf::getMultiplierNeg<false>(128)), 0x7F800000U);

    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg<false>(-1075)), 0x0000000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg<false>(-1074)), 0x0000000000000001ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg<false>(-1023)), 0x0008000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg<false>(-1022)), 0x0010000000000000ULL);
    ASSERT_EQ(DoubleBits(HDRd::getMultiplierNeg<false>(1024)), 0x7FF0000000000000ULL);
}

TEST(HDR_AddMutable_FloatBoundaryBitPatterns)
{
    HDRf equalExp{0, 1.25f};
    equalExp.add_mutable(HDRf{0, 0.75f});
    AssertHdrFloatBits(equalExp, 0, 0x40000000U);

    HDRf positiveDiff{10, 1.5f};
    positiveDiff.add_mutable(HDRf{8, 1.0f});
    AssertHdrFloatBits(positiveDiff, 10, 0x3FE00000U);

    HDRf negativeDiff{8, 1.0f};
    negativeDiff.add_mutable(HDRf{10, 1.5f});
    AssertHdrFloatBits(negativeDiff, 10, 0x3FE00000U);

    HDRf ignoredSmaller{120, 1.25f};
    ignoredSmaller.add_mutable(HDRf{0, 1.5f});
    AssertHdrFloatBits(ignoredSmaller, 120, 0x3FA00000U);

    HDRf replacedByLarger{0, 1.25f};
    replacedByLarger.add_mutable(HDRf{120, 1.5f});
    AssertHdrFloatBits(replacedByLarger, 120, 0x3FC00000U);

    HDRf cancellation{5, 1.25f};
    cancellation.add_mutable(HDRf{5, -1.25f});
    AssertHdrFloatBits(cancellation, HDRf::MIN_BIG_EXPONENT(), 0x00000000U);
}

TEST(HDR_AddMutable_DoubleBoundaryBitPatterns)
{
    HDRd equalExp{0, 1.25};
    equalExp.add_mutable(HDRd{0, 0.75});
    AssertHdrDoubleBits(equalExp, 0, 0x4000000000000000ULL);

    HDRd positiveDiff{10, 1.5};
    positiveDiff.add_mutable(HDRd{8, 1.0});
    AssertHdrDoubleBits(positiveDiff, 10, 0x3FFC000000000000ULL);

    HDRd negativeDiff{8, 1.0};
    negativeDiff.add_mutable(HDRd{10, 1.5});
    AssertHdrDoubleBits(negativeDiff, 10, 0x3FFC000000000000ULL);

    HDRd ignoredSmaller{120, 1.25};
    ignoredSmaller.add_mutable(HDRd{0, 1.5});
    AssertHdrDoubleBits(ignoredSmaller, 120, 0x3FF4000000000000ULL);

    HDRd replacedByLarger{0, 1.25};
    replacedByLarger.add_mutable(HDRd{120, 1.5});
    AssertHdrDoubleBits(replacedByLarger, 120, 0x3FF8000000000000ULL);

    HDRd cancellation{5, 1.25};
    cancellation.add_mutable(HDRd{5, -1.25});
    AssertHdrDoubleBits(cancellation, HDRd::MIN_BIG_EXPONENT(), 0x0000000000000000ULL);
}

TEST(HDR_SubtractMutable_FloatBoundaryBitPatterns)
{
    HDRf equalExp{0, 1.25f};
    equalExp.subtract_mutable(HDRf{0, 0.75f});
    AssertHdrFloatBits(equalExp, 0, 0x3F000000U);

    HDRf positiveDiff{10, 1.5f};
    positiveDiff.subtract_mutable(HDRf{8, 1.0f});
    AssertHdrFloatBits(positiveDiff, 10, 0x3FA00000U);

    HDRf negativeDiff{8, 1.0f};
    negativeDiff.subtract_mutable(HDRf{10, 1.5f});
    AssertHdrFloatBits(negativeDiff, 10, 0xBFA00000U);

    HDRf ignoredSmaller{120, 1.25f};
    ignoredSmaller.subtract_mutable(HDRf{0, 1.5f});
    AssertHdrFloatBits(ignoredSmaller, 120, 0x3FA00000U);

    HDRf replacedByLarger{0, 1.25f};
    replacedByLarger.subtract_mutable(HDRf{120, 1.5f});
    AssertHdrFloatBits(replacedByLarger, 120, 0xBFC00000U);

    HDRf cancellation{5, 1.25f};
    cancellation.subtract_mutable(HDRf{5, 1.25f});
    AssertHdrFloatBits(cancellation, HDRf::MIN_BIG_EXPONENT(), 0x00000000U);
}

TEST(HDR_SubtractMutable_DoubleBoundaryBitPatterns)
{
    HDRd equalExp{0, 1.25};
    equalExp.subtract_mutable(HDRd{0, 0.75});
    AssertHdrDoubleBits(equalExp, 0, 0x3FE0000000000000ULL);

    HDRd positiveDiff{10, 1.5};
    positiveDiff.subtract_mutable(HDRd{8, 1.0});
    AssertHdrDoubleBits(positiveDiff, 10, 0x3FF4000000000000ULL);

    HDRd negativeDiff{8, 1.0};
    negativeDiff.subtract_mutable(HDRd{10, 1.5});
    AssertHdrDoubleBits(negativeDiff, 10, 0xBFF4000000000000ULL);

    HDRd ignoredSmaller{120, 1.25};
    ignoredSmaller.subtract_mutable(HDRd{0, 1.5});
    AssertHdrDoubleBits(ignoredSmaller, 120, 0x3FF4000000000000ULL);

    HDRd replacedByLarger{0, 1.25};
    replacedByLarger.subtract_mutable(HDRd{120, 1.5});
    AssertHdrDoubleBits(replacedByLarger, 120, 0xBFF8000000000000ULL);

    HDRd cancellation{5, 1.25};
    cancellation.subtract_mutable(HDRd{5, 1.25});
    AssertHdrDoubleBits(cancellation, HDRd::MIN_BIG_EXPONENT(), 0x0000000000000000ULL);
}

// ---------------------------------------------------------------------------
// Template Variations
// ---------------------------------------------------------------------------

TEST(HDR_FloatType)
{
    // Basic operations with HDRFloat<float>
    HDRf a(6.0f);
    HDRf b(2.0f);

    HDRf sum = a + b;
    ASSERT_NEAR(static_cast<float>(sum), 8.0f, 1e-5f);

    HDRf prod = a * b;
    ASSERT_NEAR(static_cast<float>(prod), 12.0f, 1e-5f);

    HDRf sq = a.square();
    ASSERT_NEAR(static_cast<float>(sq), 36.0f, 1e-4f);

    // getMultiplier underflow/overflow for float
    ASSERT_NEAR(HDRf::getMultiplier(-127), 0.0f, 1e-30f);
    ASSERT_EQ(HDRf::getMultiplier(128), std::numeric_limits<float>::max());
}

TEST(HDR_Int64Exponent)
{
    // Imagina::HRReal = HDRFloat<double, HDROrder::Left, int64_t>
    // Verify construction and 64-bit exponent handling
    HRReal x(1.5);
    ASSERT_NEAR(x.getMantissa(), 1.5, 1e-15);
    ASSERT_EQ(x.getExp(), static_cast<int64_t>(0));

    // Set exponent beyond int32_t range
    x.setExp(static_cast<int64_t>(3'000'000'000LL));
    ASSERT_EQ(x.getExp(), static_cast<int64_t>(3'000'000'000LL));

    // Reduce still works with 64-bit exponents
    HRReal y(0, 16.0); // Denormalized
    y.Reduce();
    ASSERT_NEAR(y.getMantissa(), 1.0, 1e-15);
    ASSERT_EQ(y.getExp(), static_cast<int64_t>(4));

    // Negation works
    HRReal neg = x.negate();
    ASSERT_NEAR(neg.getMantissa(), -1.5, 1e-15);
    ASSERT_EQ(neg.getExp(), static_cast<int64_t>(3'000'000'000LL));
}

// ---------------------------------------------------------------------------
// Reciprocal
// ---------------------------------------------------------------------------

TEST(HDR_Int64ArithmeticAndRange)
{
    // Deep negative exponents must not clamp to the old int16 floor (-4096),
    // and same-width operands must not pass through a default int32 exponent.
    constexpr int64_t DeepExponent = -100'000;
    HDRFloat<double, HDROrder::Left, int64_t> left{DeepExponent, 1.5};
    const HDRFloat<double, HDROrder::Left, int64_t> right{DeepExponent - 1, 1.0};
    auto sum = left + right;
    sum.Reduce();
    ASSERT_EQ(sum.getExp(), DeepExponent + 1);
    ASSERT_EQ(sum.getMantissa(), 1.0);
    auto product = left * right;
    product.Reduce();
    ASSERT_EQ(product.getExp(), 2 * DeepExponent - 1);
    ASSERT_EQ(product.getMantissa(), 1.5);
    const HDRFloat<double, HDROrder::Left, int64_t> zero;
    ASSERT_EQ(zero.getExp(), -std::numeric_limits<int64_t>::max() / 2);
    auto withZero = zero + left;
    withZero.Reduce();
    ASSERT_EQ(withZero.getExp(), left.getExp());
    ASSERT_EQ(withZero.getMantissa(), left.getMantissa());
    ASSERT_TRUE(zero.compareToBothPositiveReduced(left) < 0);
    auto zeroProduct = zero * left;
    zeroProduct.Reduce();
    ASSERT_EQ(zeroProduct.getMantissa(), 0.0);
    ASSERT_EQ(zeroProduct.getExp(), zero.getExp());

    constexpr int64_t BeyondInt32 = 3'000'000'000;
    const HDRFloat<double, HDROrder::Right, int64_t> wideOther{BeyondInt32, 1.25};
    HDRFloat<double, HDROrder::Left, int64_t> wide{BeyondInt32, 1.5};
    wide += wideOther;
    wide.Reduce();
    ASSERT_EQ(wide.getExp(), BeyondInt32 + 1);
    ASSERT_EQ(wide.getMantissa(), 1.375);
    ASSERT_TRUE(wide.compareToBothPositiveReduced(wideOther) > 0);
    static_assert(sizeof(HDRFloat<double, HDROrder::Left, int64_t>) == 2 * sizeof(uint64_t),
                  "Imagina HDR records retain their mantissa/exponent layout");
}

TEST(HDR_Int64NormalizationAndSqrt)
{
    constexpr int64_t DeepExponent = -100'001;
    HDRFloat<double, HDROrder::Left, int64_t> subnormal{DeepExponent,
                                                        std::numeric_limits<double>::denorm_min()};
    int64_t adjustment{};
    subnormal.Reduce<true>(&adjustment);
    ASSERT_EQ(adjustment, int64_t{-1074});
    ASSERT_EQ(subnormal.getExp(), DeepExponent - 1074);
    ASSERT_EQ(subnormal.getMantissa(), 1.0);

    // Legacy serialized zeros can carry any exponent. Reduce canonicalizes their
    // sorting representation while preserving their value and binary record layout.
    HDRFloat<double, HDROrder::Left, int64_t> legacyZero{-4096, 0.0};
    legacyZero.Reduce();
    ASSERT_EQ(legacyZero.getExp(), legacyZero.MIN_BIG_EXPONENT());
    ASSERT_EQ(legacyZero.getMantissa(), 0.0);

    const HDRFloat<double, HDROrder::Left, int64_t> odd{DeepExponent, 1.25};
    auto root = HdrSqrt(odd);
    root.Reduce();
    ASSERT_EQ(root.getExp(), (DeepExponent - 1) / 2);
    ASSERT_EQ(root.getMantissa(), std::sqrt(2.5));
    const HDRFloat<double, HDROrder::Left, int64_t> even{DeepExponent + 1, 1.5625};
    auto exactRoot = HdrSqrt(even);
    exactRoot.Reduce();
    ASSERT_EQ(exactRoot.getExp(), (DeepExponent + 1) / 2);
    ASSERT_EQ(exactRoot.getMantissa(), 1.25);

    HDRFloat<double, HDROrder::Left, int64_t> infinity{0, std::numeric_limits<double>::infinity()};
    infinity.Reduce();
    ASSERT_TRUE(std::isinf(infinity.getMantissa()));
    HDRFloat<double, HDROrder::Left, int64_t> invalid{0, std::numeric_limits<double>::quiet_NaN()};
    invalid.Reduce();
    ASSERT_TRUE(std::isnan(invalid.getMantissa()));
}

TEST(HDR_Reciprocal)
{
    HDRd a(4.0);
    HDRd r = a.reciprocal();
    ASSERT_NEAR(static_cast<double>(r), 0.25, 1e-10);

    // reciprocal of reciprocal ≈ original
    HDRd rr = r.reciprocal();
    ASSERT_NEAR(static_cast<double>(rr), 4.0, 1e-10);

    // Non-power-of-2 value
    HDRd b(5.0);
    HDRd rb = b.reciprocal();
    ASSERT_NEAR(static_cast<double>(rb), 0.2, 1e-10);
}

// ---------------------------------------------------------------------------
// Arithmetic producing zero
// ---------------------------------------------------------------------------

TEST(HDR_ArithmeticZeroResult)
{
    HDRd a(5.0);
    HDRd b(5.0);
    HDRd zero = a - b;

    ASSERT_NEAR(zero.getMantissa(), 0.0, 1e-15);
    ASSERT_EQ(zero.getExp(), HDRd::MIN_BIG_EXPONENT());
}

// Compare normalized words directly. Converting the offset to native
// arithmetic would underflow before the assertion.
template <typename T>
static void
CheckPerturbComponents(int tinyExp, T low)
{
    using Scalar = HDRFloat<T>;
    const Scalar one{0, T{1}};
    const Scalar minusOne{0, T{-1}};
    const Scalar tiny{tinyExp, T{-1.5}};
    const Scalar zero{2000, T{0}};
    Scalar real;
    Scalar imag;
    Scalar::custom_perturb2(real, imag, one, one, one, one, tiny, zero);
    ASSERT_EQ(real.getExp(), tinyExp);
    ASSERT_EQ(real.getMantissa(), T{-1.5});
    ASSERT_EQ(imag.getExp(), 1);
    ASSERT_EQ(imag.getMantissa(), T{1});
    Scalar::custom_perturb2(real, imag, one, one, one, minusOne, zero, tiny);
    ASSERT_EQ(imag.getExp(), tinyExp);
    ASSERT_EQ(imag.getMantissa(), T{-1.5});
    ASSERT_EQ(real.getExp(), 1);
    const Scalar wide{0, T{1} + low};
    const auto residual = Scalar::template custom_perturb1<false>(wide, one, one, one, zero);
    ASSERT_EQ(residual.toDouble(), static_cast<double>(low));
    const Scalar big{2, T{1}};
    const auto first = Scalar::template custom_perturb1<false>(one, big, one, one, minusOne);
    const auto second = Scalar::template custom_perturb1<false>(one, one, one, big, big);
    ASSERT_EQ(first.toDouble(), 2.0);
    ASSERT_EQ(second.toDouble(), 1.0);
    Scalar::custom_perturb2(real, imag, wide, one, zero, one, zero, zero);
    ASSERT_EQ(real.getMantissa(), wide.getMantissa());
    ASSERT_EQ(imag.getMantissa(), wide.getMantissa());
}

TEST(HDR_CustomPerturb)
{
    CheckPerturbComponents<float>(-200, 0x1p-20f);
    CheckPerturbComponents<double>(-1200, 0x1p-40);
}

} // namespace FractalShark::Tests
