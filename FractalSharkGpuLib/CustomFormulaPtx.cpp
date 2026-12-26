#include "CustomFormula.h"
#include "Exceptions.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <type_traits>
#include <utility>

namespace FractalShark::Formula {

namespace {
// Each scalar is a PTX operand. The driver assigns physical registers and
// schedules instructions. Predicate results use only X.
struct Operand {
    std::string Head, Tail;
    Operand() = default;
    Operand(const char *name) : Head(name) {}
    Operand(std::string head) : Head(std::move(head)) {}
    Operand(std::string head, std::string tail) : Head(std::move(head)), Tail(std::move(tail)) {}
    bool operator==(const Operand &) const = default;
};
struct Value {
    Operand X;
    Operand Y;
};

template <typename T> class Generator {
    static constexpr bool Pair = std::is_same_v<T, MattDblflt>;
    static constexpr bool Wide = std::is_same_v<T, double>;
    const std::string m_FloatType = Wide ? "f64" : "f32";
    const std::string m_IterationType;
    const Program &m_Program;
    std::string m_Header, m_Init, m_Code;
    size_t m_Register{}, m_Label{}, m_BranchDepth{};
    Value m_Pixel, m_Ref, m_Next, m_Anchor, m_Coordinate;
    std::vector<Value> m_Slots;
    // CSE is local to a basic block. Never hoist a guarded operation out
    // of its branch, even when every operand is invariant.
    std::map<std::string, std::string> m_Expressions;
    std::set<std::string> m_Invariant;

    static std::string
    EncodePtxLiteral(double value)
    {
        const auto rounded = static_cast<std::conditional_t<Wide, double, float>>(value);
        if (std::isfinite(value) && !std::isfinite(rounded))
            throw FractalSharkSeriousException("Constant outside FP32 range. Select FP64.");
        // Exact PTX hex literals avoid decimal re-parsing and locale dependence.
        std::string result = Wide ? "0d" : "0f";
        auto bits = std::bit_cast<std::conditional_t<Wide, uint64_t, uint32_t>>(rounded);
        for (int shift = sizeof(rounded) * 8 - 4; shift >= 0; shift -= 4)
            result += "0123456789abcdef"[(bits >> shift) & 15];
        return result;
    }

    static Operand
    Constant(double value)
    {
        if constexpr (Pair) {
            // The tail stores the rounding error of the FP32 head. A nonfinite
            // constant needs only its head, so avoid subtracting infinities.
            auto head = EncodePtxLiteral(value);
            const double residual = std::isfinite(value) ? value - static_cast<float>(value) : 0;
            return {std::move(head), EncodePtxLiteral(residual)};
        } else {
            return EncodePtxLiteral(value);
        }
    }

    std::string
    AllocateRegister(const std::string &type)
    {
        constexpr size_t MaxRegisters = 8192;
        if (++m_Register > MaxRegisters)
            throw PtxExpansionLimit();
        auto reg = "%v" + std::to_string(m_Register);
        m_Header += ".reg ." + type + " " + reg + ";\n";
        return reg;
    }

    std::string
    Label()
    {
        return "L" + std::to_string(++m_Label);
    }

    std::string
    Emit(const std::string &type, const std::string &op, std::initializer_list<Operand> inputs)
    {
        std::string operands;
        bool loopInvariant = m_BranchDepth == 0;
        for (const auto &input : inputs) {
            if (!input.Tail.empty())
                throw FractalSharkSeriousException("Incomplete 2x32 operation");
            const auto &arg = input.Head;
            operands += ", " + arg;
            if (arg.starts_with('%') && !m_Invariant.contains(arg))
                loopInvariant = false;
        }
        auto key = op + operands;
        if (const auto it = m_Expressions.find(key); it != m_Expressions.end())
            return it->second;
        auto dest = AllocateRegister(type);
        if (loopInvariant)
            m_Invariant.insert(dest);
        (loopInvariant ? m_Init : m_Code) += op + " " + dest + operands + ";\n";
        m_Expressions.emplace(std::move(key), dest);
        return dest;
    }

    // Emit one native f32 or f64 instruction. In 2x32 mode each instruction
    // operates on a single f32 component. Explicit .rn prevents unintended
    // contraction when computing residuals.
    std::string
    EmitNativeFloatInstruction(const std::string &op, std::initializer_list<Operand> args)
    {
        return Emit(m_FloatType, op + "." + m_FloatType, args);
    }
    std::string
    Plus(const std::string &x, const std::string &y)
    {
        return EmitNativeFloatInstruction("add.rn", {x, y});
    }
    std::string
    Minus(const std::string &x, const std::string &y)
    {
        return EmitNativeFloatInstruction("sub.rn", {x, y});
    }
    std::string
    Negative(const std::string &x)
    {
        return EmitNativeFloatInstruction("neg", {x});
    }

    // Knuth TwoSum recovers the low part even across cancellation. QuickSum
    // is used only after a leading term and a small correction are available.
    Operand
    TwoSum(const std::string &a, const std::string &b)
    {
        auto sum = Plus(a, b), recoveredB = Minus(sum, a);
        return {sum, Plus(Minus(a, Minus(sum, recoveredB)), Minus(b, recoveredB))};
    }
    Operand
    QuickSum(const std::string &a, const std::string &b)
    {
        auto sum = Plus(a, b);
        return {sum, Plus(Minus(a, sum), b)};
    }
    Operand
    Add(const Operand &a, const Operand &b)
    {
        if constexpr (!Pair)
            return Plus(a.Head, b.Head);
        else {
            auto headSum = TwoSum(a.Head, b.Head);
            auto tailSum = TwoSum(a.Tail, b.Tail);
            auto combined = QuickSum(headSum.Head, Plus(headSum.Tail, tailSum.Head));
            return QuickSum(combined.Head, Plus(combined.Tail, tailSum.Tail));
        }
    }
    Operand
    Neg(const Operand &a)
    {
        if constexpr (Pair)
            return {Negative(a.Head), Negative(a.Tail)};
        else {
            return Negative(a.Head);
        }
    }
    Operand
    Sub(const Operand &a, const Operand &b)
    {
        if constexpr (Pair)
            return Add(a, Neg(b));
        else {
            return Minus(a.Head, b.Head);
        }
    }
    Operand
    Mul(const Operand &a, const Operand &b)
    {
        auto head = EmitNativeFloatInstruction("mul.rn", {a.Head, b.Head});
        if constexpr (!Pair)
            return head;
        else {
            // The first fused operation recovers the exact product residual
            // (within exponent range). Accumulate the cross products before rounding.
            auto tail = EmitNativeFloatInstruction("fma.rn", {a.Head, b.Head, Negative(head)});
            tail = EmitNativeFloatInstruction("fma.rn", {a.Tail, b.Tail, tail});
            tail = EmitNativeFloatInstruction("fma.rn", {a.Head, b.Tail, tail});
            tail = EmitNativeFloatInstruction("fma.rn", {a.Tail, b.Head, tail});
            return QuickSum(head, tail);
        }
    }
    Operand
    Div(const Operand &a, const Operand &b)
    {
        auto quotient = EmitNativeFloatInstruction("div.rn", {a.Head, b.Head});
        if constexpr (!Pair)
            return quotient;
        else {
            // Divide the residual directly to avoid overflowing a reciprocal
            // when two tiny values have a normal quotient.
            auto residual = EmitNativeFloatInstruction("fma.rn", {Negative(quotient), b.Head, a.Head});
            residual = EmitNativeFloatInstruction("fma.rn",
                                                  {Negative(quotient), b.Tail, Plus(residual, a.Tail)});
            return QuickSum(quotient, EmitNativeFloatInstruction("div.rn", {residual, b.Head}));
        }
    }
    std::string
    Test(const std::string &op, const Operand &a, const Operand &b)
    {
        auto compare = [&](const std::string &kind, const std::string &x, const std::string &y) {
            return Emit("pred", "setp." + kind + "." + m_FloatType, {x, y});
        };
        if constexpr (!Pair)
            return compare(op, a.Head, b.Head);
        else {
            auto tailComparison = compare(op, a.Tail, b.Tail);
            if (op == "eq" || op == "neu")
                return Emit("pred",
                            op == "eq" ? "and.pred" : "or.pred",
                            {compare(op, a.Head, b.Head), tailComparison});
            auto strictComparison = op == "le" ? "lt" : op == "ge" ? "gt" : op;
            auto tieBreak = Emit("pred", "and.pred", {compare("eq", a.Head, b.Head), tailComparison});
            return Emit("pred", "or.pred", {compare(strictComparison, a.Head, b.Head), tieBreak});
        }
    }
    Operand
    Choose(const std::string &predicate, const Operand &yes, const Operand &no)
    {
        auto head = EmitNativeFloatInstruction("selp", {yes.Head, no.Head, predicate});
        if constexpr (Pair)
            return {head, EmitNativeFloatInstruction("selp", {yes.Tail, no.Tail, predicate})};
        else {
            return head;
        }
    }
    Operand
    Abs(const Operand &a)
    {
        if constexpr (Pair)
            return {EmitNativeFloatInstruction("abs", {a.Head}),
                    EmitNativeFloatInstruction("selp",
                                               {Negative(a.Tail), a.Tail, Test("lt", a, Constant(0))})};
        else {
            return EmitNativeFloatInstruction("abs", {a.Head});
        }
    }
    Operand
    Round(const std::string &mode, const Operand &x)
    {
        auto rounded = [&](const std::string &a) {
            return EmitNativeFloatInstruction("cvt." + mode + "." + m_FloatType, {a});
        };
        auto roundedHead = rounded(x.Head);
        if constexpr (!Pair)
            return roundedHead;
        else {
            // For large integral heads the fractional part lives in the tail.
            // At a half-integer head the sign of the tail breaks a nearest-even tie.
            Operand residual = TwoSum(Minus(x.Head, roundedHead), x.Tail);
            auto adjustment = rounded(residual.Head);
            auto zero = Constant(0).Head;
            if (mode == "rni") {
                auto atMidpoint =
                    Emit("pred",
                         "setp.eq.f32",
                         {EmitNativeFloatInstruction("abs", {residual.Head}), Constant(.5).Head});
                auto tieAdjustment = EmitNativeFloatInstruction(
                    "selp", {Constant(1).Head, zero, Test("gt", residual, Constant(.5))});
                tieAdjustment = EmitNativeFloatInstruction(
                    "selp", {Constant(-1).Head, tieAdjustment, Test("lt", residual, Constant(-.5))});
                adjustment = EmitNativeFloatInstruction("selp", {tieAdjustment, adjustment, atMidpoint});
            }
            return TwoSum(roundedHead, adjustment);
        }
    }
    // Apply the operation to a whole scalar. A 2x32 operand can require
    // multiple native instructions to account for both components.
    Operand
    EmitFloatOperation(const std::string &op, std::initializer_list<Operand> args)
    {
        if constexpr (!Pair)
            return EmitNativeFloatInstruction(op, args);
        else {
            const auto &a = *args.begin();
            if (op == "mov")
                return {EmitNativeFloatInstruction(op, {a.Head}),
                        EmitNativeFloatInstruction(op, {a.Tail})};
            if (op == "sqrt.rn") {
                auto root = EmitNativeFloatInstruction(op, {a.Head});
                auto residual =
                    Plus(EmitNativeFloatInstruction("fma.rn", {Negative(root), root, a.Head}), a.Tail);
                auto correctedRoot =
                    QuickSum(root, EmitNativeFloatInstruction("div.rn", {residual, Plus(root, root)}));
                return Choose(Test("eq", a, Constant(0)), a, correctedRoot);
            }
            if (args.size() != 2)
                throw FractalSharkSeriousException("Unexpected 2x32 instruction " + op);
            const auto &b = *(args.begin() + 1);
            if (op == "min" || op == "max")
                return Choose(Test(op == "min" ? "lt" : "gt", a, b), a, b);
            if (op == "copysign") {
                auto magnitude = Abs(b);
                auto signedHead = EmitNativeFloatInstruction("copysign", {a.Head, magnitude.Head});
                auto negative = Emit("pred", "setp.lt.s32", {Emit("s32", "mov.b32", {a.Head}), "0"});
                return {signedHead,
                        EmitNativeFloatInstruction(
                            "selp", {Negative(magnitude.Tail), magnitude.Tail, negative})};
            }
            throw FractalSharkSeriousException("Unsupported 2x32 instruction " + op);
        }
    }
    Operand
    Norm(const Value &v)
    {
        return Add(Mul(v.X, v.X), Mul(v.Y, v.Y));
    }
    Value
    Scalar(const Operand &x)
    {
        return {x, Constant(0)};
    }

    // Build integer operands without routing either the coordinate or the
    // iteration counter through FP64. Split into exact 16-bit chunks.
    Operand
    Integer(const std::string &source, const std::string &type)
    {
        if constexpr (!Pair)
            return Emit(m_FloatType, "cvt.rn." + m_FloatType + "." + type, {source});
        else {
            Operand value = Constant(0);
            for (int shift = type == "u64" ? 48 : 16; shift >= 0; shift -= 16) {
                auto word = shift ? Emit(type, "shr." + type, {source, std::to_string(shift)}) : source;
                word = Emit(type, "and.b" + type.substr(1), {word, "65535"});
                auto chunk = Emit(m_FloatType, "cvt.rn.f32." + type, {word});
                value = Add(Mul(value, Constant(65536)), {chunk, Constant(0).Head});
            }
            return value;
        }
    }
    Operand
    Slot()
    {
        return {AllocateRegister(m_FloatType), Pair ? AllocateRegister(m_FloatType) : ""};
    }
    void
    Move(const Operand &to, const Operand &from)
    {
        m_Code += "mov." + m_FloatType + " " + to.Head + "," + from.Head + ";\n";
        if constexpr (Pair)
            m_Code += "mov.f32 " + to.Tail + "," + from.Tail + ";\n";
    }

    Value
    Product(const Value &a, const Value &b)
    {
        const auto xy = Mul(a.X, b.Y);
        return {Sub(Mul(a.X, b.X), Mul(a.Y, b.Y)),
                Add(xy, a.X == b.X && a.Y == b.Y ? xy : Mul(a.Y, b.X))};
    }
    Value
    Quotient(const Value &a, const Value &b)
    {
        // Normalize by the larger denominator component to avoid squaring
        // extreme values. Division by zero naturally yields a nonfinite orbit.
        const auto scale = EmitFloatOperation("max", {Abs(b.X), Abs(b.Y)});
        const Value scaledDivisor{Div(b.X, scale), Div(b.Y, scale)};
        const auto numerator =
            Product({Div(a.X, scale), Div(a.Y, scale)}, {scaledDivisor.X, Neg(scaledDivisor.Y)});
        return {Div(numerator.X, Norm(scaledDivisor)), Div(numerator.Y, Norm(scaledDivisor))};
    }
    Operand
    Magnitude(const Value &a)
    {
        const auto scale = EmitFloatOperation("max", {Abs(a.X), Abs(a.Y)});
        const auto ratio = Div(EmitFloatOperation("min", {Abs(a.X), Abs(a.Y)}), scale);
        return Choose(Test("eq", scale, Constant(0)),
                      Constant(0),
                      Mul(scale, EmitFloatOperation("sqrt.rn", {Add(Constant(1), Mul(ratio, ratio))})));
    }
    Value
    Root(const Value &a)
    {
        // Principal square root: compute the larger component first. Recover
        // the other from 2*u*v=y to avoid cancellation near the real axis.
        // Normalize first so |a|+|x| cannot overflow and magnitude does
        // not underflow for a tiny input. At zero use unit scale.
        const auto maxComponent = EmitFloatOperation("max", {Abs(a.X), Abs(a.Y)});
        const auto isZero = Test("eq", maxComponent, Constant(0));
        const auto scale = Choose(isZero, Constant(1), maxComponent);
        const Value normalized{Div(a.X, scale), Div(a.Y, scale)};
        const auto normalizedSquare = Mul(
            Constant(0.5), Add(EmitFloatOperation("sqrt.rn", {Norm(normalized)}), Abs(normalized.X)));
        const auto largerRoot = Mul(EmitFloatOperation("sqrt.rn", {scale}),
                                    EmitFloatOperation("sqrt.rn", {normalizedSquare}));
        auto smallerRoot = Choose(isZero, Constant(0), Div(Abs(a.Y), Add(largerRoot, largerRoot)));
        auto nonnegativeReal = Test("ge", a.X, Constant(0));
        return {Choose(nonnegativeReal, largerRoot, smallerRoot),
                EmitFloatOperation("copysign", {a.Y, Choose(nonnegativeReal, smallerRoot, largerRoot)})};
    }

    // PTX provides transcendental approximations only for f32. For f64
    // retain double precision through reduction, polynomials and reconstruction.
    Operand
    Trig(const std::string &op, const Operand &x)
    {
        Operand sine, cosine;
        if constexpr (!Wide) {
            sine = EmitFloatOperation("sin.approx", {x});
            cosine = EmitFloatOperation("cos.approx", {x});
        } else {
            // Round x/(pi/2) to the nearest quadrant. Split pi/2 into the
            // nearest double and its residual to keep small remainders accurate.
            const auto quarterTurns = Round("rni", Mul(x, Constant(2 / std::numbers::pi)));
            auto reducedAngle =
                EmitFloatOperation("fma.rn", {quarterTurns, Constant(-std::numbers::pi / 2), x});
            reducedAngle = EmitFloatOperation(
                "fma.rn", {quarterTurns, Constant(-6.123233995736765886e-17), reducedAngle});
            const auto angleSquared = Mul(reducedAngle, reducedAngle);
            // Horner series on [-pi/4,pi/4] through degrees 17 and 18.
            auto reducedSine = Constant(1), reducedCosine = Constant(1);
            for (int i = 18; i >= 2; i -= 2) {
                reducedCosine = Sub(
                    Constant(1), Mul(Mul(angleSquared, Constant(1.0 / (i * (i - 1)))), reducedCosine));
                if (i <= 16)
                    reducedSine = Sub(
                        Constant(1), Mul(Mul(angleSquared, Constant(1.0 / (i * (i + 1)))), reducedSine));
            }
            reducedSine = Mul(reducedSine, reducedAngle);
            const auto quadrant =
                Sub(quarterTurns, Mul(Constant(4), Round("rmi", Mul(quarterTurns, Constant(0.25)))));
            const auto oddQuadrant =
                Test("eq",
                     Sub(quadrant, Mul(Constant(2), Round("rmi", Mul(quadrant, Constant(0.5))))),
                     Constant(1));
            sine = Choose(oddQuadrant, reducedCosine, reducedSine);
            cosine = Choose(oddQuadrant, reducedSine, reducedCosine);
            sine = Choose(Test("ge", quadrant, Constant(2)), Neg(sine), sine);
            cosine =
                Choose(Test("lt", Abs(Sub(quadrant, Constant(1.5))), Constant(1)), Neg(cosine), cosine);
            // Beyond this range quadrant selection loses significant bits.
            const auto inRange = Test("le", Abs(x), Constant(0x1p48));
            const auto nan = Constant(std::numeric_limits<double>::quiet_NaN());
            sine = Choose(inRange, sine, nan);
            cosine = Choose(inRange, cosine, nan);
        }
        return op == "sin" ? sine : op == "cos" ? cosine : Div(sine, cosine);
    }
    Operand
    Exp2(const Operand &x)
    {
        if constexpr (!Wide) {
            return EmitFloatOperation("ex2.approx", {x});
        } else {
            // Split 2^x into two exact normal powers of two and exp(remainder).
            // Rounding x to the nearest integer bounds |remainder| by ln(2)/2.
            // Splitting the scale handles subnormals and x near 1024.
            const auto integerPart =
                Round("rni",
                      EmitFloatOperation(
                          "min", {Constant(1024), EmitFloatOperation("max", {x, Constant(-1075)})}));
            const auto remainder = Mul(Sub(x, integerPart), Constant(std::numbers::ln2));
            auto polynomial = Constant(1);
            for (int i = 14; i > 0; --i)
                polynomial = Add(Constant(1), Mul(Mul(remainder, Constant(1.0 / i)), polynomial));
            auto scale = [&](const Operand &exponent) {
                auto biasedExponent = Emit("u64", "cvt.rzi.u64.f64", {Add(exponent, Constant(1023))});
                return Emit("f64", "mov.b64", {Emit("b64", "shl.b64", {biasedExponent, "52"})});
            };
            auto halfExponent = Round("rni", Mul(integerPart, Constant(0.5)));
            const auto result =
                Mul(Mul(polynomial, scale(halfExponent)), scale(Sub(integerPart, halfExponent)));
            return Choose(Test("ge", x, Constant(1024)),
                          Constant(INFINITY),
                          Choose(Test("le", x, Constant(-1075)), Constant(0), result));
        }
    }
    Operand
    Log2(const Operand &x)
    {
        if constexpr (!Wide) {
            return EmitFloatOperation("lg2.approx", {x});
        } else {
            // Normalize positive subnormals before extracting the biased exponent.
            // For a mantissa m in [sqrt(1/2),sqrt(2)], log(m)=2*atanh((m-1)/(m+1)).
            auto needsScaling = Test("lt", x, Constant(0x1p-1022));
            auto bits = Emit("b64", "mov.b64", {Choose(needsScaling, Mul(x, Constant(0x1p54)), x)});
            Operand exponent = Emit("f64", "cvt.rn.f64.u64", {Emit("u64", "shr.u64", {bits, "52"})});
            exponent = Sub(exponent, Choose(needsScaling, Constant(1077), Constant(1023)));
            auto fraction = Emit("b64", "and.b64", {bits, "0xfffffffffffff"});
            Operand mantissa =
                Emit("f64", "mov.b64", {Emit("b64", "or.b64", {fraction, "0x3ff0000000000000"})});
            auto reduceMantissa = Test("gt", mantissa, Constant(std::numbers::sqrt2));
            mantissa = Choose(reduceMantissa, Mul(mantissa, Constant(0.5)), mantissa);
            exponent = Choose(reduceMantissa, Add(exponent, Constant(1)), exponent);
            auto atanhArgument = Div(Sub(mantissa, Constant(1)), Add(mantissa, Constant(1)));
            auto polynomial = Constant(1.0 / 23);
            for (int i = 21; i > 0; i -= 2)
                polynomial = Add(Constant(1.0 / i), Mul(Mul(atanhArgument, atanhArgument), polynomial));
            auto result =
                Add(exponent, Mul(Constant(2 * std::numbers::log2e), Mul(atanhArgument, polynomial)));
            result = Choose(Test("eq", x, Constant(INFINITY)), x, result);
            return Choose(Test("gt", x, Constant(0)),
                          result,
                          Choose(Test("eq", x, Constant(0)), Constant(-INFINITY), Constant(NAN)));
        }
    }
    Value
    Power(const Value &a, const Value &b, const Expression &exponent, bool complex)
    {
        if (exponent.Op == "literal" && std::trunc(exponent.Literal) == exponent.Literal &&
            std::abs(exponent.Literal) <= 64) {
            int remainingPower = static_cast<int>(std::abs(exponent.Literal));
            Value base = a, result = Scalar(Constant(1));
            bool first = true;
            while (remainingPower) {
                if (remainingPower & 1) {
                    result = first     ? base
                             : complex ? Product(result, base)
                                       : Scalar(Mul(result.X, base.X));
                    first = false;
                }
                remainingPower >>= 1;
                if (remainingPower)
                    base = complex ? Product(base, base) : Scalar(Mul(base.X, base.X));
            }
            if (exponent.Literal < 0)
                return complex ? Quotient(Scalar(Constant(1)), result)
                               : Scalar(Div(Constant(1), result.X));
            return result;
        }
        auto magnitude = Exp2(Mul(Log2(Abs(a.X)), b.X));
        auto oddExponent = Test("ne", Mul(Constant(2), Round("rni", Mul(b.X, Constant(0.5)))), b.X);
        auto negativeBaseResult = Choose(Test("eq", b.X, Round("rni", b.X)),
                                         Choose(oddExponent, Neg(magnitude), magnitude),
                                         Constant(NAN));
        return Scalar(Choose(Test("eq", b.X, Constant(0)),
                             Constant(1),
                             Choose(Test("lt", a.X, Constant(0)), negativeBaseResult, magnitude)));
    }

    // Keep d intact when x+d rounds to x. Across a fold the correction
    // is +/- (2*x+d), arranged to avoid overflow in the intermediate sum.
    Operand
    DiffAbs(const Operand &x, const Operand &d)
    {
        auto sum = Add(x, d);
        auto nonnegative = Test("ge", x, Constant(0));
        auto sumNonnegative = Test("ge", sum, Constant(0));
        auto crossingSum = Add(x, sum);
        return Choose(nonnegative,
                      Choose(sumNonnegative, d, Neg(crossingSum)),
                      Choose(sumNonnegative, crossingSum, Neg(d)));
    }

    Value
    Eval(const Expression &expr)
    {
        const auto &op = expr.Op;
        if (op == "literal")
            return Scalar(Constant(expr.Literal));
        if (op == "slot")
            return m_Slots[expr.Slot];
        if (op == "z")
            return m_Pixel;
        if (op == "ref")
            return m_Ref;
        if (op == "refnext")
            return m_Next;
        if (op == "refc")
            return m_Anchor;
        if (op == "dc")
            return m_Coordinate;
        if (op == "pixel")
            return m_Coordinate;
        if (op == "index")
            return Scalar(Integer("%count", m_IterationType));
        const auto a = Eval(expr.Args.front());
        const bool complex = expr.Result == Type::ComplexNumber;
        if (op == "&&" || op == "||") {
            auto dest = AllocateRegister("pred"), done = Label();
            m_Code += "mov.pred " + dest + ", " + a.X.Head + ";\n@" + (op == "&&" ? "!" : "") + dest +
                      " bra " + done + ";\n";
            ++m_BranchDepth;
            auto rhs = Eval(expr.Args[1]);
            --m_BranchDepth;
            m_Code += "mov.pred " + dest + ", " + rhs.X.Head + ";\n" + done + ":\n";
            m_Expressions.clear();
            return Scalar(dest);
        }
        if (op == "!")
            return Scalar(Emit("pred", "not.pred", {a.X}));
        if (op == "neg")
            return {Neg(a.X), complex ? Neg(a.Y) : Constant(0)};
        if (op == "real")
            return Scalar(a.X);
        if (op == "imag")
            return Scalar(a.Y);
        if (op == "flip")
            return {a.Y, a.X};
        if (op == "norm")
            return Scalar(Norm(a));
        if (op == "cabs")
            return Scalar(Magnitude(a));
        if (op == "conj")
            return {a.X, complex ? Neg(a.Y) : Constant(0)};
        if (op == "abs")
            return {Abs(a.X), complex ? Abs(a.Y) : Constant(0)};
        if (op == "sqr")
            return complex ? Product(a, a) : Scalar(Mul(a.X, a.X));
        if (op == "sqrt")
            return complex ? Root(a) : Scalar(EmitFloatOperation("sqrt.rn", {a.X}));
        if (op == "sin" || op == "cos" || op == "tan")
            return Scalar(Trig(op, a.X));
        if (op == "exp2" || op == "exp")
            return Scalar(Exp2(op == "exp2" ? a.X : Mul(a.X, Constant(std::numbers::log2e))));
        if (op == "log2")
            return Scalar(Log2(a.X));
        if (op == "log" || op == "log10")
            return Scalar(
                Mul(Log2(a.X),
                    Constant(op == "log" ? std::numbers::ln2 : std::numbers::ln2 / std::numbers::ln10)));
        if (op == "floor" || op == "ceil" || op == "round")
            return Scalar(Round(op == "floor" ? "rmi" : op == "ceil" ? "rpi" : "rni", a.X));

        const auto b = Eval(expr.Args.at(1));
        if (op == "diffabs")
            return {DiffAbs(a.X, b.X), complex ? DiffAbs(a.Y, b.Y) : Constant(0)};
        if (op == "pair")
            return {a.X, b.X};
        if (op == "+")
            return {Add(a.X, b.X), complex ? Add(a.Y, b.Y) : Constant(0)};
        if (op == "-")
            return {Sub(a.X, b.X), complex ? Sub(a.Y, b.Y) : Constant(0)};
        if (op == "*") {
            if (expr.Args[1].Result == Type::Real)
                return {Mul(a.X, b.X), complex ? Mul(a.Y, b.X) : Constant(0)};
            if (expr.Args[0].Result == Type::Real)
                return {Mul(a.X, b.X), Mul(a.X, b.Y)};
            return Product(a, b);
        }
        if (op == "/") {
            if (expr.Args[1].Result == Type::Real)
                return {Div(a.X, b.X), complex ? Div(a.Y, b.X) : Constant(0)};
            return Quotient(a, b);
        }
        if (op == "pow")
            return Power(a, b, expr.Args[1], complex);
        if (op == "min" || op == "max")
            return Scalar(EmitFloatOperation(op, {a.X, b.X}));
        if (op == "clamp")
            return Scalar(EmitFloatOperation(
                "min", {EmitFloatOperation("max", {a.X, b.X}), Eval(expr.Args[2]).X}));
        const auto cmp = op == "=="   ? "eq"
                         : op == "!=" ? "neu"
                         : op == "<"  ? "lt"
                         : op == "<=" ? "le"
                         : op == ">"  ? "gt"
                                      : "ge";
        return Scalar(Test(cmp, a.X, b.X));
    }

    void
    Block(const std::vector<Statement> &statements)
    {
        for (const auto &statement : statements) {
            auto value = Eval(statement.Value);
            if (statement.Value.Result == Type::Predicate) {
                const auto other = Label(), done = Label();
                m_Code += "@!" + value.X.Head + " bra " + other + ";\n";
                ++m_BranchDepth;
                m_Expressions.clear();
                Block(statement.Then);
                m_Code += "bra " + done + ";\n" + other + ":\n";
                m_Expressions.clear();
                Block(statement.Else);
                --m_BranchDepth;
                m_Code += done + ":\n";
            } else {
                const auto &dest = m_Slots[statement.Slot];
                // Save the second component before overwriting the first (flip(z)).
                if (value.Y == dest.X)
                    value.Y = EmitFloatOperation("mov", {value.Y});
                Move(dest.X, value.X);
                if (dest.Y != Constant(0))
                    Move(dest.Y, value.Y);
            }
            m_Expressions.clear();
        }
    }

public:
    Generator(const Program &program, bool wideCounter)
        : m_IterationType(wideCounter ? "u64" : "u32"), m_Program(program)
    {
    }

    std::string
    Build(bool sharedSpills)
    {
        const bool delta = m_Program.Context == Section::Delta;
        const auto sampleBytes = std::to_string(Wide || Pair ? 16 : 8);
        auto parameter = [&](std::string name) {
            auto declaration = ", .param ." + m_FloatType + " " + name;
            if constexpr (Pair)
                declaration += ", .param .f32 " + name + "Tail";
            return declaration;
        };
        m_Header = ".visible .entry formula" + m_IterationType.substr(1) +
                   "(.param .u64 outputPtr, .param .u32 width, .param .u32 height, .param .u32 pitch" +
                   parameter("originX") + parameter("originY") + parameter("deltaX") +
                   parameter("deltaY") + ", .param ." + m_IterationType + " limit";
        if (delta)
            m_Header += ", .param .u64 orbit, .param .u64 last" + parameter("refX") + parameter("refY") +
                        ", .param .u64 failure";
        m_Header +=
            ")\n.maxntid " + std::to_string(BlockWidth) + "," + std::to_string(BlockHeight) + ",1\n{\n";
        if (sharedSpills)
            m_Header += ".pragma \"enable_smem_spilling\";\n";
        m_Header +=
            ".reg .u32 %x,%y,%w,%h,%pitch,%a,%b;\n.reg .u64 %offset,%ptr;\n.reg .pred %p,%q;\n.reg ." +
            m_IterationType + " %count,%limit;\n";
        // The renderer supplies pitch in samples. Flip Y for the host layout
        // and keep byte-address calculations in 64 bits after bounds checks.
        m_Code = R"(
mov.u32 %a,%ctaid.x;
mov.u32 %b,%ntid.x;
mov.u32 %x,%tid.x;
mad.lo.u32 %x,%a,%b,%x;
mov.u32 %a,%ctaid.y;
mov.u32 %b,%ntid.y;
mov.u32 %y,%tid.y;
mad.lo.u32 %y,%a,%b,%y;
ld.param.u32 %w,[width];
ld.param.u32 %h,[height];
setp.ge.u32 %p,%x,%w;
setp.ge.or.u32 %p,%y,%h,%p;
@%p ret;
ld.param.u32 %pitch,[pitch];
sub.u32 %a,%h,%y;
sub.u32 %a,%a,1;
mul.wide.u32 %offset,%a,%pitch;
cvt.u64.u32 %ptr,%x;
add.u64 %offset,%offset,%ptr;
ld.param.u64 %ptr,[outputPtr];
)" + std::string("shl.b64 %offset,%offset,") +
                 (m_IterationType == "u32" ? "2" : "3") + ";\nadd.u64 %ptr,%ptr,%offset;\nld.param." +
                 m_IterationType + " %limit,[limit];\nmov." + m_IterationType + " %count,0;\n";
        auto load = [&](std::string name) {
            auto dest = Slot();
            m_Code += "ld.param." + m_FloatType + " " + dest.Head + ",[" + name + "];\n";
            if constexpr (Pair)
                m_Code += "ld.param.f32 " + dest.Tail + ",[" + name + "Tail];\n";
            return dest;
        };
        auto coordinate = [&](std::string axis, std::string tid) {
            auto origin = load("origin" + axis), step = load("delta" + axis),
                 index = Integer(tid, "u32");
            if constexpr (Pair)
                return Add(origin, Mul(index, step));
            else
                return EmitFloatOperation("fma.rn", {step, index, origin});
        };
        m_Coordinate = {coordinate("X", "%x"), coordinate("Y", "%y")};
        // All subsequent loop invariants must follow the coordinate setup.
        auto setup = m_Init + m_Code;
        m_Init.clear();
        m_Code.clear();
        m_Expressions.clear();
        m_Invariant = {
            m_Coordinate.X.Head, m_Coordinate.Y.Head, m_Coordinate.X.Tail, m_Coordinate.Y.Tail};
        for (const auto type : m_Program.Slots)
            m_Slots.push_back({Slot(), type == Type::ComplexNumber ? Slot() : Constant(0)});
        const auto &z = m_Slots.front();
        Move(z.X, Constant(0));
        Move(z.Y, Constant(0));
        Value start;
        auto readOrbit = [&](const Value &sample, const std::string &address) {
            // Packed complex samples use (x.head,x.tail,y.head,y.tail).
            if constexpr (Pair)
                m_Code += "ld.global.v4.f32 {" + sample.X.Head + "," + sample.X.Tail + "," +
                          sample.Y.Head + "," + sample.Y.Tail + "},[" + address + "];\n";
            else
                m_Code += "ld.global.v2." + m_FloatType + " {" + sample.X.Head + "," + sample.Y.Head +
                          "},[" + address + "];\n";
        };
        auto advance = [&](const Value &sample) {
            Move(m_Ref.X, sample.X);
            Move(m_Ref.Y, sample.Y);
        };
        if (delta) {
            m_Header += ".reg .u64 %start,%cur,%last,%failure;\n";
            m_Code += "ld.param.u64 %start,[orbit];\nld.param.u64 %last,[last];\nld.param.u64 "
                      "%failure,[failure];\nmov.u64 %cur,%start;\n";
            m_Anchor = {load("refX"), load("refY")};
            m_Ref = {Slot(), Slot()};
            m_Next = {Slot(), Slot()};
            start = {Slot(), Slot()};
            readOrbit(start, "%start");
            advance(start);
        }
        Block(m_Program.Init);
        m_Code += "setp.eq." + m_IterationType + " %p,%limit,0;\n@%p bra done;\nstep:\n";
        // z is a snapshot at step entry. The test gets a fresh reconstruction.
        if (delta) {
            m_Code += "add.u64 %cur,%cur," + sampleBytes + ";\n";
            readOrbit(m_Next, "%cur");
            m_Pixel = {Add(m_Ref.X, z.X), Add(m_Ref.Y, z.Y)};
        }
        Block(m_Program.Step);
        if (delta)
            m_Pixel = {Add(m_Next.X, z.X), Add(m_Next.Y, z.Y)};
        auto continuePredicate = Eval(m_Program.Continue).X.Head;
        if (m_Program.DefaultContinuation) {
            // Test the candidate (including the successor reference for delta programs)
            // before committing it. An ordered norm comparison rejects NaN and infinity.
            m_Code += "@!" + continuePredicate + " bra done;\nadd." + m_IterationType +
                      " %count,%count,1;\nsetp.lt." + m_IterationType + " %p,%count,%limit;\n";
        } else {
            // Explicit tests observe n before the increment and count the stopping step.
            m_Code += "add." + m_IterationType + " %count,%count,1;\nsetp.lt.and." + m_IterationType +
                      " %p,%count,%limit," + continuePredicate + ";\n";
            const auto &test = m_Program.Continue;
            if (delta || !((test.Op == "<" || test.Op == "<=") && test.Args[0].Op == "norm" &&
                           test.Args[0].Args[0].Op == "slot" && test.Args[0].Args[0].Slot == 0 &&
                           test.Args[1].Op == "literal")) {
                const auto &pixel = delta ? m_Pixel : z;
                for (const auto &component : {pixel.X.Head, pixel.Y.Head})
                    m_Code +=
                        "testp.finite." + m_FloatType + " %q," + component + ";\nand.pred %p,%p,%q;\n";
            }
        }
        if (delta) {
            m_Code += "@!%p bra done;\nsetp.eq.u64 %q,%cur,%last;\n";
            if (m_Program.Rebasable) {
                const Value rebasedDelta{Add(Sub(m_Next.X, start.X), z.X),
                                         Add(Sub(m_Next.Y, start.Y), z.Y)};
                auto smallerDelta = Test("lt", Magnitude(rebasedDelta), Magnitude(z));
                m_Code += "or.pred %q,%q," + smallerDelta + ";\n@!%q bra advance;\n";
                Move(z.X, rebasedDelta.X);
                Move(z.Y, rebasedDelta.Y);
                m_Code += "mov.u64 %cur,%start;\n";
                advance(start);
                m_Code += "bra step;\nadvance:\n";
            } else {
                m_Code +=
                    "@!%q bra advance;\natom.global.exch.b32 %a,[%failure],1;\nbra done;\nadvance:\n";
            }
            advance(m_Next);
        }
        return m_Header + setup + m_Init + m_Code + "@%p bra step;\ndone:\nst.global." +
               m_IterationType + " [%ptr],%count;\nret;\n}\n";
    }
};
} // namespace

template <typename T>
std::string
GeneratePtx(const Program &program, bool sharedSpills)
{
    if (program.Context == Section::Reference)
        throw FractalSharkSeriousException("MPIR reference programs cannot be launched as GPU kernels");
    if constexpr (std::is_same_v<T, MattDblflt>)
        if (!program.PairError.empty())
            throw FractalSharkSeriousException(program.PairError);
    return std::string(sharedSpills ? ".version 9.0\n" : ".version 8.0\n") +
           ".target sm_75\n.address_size 64\n\n" + Generator<T>(program, false).Build(sharedSpills) +
           "\n" + Generator<T>(program, true).Build(sharedSpills);
}

template std::string GeneratePtx<float>(const Program &, bool);
template std::string GeneratePtx<double>(const Program &, bool);
template std::string GeneratePtx<MattDblflt>(const Program &, bool);
} // namespace FractalShark::Formula
