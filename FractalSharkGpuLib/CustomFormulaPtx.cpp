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
struct Value {
    std::string X;
    std::string Y;
};

template <typename T> class Generator {
    static constexpr bool Wide = std::is_same_v<T, double>;
    const std::string m_F = Wide ? "f64" : "f32";
    const std::string m_I;
    const Program &m_Program;
    std::string m_Header, m_Init, m_Code;
    size_t m_Register{}, m_Label{}, m_BranchDepth{};
    std::vector<Value> m_Slots;
    // CSE is local to a basic block. Never hoist a guarded operation out
    // of its branch, even when every operand is invariant.
    std::map<std::string, std::string> m_Expressions;
    std::set<std::string> m_Invariant;

    static std::string
    K(double x)
    {
        const T rounded = static_cast<T>(x);
        if (std::isfinite(x) && !std::isfinite(rounded))
            throw FractalSharkSeriousException("Constant outside FP32 range. Select FP64.");
        // Exact PTX hex literals avoid decimal re-parsing and locale dependence.
        std::string result = Wide ? "0d" : "0f";
        auto bits = std::bit_cast<std::conditional_t<Wide, uint64_t, uint32_t>>(rounded);
        for (int shift = sizeof(T) * 8 - 4; shift >= 0; shift -= 4)
            result += "0123456789abcdef"[(bits >> shift) & 15];
        return result;
    }

    std::string
    Reg(const std::string &type)
    {
        constexpr size_t MaxRegisters = 8192;
        if (++m_Register > MaxRegisters)
            throw FractalSharkSeriousException("Formula expansion is too large");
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
    Emit(const std::string &type, const std::string &op, std::initializer_list<std::string> inputs)
    {
        std::string tail;
        bool fixed = m_BranchDepth == 0;
        for (const auto &arg : inputs) {
            tail += ", " + arg;
            if (arg.starts_with('%') && !m_Invariant.contains(arg))
                fixed = false;
        }
        auto key = op + tail;
        if (const auto it = m_Expressions.find(key); it != m_Expressions.end())
            return it->second;
        auto dest = Reg(type);
        if (fixed)
            m_Invariant.insert(dest);
        (fixed ? m_Init : m_Code) += op + " " + dest + tail + ";\n";
        m_Expressions.emplace(std::move(key), dest);
        return dest;
    }

    std::string
    F(const std::string &op, std::initializer_list<std::string> args)
    {
        return Emit(m_F, op + "." + m_F, args);
    }
    std::string
    Add(const std::string &a, const std::string &b)
    {
        return F("add.rn", {a, b});
    }
    std::string
    Sub(const std::string &a, const std::string &b)
    {
        return F("sub.rn", {a, b});
    }
    std::string
    Mul(const std::string &a, const std::string &b)
    {
        return F("mul.rn", {a, b});
    }
    std::string
    Div(const std::string &a, const std::string &b)
    {
        return F("div.rn", {a, b});
    }
    std::string
    Neg(const std::string &a)
    {
        return F("neg", {a});
    }
    std::string
    Abs(const std::string &a)
    {
        return F("abs", {a});
    }
    std::string
    Test(const std::string &op, const std::string &a, const std::string &b)
    {
        return Emit("pred", "setp." + op + "." + m_F, {a, b});
    }
    std::string
    Choose(const std::string &p, const std::string &yes, const std::string &no)
    {
        return F("selp", {yes, no, p});
    }
    std::string
    Round(const std::string &mode, const std::string &x)
    {
        return F("cvt." + mode + "." + m_F, {x});
    }
    std::string
    Norm(const Value &v)
    {
        return Add(Mul(v.X, v.X), Mul(v.Y, v.Y));
    }
    Value
    Scalar(const std::string &x)
    {
        return {x, K(0)};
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
        const auto scale = F("max", {Abs(b.X), Abs(b.Y)});
        const Value d{Div(b.X, scale), Div(b.Y, scale)};
        const auto v = Product({Div(a.X, scale), Div(a.Y, scale)}, {d.X, Neg(d.Y)});
        return {Div(v.X, Norm(d)), Div(v.Y, Norm(d))};
    }
    std::string
    Magnitude(const Value &a)
    {
        const auto hi = F("max", {Abs(a.X), Abs(a.Y)});
        const auto r = Div(F("min", {Abs(a.X), Abs(a.Y)}), hi);
        return Choose(Test("eq", hi, K(0)), K(0), Mul(hi, F("sqrt.rn", {Add(K(1), Mul(r, r))})));
    }
    Value
    Root(const Value &a)
    {
        // Principal square root: compute the larger component first. Recover
        // the other from 2*u*v=y to avoid cancellation near the real axis.
        // Normalize first so |a|+|x| cannot overflow and magnitude does
        // not underflow for a tiny input. At zero use unit scale.
        const auto hi = F("max", {Abs(a.X), Abs(a.Y)});
        const auto zero = Test("eq", hi, K(0));
        const auto scale = Choose(zero, K(1), hi);
        const Value unit{Div(a.X, scale), Div(a.Y, scale)};
        const auto square = Mul(K(0.5), Add(F("sqrt.rn", {Norm(unit)}), Abs(unit.X)));
        const auto t = Mul(F("sqrt.rn", {scale}), F("sqrt.rn", {square}));
        auto u = Choose(zero, K(0), Div(Abs(a.Y), Add(t, t)));
        auto positive = Test("ge", a.X, K(0));
        return {Choose(positive, t, u), F("copysign", {a.Y, Choose(positive, u, t)})};
    }

    // PTX provides transcendental approximations only for f32. For f64
    // retain double precision through reduction, polynomials and reconstruction.
    std::string
    Trig(const std::string &op, const std::string &x)
    {
        std::string s, c;
        if constexpr (!Wide) {
            s = F("sin.approx", {x});
            c = F("cos.approx", {x});
        } else {
            // Round x/(pi/2) to the nearest quadrant. Split pi/2 into the
            // nearest double and its residual to keep small remainders accurate.
            const auto q = Round("rni", Mul(x, K(2 / std::numbers::pi)));
            auto r = F("fma.rn", {q, K(-std::numbers::pi / 2), x});
            r = F("fma.rn", {q, K(-6.123233995736765886e-17), r});
            const auto r2 = Mul(r, r);
            // Horner series on [-pi/4,pi/4] through degrees 17 and 18.
            auto sp = K(1), cp = K(1);
            for (int i = 18; i >= 2; i -= 2) {
                cp = Sub(K(1), Mul(Mul(r2, K(1.0 / (i * (i - 1)))), cp));
                if (i <= 16)
                    sp = Sub(K(1), Mul(Mul(r2, K(1.0 / (i * (i + 1)))), sp));
            }
            sp = Mul(sp, r);
            const auto quadrant = Sub(q, Mul(K(4), Round("rmi", Mul(q, K(0.25)))));
            const auto odd =
                Test("eq", Sub(quadrant, Mul(K(2), Round("rmi", Mul(quadrant, K(0.5))))), K(1));
            s = Choose(odd, cp, sp);
            c = Choose(odd, sp, cp);
            s = Choose(Test("ge", quadrant, K(2)), Neg(s), s);
            c = Choose(Test("lt", Abs(Sub(quadrant, K(1.5))), K(1)), Neg(c), c);
            // Beyond this range quadrant selection loses significant bits.
            const auto valid = Test("le", Abs(x), K(0x1p48));
            const auto nan = K(std::numeric_limits<double>::quiet_NaN());
            s = Choose(valid, s, nan);
            c = Choose(valid, c, nan);
        }
        return op == "sin" ? s : op == "cos" ? c : Div(s, c);
    }
    std::string
    Exp2(const std::string &x)
    {
        if constexpr (!Wide) {
            return F("ex2.approx", {x});
        } else {
            // Split 2^x into two exact normal powers of two and exp(r), where
            // |r| <= ln(2)/2. Splitting handles subnormals and x near 1024.
            const auto n = Round("rni", F("min", {K(1024), F("max", {x, K(-1075)})}));
            const auto r = Mul(Sub(x, n), K(std::numbers::ln2));
            auto p = K(1);
            for (int i = 14; i > 0; --i)
                p = Add(K(1), Mul(Mul(r, K(1.0 / i)), p));
            auto scale = [&](const std::string &e) {
                auto biased = Emit("u64", "cvt.rzi.u64.f64", {Add(e, K(1023))});
                return Emit("f64", "mov.b64", {Emit("b64", "shl.b64", {biased, "52"})});
            };
            auto half = Round("rni", Mul(n, K(0.5)));
            const auto result = Mul(Mul(p, scale(half)), scale(Sub(n, half)));
            return Choose(
                Test("ge", x, K(1024)), K(INFINITY), Choose(Test("le", x, K(-1075)), K(0), result));
        }
    }
    std::string
    Log2(const std::string &x)
    {
        if constexpr (!Wide) {
            return F("lg2.approx", {x});
        } else {
            // Normalize positive subnormals before extracting the biased exponent.
            // For m in [sqrt(1/2),sqrt(2)], log(m)=2*atanh((m-1)/(m+1)).
            auto tiny = Test("lt", x, K(0x1p-1022));
            auto bits = Emit("b64", "mov.b64", {Choose(tiny, Mul(x, K(0x1p54)), x)});
            auto e = Emit("f64", "cvt.rn.f64.u64", {Emit("u64", "shr.u64", {bits, "52"})});
            e = Sub(e, Choose(tiny, K(1077), K(1023)));
            auto fraction = Emit("b64", "and.b64", {bits, "0xfffffffffffff"});
            auto m = Emit("f64", "mov.b64", {Emit("b64", "or.b64", {fraction, "0x3ff0000000000000"})});
            auto large = Test("gt", m, K(std::numbers::sqrt2));
            m = Choose(large, Mul(m, K(0.5)), m);
            e = Choose(large, Add(e, K(1)), e);
            auto t = Div(Sub(m, K(1)), Add(m, K(1)));
            auto p = K(1.0 / 23);
            for (int i = 21; i > 0; i -= 2)
                p = Add(K(1.0 / i), Mul(Mul(t, t), p));
            auto val = Add(e, Mul(K(2 * std::numbers::log2e), Mul(t, p)));
            val = Choose(Test("eq", x, K(INFINITY)), x, val);
            return Choose(Test("gt", x, K(0)), val, Choose(Test("eq", x, K(0)), K(-INFINITY), K(NAN)));
        }
    }
    Value
    Power(const Value &a, const Value &b, const Expression &exponent, bool complex)
    {
        if (exponent.Op == "literal" && std::trunc(exponent.Literal) == exponent.Literal &&
            std::abs(exponent.Literal) <= 64) {
            int n = static_cast<int>(std::abs(exponent.Literal));
            Value base = a, result = Scalar(K(1));
            bool first = true;
            while (n) {
                if (n & 1) {
                    result = first     ? base
                             : complex ? Product(result, base)
                                       : Scalar(Mul(result.X, base.X));
                    first = false;
                }
                n >>= 1;
                if (n)
                    base = complex ? Product(base, base) : Scalar(Mul(base.X, base.X));
            }
            if (exponent.Literal < 0)
                return complex ? Quotient(Scalar(K(1)), result) : Scalar(Div(K(1), result.X));
            return result;
        }
        auto v = Exp2(Mul(Log2(Abs(a.X)), b.X));
        auto odd = Test("ne", Mul(K(2), Round("rni", Mul(b.X, K(0.5)))), b.X);
        auto negative = Choose(Test("eq", b.X, Round("rni", b.X)), Choose(odd, Neg(v), v), K(NAN));
        return Scalar(Choose(Test("eq", b.X, K(0)), K(1), Choose(Test("lt", a.X, K(0)), negative, v)));
    }

    // Keep d intact when x+d rounds to x. Across a fold the correction
    // is +/- (2*x+d), arranged to avoid overflow in the intermediate sum.
    std::string
    DiffAbs(const std::string &x, const std::string &d)
    {
        auto sum = Add(x, d);
        auto positive = Test("ge", x, K(0));
        auto stays = Test("ge", sum, K(0));
        auto crossing = Add(x, sum);
        return Choose(positive, Choose(stays, d, Neg(crossing)), Choose(stays, crossing, Neg(d)));
    }

    Value
    Eval(const Expression &expr)
    {
        const auto &op = expr.Op;
        if (op == "literal")
            return Scalar(K(expr.Literal));
        if (op == "slot")
            return m_Slots[expr.Slot];
        if (op == "z")
            return {"%zx", "%zy"};
        if (op == "ref")
            return {"%rx", "%ry"};
        if (op == "refnext")
            return {"%nx", "%ny"};
        if (op == "refc")
            return {"%rcx", "%rcy"};
        if (op == "dc")
            return {"%cx", "%cy"};
        if (op == "pixel")
            return {"%cx", "%cy"};
        if (op == "index")
            return Scalar(Emit(m_F, "cvt.rn." + m_F + "." + m_I, {"%count"}));
        const auto a = Eval(expr.Args.front());
        const bool complex = expr.Result == Type::ComplexNumber;
        if (op == "&&" || op == "||") {
            auto dest = Reg("pred"), done = Label();
            m_Code += "mov.pred " + dest + ", " + a.X + ";\n@" + (op == "&&" ? "!" : "") + dest +
                      " bra " + done + ";\n";
            ++m_BranchDepth;
            auto rhs = Eval(expr.Args[1]);
            --m_BranchDepth;
            m_Code += "mov.pred " + dest + ", " + rhs.X + ";\n" + done + ":\n";
            m_Expressions.clear();
            return Scalar(dest);
        }
        if (op == "!")
            return Scalar(Emit("pred", "not.pred", {a.X}));
        if (op == "neg")
            return {Neg(a.X), complex ? Neg(a.Y) : K(0)};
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
            return {a.X, complex ? Neg(a.Y) : K(0)};
        if (op == "abs")
            return {Abs(a.X), complex ? Abs(a.Y) : K(0)};
        if (op == "sqr")
            return complex ? Product(a, a) : Scalar(Mul(a.X, a.X));
        if (op == "sqrt")
            return complex ? Root(a) : Scalar(F("sqrt.rn", {a.X}));
        if (op == "sin" || op == "cos" || op == "tan")
            return Scalar(Trig(op, a.X));
        if (op == "exp2" || op == "exp")
            return Scalar(Exp2(op == "exp2" ? a.X : Mul(a.X, K(std::numbers::log2e))));
        if (op == "log2")
            return Scalar(Log2(a.X));
        if (op == "log" || op == "log10")
            return Scalar(Mul(
                Log2(a.X), K(op == "log" ? std::numbers::ln2 : std::numbers::ln2 / std::numbers::ln10)));
        if (op == "floor" || op == "ceil" || op == "round")
            return Scalar(Round(op == "floor" ? "rmi" : op == "ceil" ? "rpi" : "rni", a.X));

        const auto b = Eval(expr.Args.at(1));
        if (op == "diffabs")
            return {DiffAbs(a.X, b.X), complex ? DiffAbs(a.Y, b.Y) : K(0)};
        if (op == "pair")
            return {a.X, b.X};
        if (op == "+")
            return {Add(a.X, b.X), complex ? Add(a.Y, b.Y) : K(0)};
        if (op == "-")
            return {Sub(a.X, b.X), complex ? Sub(a.Y, b.Y) : K(0)};
        if (op == "*") {
            if (expr.Args[1].Result == Type::Real)
                return {Mul(a.X, b.X), complex ? Mul(a.Y, b.X) : K(0)};
            if (expr.Args[0].Result == Type::Real)
                return {Mul(a.X, b.X), Mul(a.X, b.Y)};
            return Product(a, b);
        }
        if (op == "/") {
            if (expr.Args[1].Result == Type::Real)
                return {Div(a.X, b.X), complex ? Div(a.Y, b.X) : K(0)};
            return Quotient(a, b);
        }
        if (op == "pow")
            return Power(a, b, expr.Args[1], complex);
        if (op == "min" || op == "max")
            return Scalar(F(op, {a.X, b.X}));
        if (op == "clamp")
            return Scalar(F("min", {F("max", {a.X, b.X}), Eval(expr.Args[2]).X}));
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
            auto v = Eval(statement.Value);
            if (statement.Value.Result == Type::Predicate) {
                const auto other = Label(), done = Label();
                m_Code += "@!" + v.X + " bra " + other + ";\n";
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
                if (v.Y == dest.X)
                    v.Y = F("mov", {v.Y});
                m_Code += "mov." + m_F + " " + dest.X + ", " + v.X + ";\n";
                if (dest.Y != K(0))
                    m_Code += "mov." + m_F + " " + dest.Y + ", " + v.Y + ";\n";
            }
            m_Expressions.clear();
        }
    }

public:
    Generator(const Program &program, bool wideCounter)
        : m_I(wideCounter ? "u64" : "u32"), m_Program(program)
    {
    }

    std::string
    Build()
    {
        // CUDA owns launch geometry and passes padded pitch in elements.
        // All address arithmetic after the two-dimensional bounds check is 64 bit.
        const bool delta = m_Program.Context == Section::Delta;
        const auto stride = std::to_string(2 * sizeof(T));
        const auto extra = delta ? ", .param .u64 orbit, .param .u64 last, .param ." + m_F +
                                       " refX, .param ." + m_F + " refY, .param .u64 failure"
                                 : "";
        m_Header = ".visible .entry formula" + m_I.substr(1) +
                   "(.param .u64 outputPtr, .param .u32 width, .param .u32 height, .param .u32 pitch, "
                   ".param ." +
                   m_F + " originX, .param ." + m_F + " originY, .param ." + m_F + " deltaX, .param ." +
                   m_F + " deltaY, .param ." + m_I + " limit" + extra +
                   ") {\n"
                   ".reg .u32 %x,%y,%w,%h,%pitch,%a,%b;\n.reg .u64 %offset,%ptr;\n.reg .pred %p,%q;\n"
                   ".reg ." +
                   m_I + " %count,%limit;\n.reg ." + m_F + " %cx,%cy,%dx,%dy,%tx,%ty;\n";
        const std::string setup = R"(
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
                                  (m_I == "u32" ? "2" : "3") +
                                  ";\nadd.u64 %ptr,%ptr,%offset;\n"
                                  "ld.param." +
                                  m_I + " %limit,[limit];\nmov." + m_I +
                                  " %count,0;\n"
                                  "ld.param." +
                                  m_F + " %cx,[originX];\nld.param." + m_F +
                                  " %cy,[originY];\n"
                                  "ld.param." +
                                  m_F + " %dx,[deltaX];\nld.param." + m_F +
                                  " %dy,[deltaY];\n"
                                  "cvt.rn." +
                                  m_F + ".u32 %tx,%x;\ncvt.rn." + m_F +
                                  ".u32 %ty,%y;\n"
                                  "fma.rn." +
                                  m_F + " %cx,%dx,%tx,%cx;\nfma.rn." + m_F + " %cy,%dy,%ty,%cy;\n";
        m_Invariant = {"%cx", "%cy"};
        for (const auto type : m_Program.Slots)
            m_Slots.push_back({Reg(m_F), type == Type::ComplexNumber ? Reg(m_F) : K(0)});
        const auto &z = m_Slots.front();
        m_Code =
            "mov." + m_F + " " + z.X + "," + K(0) + ";\nmov." + m_F + " " + z.Y + "," + K(0) + ";\n";
        if (delta) {
            m_Header += ".reg .u64 %start,%cur,%last,%failure;\n.reg ." + m_F +
                        " %rx,%ry,%nx,%ny,%sx,%sy,%rcx,%rcy,%zx,%zy;\n";
            m_Code += "ld.param.u64 %start,[orbit];\nld.param.u64 %last,[last];\nld.param.u64 "
                      "%failure,[failure];\n"
                      "ld.param." +
                      m_F + " %rcx,[refX];\nld.param." + m_F +
                      " %rcy,[refY];\n"
                      "mov.u64 %cur,%start;\nld.global.v2." +
                      m_F +
                      " {%sx,%sy},[%start];\n"
                      "mov." +
                      m_F + " %rx,%sx;\nmov." + m_F + " %ry,%sy;\n";
        }
        Block(m_Program.Init);
        m_Code += "setp.eq." + m_I + " %p,%limit,0;\n@%p bra done;\nstep:\n";
        // The pixel snapshot is immutable throughout the handwritten step.
        // After advancing dz, the continue predicate sees the new pixel.
        const auto reconstruct = [&](const std::string &x, const std::string &y) {
            m_Code += "add.rn." + m_F + " %zx," + x + "," + z.X + ";\nadd.rn." + m_F + " %zy," + y +
                      "," + z.Y + ";\n";
            m_Expressions.clear();
        };
        if (delta) {
            m_Code += "add.u64 %cur,%cur," + stride + ";\nld.global.v2." + m_F + " {%nx,%ny},[%cur];\n";
            reconstruct("%rx", "%ry");
        }
        Block(m_Program.Step);
        if (delta)
            reconstruct("%nx", "%ny");
        const auto keep = Eval(m_Program.Continue).X;
        m_Code +=
            "add." + m_I + " %count,%count,1;\nsetp.lt.and." + m_I + " %p,%count,%limit," + keep + ";\n";
        // A bounded norm comparison already rejects NaN and infinity.
        const auto &test = m_Program.Continue;
        if (delta || !((test.Op == "<" || test.Op == "<=") && test.Args[0].Op == "norm" &&
                       test.Args[0].Args[0].Op == "slot" && test.Args[0].Args[0].Slot == 0 &&
                       test.Args[1].Op == "literal")) {
            for (const auto &component :
                 {delta ? std::string("%zx") : z.X, delta ? std::string("%zy") : z.Y})
                m_Code += "testp.finite." + m_F + " %q," + component + ";\nand.pred %p,%p,%q;\n";
        }
        if (delta) {
            // Only a pixel that needs another step can exhaust the sequence.
            // Keep the pixel counter independent from the reference cursor.
            m_Code += "@!%p bra done;\nsetp.eq.u64 %q,%cur,%last;\n";
            if (m_Program.Rebasable) {
                const Value restart{Add(Sub("%nx", "%sx"), z.X), Add(Sub("%ny", "%sy"), z.Y)};
                auto smaller = Test("lt", Magnitude(restart), Magnitude(z));
                m_Code += "or.pred %q,%q," + smaller +
                          ";\n@!%q bra advance;\n"
                          "mov." +
                          m_F + " " + z.X + "," + restart.X + ";\nmov." + m_F + " " + z.Y + "," +
                          restart.Y +
                          ";\n"
                          "mov.u64 %cur,%start;\nmov." +
                          m_F + " %rx,%sx;\nmov." + m_F + " %ry,%sy;\nbra step;\nadvance:\n";
            } else {
                m_Code +=
                    "@!%q bra advance;\natom.global.exch.b32 %a,[%failure],1;\nbra done;\nadvance:\n";
            }
            m_Code += "mov." + m_F + " %rx,%nx;\nmov." + m_F + " %ry,%ny;\n";
        }
        return m_Header + setup + m_Init + m_Code + "@%p bra step;\ndone:\nst.global." + m_I +
               " [%ptr],%count;\nret;\n}\n";
    }
};
} // namespace

template <typename T>
std::string
GeneratePtx(const Program &program)
{
    if (program.Context == Section::Reference)
        throw FractalSharkSeriousException("MPIR reference programs cannot be launched as GPU kernels");
    return ".version 8.0\n.target sm_75\n.address_size 64\n\n" + Generator<T>(program, false).Build() +
           Generator<T>(program, true).Build();
}

template std::string GeneratePtx<float>(const Program &);
template std::string GeneratePtx<double>(const Program &);
} // namespace FractalShark::Formula
