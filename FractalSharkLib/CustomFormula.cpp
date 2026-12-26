#include "stdafx.h"
#include "CustomFormula.h"
#include "Exceptions.h"
#include "PixelEscape.h"
#include "PointZoomBBConverter.h"
#include "RenderAlgorithm.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <utility>

namespace FractalShark::Formula {

namespace {
constexpr std::string_view Guide =
    R"(; c or pixel = coordinate, z = current value, n = steps already taken
; Before ':' runs once per pixel. Otherwise z starts at 0.
; Write a step (even just z^2 + c). Last comparison means continue
; after this step. Default is |z| < 4. Use commas or new lines.
; Only explicit tests count the stopping step.
; |z| = squared magnitude, cabs(z) = magnitude, abs(z) folds both parts.
; + - * / ^   pi e   (x,y)   real imag flip conj sqr sqrt pow
; Complex powers take integer constants. Real functions (angles in radians)
; sin cos tan exp exp2 log log2 log10 floor ceil round min max clamp
; if (test) ... elseif (test) ... else ... endif   < <= > >= == != && || !
; 2x32 uses integer literal powers (-64..64) and has no trig, exp or logs.
; Use ; or // for comments. Try the Examples menu.

)";
constexpr Example Samples[] = {
    {"Mandelbrot", "z = 0:\nz = z^2 + c", "dz = 0:\ndz = dz*(2*ref + dz) + dc"},
    {"Julia", "z = pixel:\nz = z^2 + (-0.8, 0.156)", "dz = dc:\ndz = dz*(2*ref + dz)"},
    {"Burning Ship", "abs(z)^2 + c", "q = diffabs(ref, dz)\ndz = q*(2*abs(ref) + q) + dc"},
    {"Tricorn", "conj(z)^2 + c", "dz = conj(dz*(2*ref + dz)) + dc"},
    {"Cubic", "pow(z, 3) + c", "dz = dz*(3*ref^2 + dz*(3*ref + dz)) + dc"},
    {"Quartic", "z^4 + c", "q = dz*(2*ref + dz)\ndz = q*(2*ref^2 + q) + dc"},
    {"Buffalo", "abs(z^2) + c", "dz = diffabs(ref^2, dz*(2*ref + dz)) + dc"},
    {"Celtic", "w = z^2\nz = abs(real(w)) + flip(imag(w)) + c"},
    {"Square root", "sqrt(z^4 + c)"},
    {"Sine", "z = (sin(real(z)), sin(imag(z))) + c"},
    {"Barnsley",
     "z = c:\nif (real(z) >= 0)\n  z = (z - 1)*c\nelse\n  z = (z + 1)*c\nendif\n|z| <= 4",
     R"(dz = dc:
; Pixel and reference can choose opposite branches.
refshift = 1, pixelshift = 1
if (real(ref) >= 0)
    refshift = -1
endif
if (real(z) >= 0)
    pixelshift = -1
endif
dz = (dz + (pixelshift-refshift))*refc + (ref+pixelshift+dz)*dc
|z| <= 4)"},
    {"Manowar", "z = pixel, z1 = pixel:\nt = z\nz = z*z + z1 + c\nz1 = t\n|z| <= 4"},
    {"Newton", "z = pixel:\nw = z\nz = z - (z^3 - 1)/(3*z^2)\n|z - w| > 0.0000001"},
    {"Blaschke Beast Julia", R"(; Blaschke Beast Julia (pauldelbrot, Fractal Forums Two)
; Try changing r. The other parameters come from post #7.
z = pixel, r = (0.2,0.25), s = -3
b = (0.1,0.2), d = (-0.2,0.3)
theta = pi*(sqrt(5)-1), a = (cos(theta),sin(theta)):
w = z
; f = num/den. Combine both reciprocals to avoid poles of f.
num = a*z^2*(z-r)*(z-s)
den = (1-r*z)*(1-s*z)
t = num + b*den
z = t/(den + d*t)
; Continue until the orbit settles at a fixed point.
|z-w| > 1e-8)"},
};

struct Token {
    std::string Text;
    size_t Offset;
    std::optional<double> Number{};
};

std::string
Diagnostic(Section context, std::string_view source, size_t offset, std::string_view message)
{
    const auto before = source.substr(0, offset);
    const auto line = 1 + std::count(before.begin(), before.end(), '\n');
    const auto column = offset - before.rfind('\n');
    const std::string section = context == Section::Reference ? "[reference] "
                                : context == Section::Delta   ? "[delta] "
                                                              : "";
    return (section + "Line " + std::to_string(line) + ", column " + std::to_string(column) + " - " +
            std::string(message));
}

[[noreturn]] void
Fail(Section context, std::string_view source, size_t offset, std::string_view message)
{
    throw FractalSharkSeriousException(Diagnostic(context, source, offset, message));
}

bool
Letter(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool
Digit(char c)
{
    return c >= '0' && c <= '9';
}

std::vector<Token>
Lex(std::string_view src, Section context)
{
    std::vector<Token> tokens;
    for (size_t at = 0; at < src.size();) {
        const size_t start = at;
        const char ch = src[at++];
        if (ch == ' ' || ch == '\t' || ch == '\r')
            continue;
        if (ch == ';' || src.substr(start, 2) == "//") {
            while (at < src.size() && src[at] != '\n')
                ++at;
            continue;
        }
        if (Letter(ch)) {
            while (at < src.size() && (Letter(src[at]) || Digit(src[at])))
                ++at;
            std::string name{src.substr(start, at - start)};
            for (char &c : name)
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c + ('a' - 'A'));
            tokens.push_back({std::move(name), start});
        } else if (Digit(ch) || ch == '.') {
            double number{};
            const auto result = std::from_chars(src.data() + start, src.data() + src.size(), number);
            // from_chars locates the token. MPIR reads its digits directly,
            // even for literals outside the range of a native double. Bound
            // decimal exponents to keep conversion within MPIR's signed range.
            if (context == Section::Reference && result.ec == std::errc::result_out_of_range) {
                const auto literal = src.substr(start, result.ptr - src.data() - start);
                const auto e = literal.find_first_of("eE");
                if (e != literal.npos) {
                    auto digits = literal.substr(e + 1);
                    if (digits.starts_with('-') || digits.starts_with('+'))
                        digits.remove_prefix(1);
                    unsigned magnitude{};
                    constexpr unsigned maxExponent = 1'000'000;
                    if (std::from_chars(digits.data(), digits.data() + digits.size(), magnitude).ec !=
                            std::errc{} ||
                        magnitude > maxExponent)
                        Fail(context, src, start, "Reference decimal exponent too large");
                }
                // Out-of-range constants cannot serve as integer exponents.
                number = std::numeric_limits<double>::quiet_NaN();
            } else if (result.ec != std::errc{} || !std::isfinite(number))
                Fail(context, src, start, "Expected a finite number");
            at = result.ptr - src.data();
            tokens.push_back({std::string(src.substr(start, at - start)), start, number});
        } else {
            const auto pair = src.substr(start, 2);
            if (pair == "&&" || pair == "||" || pair == "<=" || pair == ">=" || pair == "==" ||
                pair == "!=")
                ++at;
            else if (std::string_view{"\n,:()+-*/^=!<>|"}.find(ch) == std::string_view::npos)
                Fail(context, src, start, "Unexpected character");
            tokens.push_back({std::string(src.substr(start, at - start)), start});
        }
    }
    tokens.push_back({"", src.size()});
    return tokens;
}

Expression
Literal(double value)
{
    return {"literal", Type::Real, {}, value};
}

// Bounded recursive descent. The expression tree is also the typed input to
// code generation. A separate tree-depth bound covers long left-associative chains.
constexpr size_t MaxDepth = 48;
constexpr size_t MaxOperations = 512;
constexpr size_t MaxSlots = 64;
constexpr size_t MaxBranches = 16;

class Parser {
public:
    Parser(std::string_view source, Section context) : m_Source(source), m_Tokens(Lex(source, context))
    {
        m_Program.Context = context;
        m_Names.emplace(Target(), 0);
    }
    bool
    Delta() const
    {
        return m_Program.Context == Section::Delta;
    }
    std::string
    Target() const
    {
        return Delta() ? "dz" : "z";
    }

    Program
    Run()
    {
        if (std::any_of(
                m_Tokens.begin(), m_Tokens.end(), [](const Token &t) { return t.Text == ":"; })) {
            Statements(m_Program.Init, 0, false);
            Require(":");
        }
        m_InitSlots = m_Program.Slots.size();
        Statements(m_Program.Step, 0, true);
        if (!Peek().Text.empty())
            Error("Unexpected '" + Peek().Text + "'");
        if (!m_HasStep)
            Error("Assign " + Target() + " or write an iteration expression");
        if (m_Program.Context != Section::Reference && m_Program.Continue.Op.empty()) {
            Expression norm{"norm", Type::Real, {{Delta() ? "z" : "slot", Type::ComplexNumber}}};
            m_Program.DefaultContinuation = true;
            m_Program.Continue = {"<", Type::Predicate, {std::move(norm), Literal(PixelBailoutSquared)}};
        }
        return std::move(m_Program);
    }

private:
    std::string_view m_Source;
    std::vector<Token> m_Tokens;
    size_t m_Pos{};
    size_t m_Operations{};
    Program m_Program;
    bool m_HasStep{};
    std::map<std::string, size_t> m_Names;
    size_t m_InitSlots{};

    const Token &
    Peek() const
    {
        return m_Tokens[m_Pos];
    }
    [[noreturn]] void
    Error(const std::string &why) const
    {
        Fail(m_Program.Context, m_Source, Peek().Offset, why);
    }
    bool
    Eat(std::string_view token)
    {
        if (Peek().Text != token)
            return false;
        ++m_Pos;
        return true;
    }
    void
    Require(const std::string &token)
    {
        if (!Eat(token))
            Error("Expected '" + token + "'");
    }
    void
    Separate()
    {
        while (Eat("\n") || Eat(",")) {
        }
    }
    bool
    AtEnd() const
    {
        const auto &t = Peek().Text;
        return t.empty() || t == ":" || t == "else" || t == "elseif" || t == "endif";
    }

    // Only names established on every path can be read afterwards. Reusing
    // outer slots in either arm implements persistence without implicit zeroes.
    Statement
    Branch(size_t depth, bool step)
    {
        if (depth >= MaxBranches)
            Error("Too many nested conditionals");
        Require("(");
        Statement branch{ParseValue(0, 0)};
        if (branch.Value.Result != Type::Predicate)
            Error("Expected an if comparison");
        Require(")");
        const auto before = m_Names;
        Statements(branch.Then, depth + 1, step);
        m_Names = before;
        if (Eat("elseif")) {
            branch.Else.push_back(Branch(depth + 1, step));
        } else {
            if (Eat("else"))
                Statements(branch.Else, depth + 1, step);
            Require("endif");
        }
        m_Names = before;
        return branch;
    }

    void
    Statements(std::vector<Statement> &out, size_t depth, bool step)
    {
        Separate();
        while (!AtEnd()) {
            if (++m_Operations > MaxOperations)
                Error("Too many operations");
            if (Eat("if")) {
                out.push_back(Branch(depth, step));
            } else {
                std::string name = Target();
                const bool assignment =
                    Letter(Peek().Text.front()) && !Peek().Number && m_Tokens[m_Pos + 1].Text == "=";
                if (assignment) {
                    name = Peek().Text;
                    if (name == "pixel" || name == "c" || name == "n" || name == "pi" || name == "e" ||
                        (Delta() && (name == "ref" || name == "refnext" || name == "refc" ||
                                     name == "dc" || name == "z")))
                        Error("Cannot assign a built-in constant");
                    m_Pos += 2;
                }
                auto value = ParseValue(0, 0);
                if (value.Result == Type::Predicate) {
                    if (assignment || !step || depth != 0)
                        Error("Unexpected comparison");
                    m_Program.Continue = std::move(value);
                    Separate();
                    if (!Peek().Text.empty())
                        Error("Continue test must be last");
                    return;
                }
                if (name == Target() && step)
                    m_HasStep = true;
                auto [it, added] = m_Names.emplace(name, m_Program.Slots.size());
                if (added) {
                    if (m_Program.Slots.size() >= MaxSlots)
                        Error("Too many variables");
                    m_Program.Slots.push_back(value.Result);
                }
                if (m_Program.Slots[it->second] == Type::Real && value.Result == Type::ComplexNumber)
                    Error("Initialize a complex variable with (0,0)");
                // A carried auxiliary slot cannot be reconstructed on rebase.
                if (step && it->second && it->second < m_InitSlots)
                    m_Program.Rebasable = false;
                out.push_back({std::move(value), it->second});
            }
            if (!AtEnd() && Peek().Text != "\n" && Peek().Text != ",")
                Error("Expected a new line or comma");
            Separate();
        }
    }

    static int
    Priority(std::string_view op)
    {
        if (op == "||")
            return 1;
        if (op == "&&")
            return 2;
        if (op == "==" || op == "!=" || op == "<" || op == ">" || op == "<=" || op == ">=")
            return 3;
        if (op == "+" || op == "-")
            return 4;
        if (op == "*" || op == "/")
            return 5;
        if (op == "^")
            return 7;
        return -1;
    }

    Expression
    ParseValue(int minimum, size_t depth)
    {
        if (++m_Operations > MaxOperations || depth >= MaxDepth)
            Error("Expression too complex");
        auto lhs = Atom(depth + 1);
        while (Priority(Peek().Text) >= minimum) {
            const auto op = m_Tokens[m_Pos++];
            const int priority = Priority(op.Text);
            auto rhs = ParseValue(priority + (op.Text == "^" ? 0 : 1), depth + 1);
            std::vector<Expression> args;
            args.push_back(std::move(lhs));
            args.push_back(std::move(rhs));
            lhs = Make(op, std::move(args));
        }
        return lhs;
    }

    Expression
    Atom(size_t depth)
    {
        const auto token = Peek();
        if (token.Text.empty())
            Error("Expected expression");
        ++m_Pos;
        if (token.Number) {
            auto result = Literal(*token.Number);
            result.Decimal = token.Text;
            const auto single = static_cast<float>(*token.Number);
            if (*token.Number != 0 && !std::isnormal(single))
                m_Program.NeedsWideRange = true;
            return result;
        }
        const auto &name = token.Text;
        if (name == "+" || name == "-" || name == "!") {
            auto arg = ParseValue(6, depth);
            if ((arg.Result == Type::Predicate) != (name == "!"))
                Fail(m_Program.Context, m_Source, token.Offset, "Invalid unary operand");
            if (name == "+")
                return arg;
            if (arg.Op == "literal") {
                arg.Literal = -arg.Literal;
                if (!arg.Decimal.empty()) {
                    if (arg.Decimal.front() == '-')
                        arg.Decimal.erase(0, 1);
                    else
                        arg.Decimal.insert(0, 1, '-');
                }
                return arg;
            }
            const auto level = arg.Depth + 1;
            return {name == "-" ? "neg" : "!", arg.Result, {std::move(arg)}, 0, 0, level};
        }
        if (name == "|") {
            auto arg = ParseValue(0, depth);
            Require("|");
            if (arg.Result == Type::Predicate)
                Error("Expected numeric value");
            return {"norm", Type::Real, {std::move(arg)}};
        }
        if (name == "(" || (Letter(name.front()) && Eat("("))) {
            std::vector<Expression> args;
            do {
                if (args.size() == 3)
                    Error("Too many function arguments");
                args.push_back(ParseValue(0, depth));
            } while (Eat(","));
            Require(")");
            if (name == "(" && args.size() == 1)
                return std::move(args.front());
            return Make(token, std::move(args));
        }
        if (Delta() &&
            (name == "z" || name == "ref" || name == "refnext" || name == "refc" || name == "dc")) {
            if (!m_InitSlots && (name == "z" || name == "refnext"))
                Fail(m_Program.Context,
                     m_Source,
                     token.Offset,
                     "Use ref and dz during delta initialization");
            return {name, Type::ComplexNumber};
        }
        if (name == "c" || name == "pixel") {
            if (Delta())
                Fail(m_Program.Context, m_Source, token.Offset, "Use refc and dc in a delta formula");
            return {"pixel", Type::ComplexNumber};
        }
        if (m_Program.Context == Section::Reference && (name == "pi" || name == "e"))
            Fail(m_Program.Context,
                 m_Source,
                 token.Offset,
                 "Use a decimal constant in the MPIR reference");
        if (name == "n")
            return {"index", Type::Real};
        if (name == "pi")
            return Literal(std::numbers::pi_v<double>);
        if (name == "e")
            return Literal(std::numbers::e_v<double>);
        if (const auto it = m_Names.find(name); it != m_Names.end())
            return {"slot", m_Program.Slots[it->second], {}, 0, it->second};
        Fail(m_Program.Context,
             m_Source,
             token.Offset,
             "Unknown variable or missing expression: " + name);
    }

    Expression
    Make(const Token &token, std::vector<Expression> args)
    {
        auto op = token.Text;
        const auto invalid = [&](std::string_view message) {
            Fail(m_Program.Context, m_Source, token.Offset, std::string(message) + " for '" + op + "'");
        };
        const int priority = Priority(op);
        const bool logical = priority == 1 || priority == 2;
        size_t level = 1;
        bool complex = false;
        for (const auto &arg : args) {
            if ((arg.Result == Type::Predicate) != logical)
                invalid("Unexpected argument type");
            complex |= arg.Result == Type::ComplexNumber;
            level = std::max(level, arg.Depth + 1);
        }
        if (level > MaxDepth)
            invalid("Expression too deep");
        const bool pair = op == "(" || op == "complex";
        const bool power = op == "^" || op == "pow";
        const size_t arity =
            op == "clamp"
                ? 3
                : (priority > 0 || pair || power || op == "min" || op == "max" || op == "diffabs" ? 2
                                                                                                  : 1);
        if (args.size() != arity)
            invalid("Wrong number of arguments");
        Type type = complex ? Type::ComplexNumber : Type::Real;
        if (m_Program.Context == Section::Reference && priority < 0 && !pair && op != "real" &&
            op != "imag" && op != "flip" && op != "abs" && op != "conj" && op != "sqr" && op != "cabs" &&
            op != "sqrt" && !power)
            invalid("Unsupported MPIR reference operation");
        const bool generalPower =
            power && (args[1].Op != "literal" || std::trunc(args[1].Literal) != args[1].Literal ||
                      std::abs(args[1].Literal) > 64);
        if (m_Program.PairError.empty() &&
            (generalPower || op == "sin" || op == "cos" || op == "tan" || op == "exp" || op == "exp2" ||
             op == "log" || op == "log2" || op == "log10"))
            m_Program.PairError = Diagnostic(m_Program.Context,
                                             m_Source,
                                             token.Offset,
                                             "2x32 requires integer literal powers (-64 to 64) and does "
                                             "not support transcendental functions. Select Auto for '" +
                                                 op + "'.");
        if (op == "diffabs" && Delta())
            return {op, type, std::move(args), 0, 0, level};
        if (logical || priority == 3) {
            if (complex)
                invalid("Compare real components or magnitudes");
            type = Type::Predicate;
        } else if (power) {
            op = "pow";
            if ((complex || m_Program.Context == Section::Reference) &&
                (args[1].Op != "literal" || std::trunc(args[1].Literal) != args[1].Literal ||
                 std::abs(args[1].Literal) > 64))
                invalid("Complex powers require an integer literal from -64 to 64");
        } else if (pair) {
            if (complex)
                invalid("Expected two real components");
            op = "pair";
            type = Type::ComplexNumber;
        } else if (op == "real" || op == "imag" || op == "cabs") {
            type = Type::Real;
        } else if (op == "flip") {
            type = Type::ComplexNumber;
        } else if (priority < 0 && op != "sqr" && op != "abs" && op != "conj" && op != "sqrt") {
            static constexpr std::string_view functions[] = {"sin",
                                                             "cos",
                                                             "tan",
                                                             "exp",
                                                             "exp2",
                                                             "log",
                                                             "log2",
                                                             "log10",
                                                             "floor",
                                                             "ceil",
                                                             "round",
                                                             "min",
                                                             "max",
                                                             "clamp"};
            if (std::find(std::begin(functions), std::end(functions), op) == std::end(functions))
                invalid("Unknown function");
            if (complex)
                invalid("Expected real arguments");
        }
        return {std::move(op), type, std::move(args), 0, 0, level};
    }
};
} // namespace

std::span<const Example>
Examples()
{
    return Samples;
}

std::string
ExampleText(size_t index)
{
    if (index >= Examples().size())
        throw FractalSharkSeriousException("Invalid formula example");
    return std::string(Guide) + std::string(Samples[index].Body) + "\n";
}

std::string
ReadFileText(const std::filesystem::path &path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw FractalSharkSeriousException("Cannot open formula file");
    std::string text(MaxSourceBytes + 1, '\0');
    input.read(text.data(), text.size());
    if (input.bad())
        throw FractalSharkSeriousException("Cannot read formula file");
    text.resize(static_cast<size_t>(input.gcount()));
    if (text.size() > MaxSourceBytes || text.contains('\0'))
        throw FractalSharkSeriousException("Expected a text formula up to 16 KiB");
    if (text.starts_with("\xef\xbb\xbf"))
        text.erase(0, 3);
    return text;
}

Program
Parse(std::string_view source)
{
    return Parse(source, Section::Direct);
}

Program
Parse(std::string_view source, Section context)
{
    if (source.size() > MaxSourceBytes || source.contains('\0'))
        throw FractalSharkSeriousException("Expected a text formula up to 16 KiB");
    auto program = Parser(source, context).Run();
    if (context == Section::Direct)
        return program;
    // Time-dependent updates cannot restart against the first reference step.
    auto timed = [](auto &self, const Expression &e) -> bool {
        if (e.Op == "index")
            return true;
        for (const auto &arg : e.Args)
            if (self(self, arg))
                return true;
        return false;
    };
    auto check = [&](auto &self, const std::vector<Statement> &block) -> void {
        for (const auto &s : block) {
            if (timed(timed, s.Value))
                program.Rebasable = false;
            self(self, s.Then);
            self(self, s.Else);
        }
    };
    check(check, program.Step);
    return program;
}

const char *
Name(Precision precision)
{
    switch (precision) {
        case Precision::Auto:
            return "Auto";
        case Precision::Float:
            return "FP32";
        case Precision::DoubleFloat:
            return "2x32";
        case Precision::Double:
            return "FP64";
    }
    throw FractalSharkSeriousException("Unknown formula precision");
}
RenderAlgorithmEnum
Algorithm(Precision precision)
{
    switch (precision) {
        case Precision::Auto:
            return RenderAlgorithmEnum::GpuAutoCustom;
        case Precision::Float:
            return RenderAlgorithmEnum::Gpu1x32Custom;
        case Precision::DoubleFloat:
            return RenderAlgorithmEnum::Gpu2x32Custom;
        case Precision::Double:
            return RenderAlgorithmEnum::Gpu1x64Custom;
    }
    throw FractalSharkSeriousException("Unknown formula precision");
}
Precision
FromAlgorithm(RenderAlgorithmEnum algorithm)
{
    for (auto choice : Choices)
        if (Algorithm(choice) == algorithm)
            return choice;
    throw FractalSharkSeriousException("Expected a custom formula algorithm");
}

Precision
SelectPrecision(const Selection &choices,
                const PointZoomBBConverter &view,
                size_t width,
                size_t height,
                size_t antialiasing)
{
    // Test each axis independently. A reference removes the large absolute
    // center before conversion, so deltas are limited mainly by exponent range.
    const auto dx = view.GetDeltaX(width, antialiasing);
    const auto dy = view.GetDeltaY(height, antialiasing);
    auto axis =
        [&](const HighPrecision &lo, const HighPrecision &hi, const HighPrecision &step, int bits) {
            double pitch = std::abs(mpf_get_d(step.backend()));
            double bound =
                std::max(std::abs(mpf_get_d(lo.backend())), std::abs(mpf_get_d(hi.backend())));
            if (!pitch || !std::isfinite(pitch) || !std::isfinite(bound))
                return false;
            if (bits < 53 && (pitch < std::numeric_limits<float>::min() ||
                              pitch > std::numeric_limits<float>::max() ||
                              bound > std::numeric_limits<float>::max() ||
                              (choices.Perturbation && bound > std::numeric_limits<float>::max() / 2)))
                return false;
            constexpr int guardBits = 2;
            return choices.Perturbation || std::ldexp(pitch, bits - guardBits) >= bound;
        };
    auto fits = [&](int bits) {
        return axis(view.GetMinX(), view.GetMaxX(), dx, bits) &&
               axis(view.GetMinY(), view.GetMaxY(), dy, bits);
    };
    if (choices.FloatAvailable && fits(24))
        return Precision::Float;
    // Two normalized 24-bit parts provide about 47 usable bits.
    if (!choices.Perturbation && choices.PairAvailable &&
        choices.SingleToDoubleRatio >= Selection::PreferPairRatio && fits(47))
        return Precision::DoubleFloat;
    if (fits(53))
        return Precision::Double;
    throw FractalSharkSeriousException(
        choices.Perturbation
            ? "Pixel spacing exceeds FP64 delta range. Zoom out."
            : "Direct FP64 cannot resolve this view. Zoom out or use a perturbation formula.");
}

Precision
Kernel::Resolve(const PointZoomBBConverter &view, size_t width, size_t height, size_t aa) const
{
    return Requested == Precision::Auto ? SelectPrecision(m_Choices, view, width, height, aa)
                                        : Requested;
}
std::unique_ptr<Kernel>
Compile(std::string_view source, Precision precision)
{
    return std::make_unique<Kernel>(Parse(source), precision, JitOptions{}, nullptr);
}

Editor::Editor() { SelectExample(0); }

void
Editor::SelectExample(size_t index)
{
    Source = ExampleText(index);
    Path.clear();
    Reference.clear();
    Delta.clear();
    const auto &example = Samples[index];
    if (example.Delta.empty()) {
        Perturbation = false;
        return;
    }
    // Presets share their direct recurrence. Reference generation is bounded by
    // the requested length and representability, independently of the pixel test.
    Reference = R"(; Reference runs once in MPIR at c = reference point.
; z starts at 0. Use + - * / ^ sqrt sqr conj abs real imag flip cabs
; Integer powers only. Optional final test stops reference generation.
; if (test) ... elseif (test) ... else ... endif. Comments use ; or //
)";
    Reference += example.Body.substr(0, example.Body.find("\n|z|"));
    Delta = R"(; dz starts at 0. dc = pixel - refc. ref and refnext are orbit samples.
; z = ref + dz at step entry. The final test sees refnext + updated dz.
; Default is |z| < 4 (squared magnitude). n = steps taken.
; Only explicit tests count the stopping step.
; Direct math and if/elseif/else/endif available. diffabs(a,b) = abs(a+b)-abs(a).
)";
    Delta += example.Delta;
}

void
Editor::Load(std::string_view text)
{
    // Split before parsing so a work-in-progress inactive draft is harmless.
    if (text.size() > MaxSourceBytes || text.contains('\0'))
        throw FractalSharkSeriousException("Expected a text formula up to 16 KiB");
    std::string direct, reference, delta;
    std::string *current = nullptr;
    bool hasDirect = false, hasReference = false, hasDelta = false, hasPreamble = false;
    for (auto rest = text; !rest.empty();) {
        const auto end = rest.find('\n');
        auto line = rest.substr(0, end);
        rest.remove_prefix(end == rest.npos ? rest.size() : end + 1);
        auto token = line.substr(0, std::min(line.find(';'), line.find("//")));
        token.remove_prefix(std::min(token.size(), token.find_first_not_of(" \t\r")));
        token = token.substr(0, token.find_last_not_of(" \t\r") + 1);
        if (token.starts_with("[")) {
            if (hasPreamble)
                throw FractalSharkSeriousException("Unexpected formula before section header");
            auto select = [&](std::string &body, bool &seen) {
                if (seen)
                    throw FractalSharkSeriousException("Duplicate section " + std::string(token));
                current = &body;
                seen = true;
            };
            if (token == "[direct]")
                select(direct, hasDirect);
            else if (token == "[reference]")
                select(reference, hasReference);
            else if (token == "[delta]")
                select(delta, hasDelta);
            else
                throw FractalSharkSeriousException("Unknown formula section " + std::string(token));
        } else if (current) {
            current->append(line);
            if (end != rest.npos)
                *current += '\n';
        } else if (!token.empty())
            hasPreamble = true;
    }
    if (current && (!hasDirect || hasReference != hasDelta))
        throw FractalSharkSeriousException(
            "Expected [direct] with optional [reference] and [delta] pair");
    Source = current ? std::move(direct) : std::string(text);
    Reference = std::move(reference);
    Delta = std::move(delta);
    Perturbation = Perturbation && hasReference;
}

std::unique_ptr<Kernel>
Compile(const Editor &editor)
{
    return Compile(editor, JitOptions{});
}
std::unique_ptr<Kernel>
Compile(const Editor &editor, JitOptions options)
{
    if (editor.Override && (!editor.Ptx || editor.Stale() || editor.Ptx->Mode != editor.Requested))
        throw FractalSharkSeriousException("PTX is stale. Regenerate it or use the formula.");
    std::unique_ptr<ReferenceProgram> reference;
    if (editor.Perturbation) {
        if (editor.Reference.empty() || editor.Delta.empty())
            throw FractalSharkSeriousException(
                "Perturbation requires both reference and delta formulas");
        reference = std::make_unique<ReferenceProgram>();
        reference->Source = editor.Reference;
        reference->Code = Parse(editor.Reference, Section::Reference);
    }
    auto program = editor.Perturbation ? Parse(editor.Delta, Section::Delta) : Parse(editor.Source);
    if (reference) {
        program.Rebasable = program.Rebasable && reference->Code.Rebasable;
        program.NeedsWideRange |= reference->Code.NeedsWideRange;
    }
    auto kernel = std::make_unique<Kernel>(
        program, editor.Requested, options, editor.Override ? &*editor.Ptx : nullptr);
    kernel->Reference = std::move(reference);
    return kernel;
}
} // namespace FractalShark::Formula
