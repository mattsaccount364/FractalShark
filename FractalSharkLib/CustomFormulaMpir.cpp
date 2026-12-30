#include "stdafx.h"
#include "AbortMonitor.h"
#include "CustomFormulaMpir.h"
#include "Environment.h"
#include "Exceptions.h"
#include "PointZoomBBConverter.h"
#include "PrecisionCalculator.h"
#include "RefOrbit/RefOrbitProgress.h"
#include "RefOrbit/RefOrbitPublication.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <tuple>

namespace FractalShark::Formula {
// Subtract the rounded head in MPIR. Converting the whole coordinate to
// binary64 first can discard a small, independently representable residual.
CudaDblflt<MattDblflt>
ProjectPair(const HighPrecision &value, HighPrecision &scratch)
{
    const auto head = static_cast<float>(mpf_get_d(value.backend()));
    if (!std::isfinite(head))
        throw FractalSharkSeriousException("Coordinate exceeds 2x32 range. Select FP64.");
    mpf_set_d(scratch.backend(), head);
    mpf_sub(scratch.backend(), value.backend(), scratch.backend());
    return CudaDblflt<MattDblflt>{head, static_cast<float>(mpf_get_d(scratch.backend()))};
}
namespace {
// Lower once to scalar MPIR operations. The tape holds indices, never limb
// pointers. All operands have the same explicit working precision and a
// checkpoint can move to the next worker without borrowing its TLS allocator.
enum class Op {
    Copy,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Sqrt,
    Less,
    LessEqual,
    Equal,
    NotEqual,
    JumpZero,
    Jump
};
struct Instruction {
    Op Code;
    size_t Out, A, B;
};
struct Pair {
    size_t X, Y;
};

class Machine {
    uint64_t m_Bits;
    std::vector<HighPrecision> m_Values;
    std::vector<Pair> m_Slots;
    std::vector<Instruction> m_Tape;
    size_t m_Scratch, m_Zero, m_One, m_Index, m_Step, m_Test;
    Pair m_Point;
    size_t
    New()
    {
        m_Values.emplace_back(HighPrecision::SetPrecision::True, m_Bits);
        return m_Values.size() - 1;
    }
    size_t
    Emit(Op op, size_t a, size_t b)
    {
        const auto dest = New();
        m_Tape.push_back({op, dest, a, b});
        return dest;
    }
    size_t
    Add(size_t a, size_t b)
    {
        return Emit(Op::Add, a, b);
    }
    size_t
    Sub(size_t a, size_t b)
    {
        return Emit(Op::Sub, a, b);
    }
    size_t
    Mul(size_t a, size_t b)
    {
        return Emit(Op::Mul, a, b);
    }
    size_t
    Div(size_t a, size_t b)
    {
        return Emit(Op::Div, a, b);
    }
    size_t
    Neg(size_t a)
    {
        return Emit(Op::Neg, a, m_Zero);
    }
    size_t
    Abs(size_t a)
    {
        return Emit(Op::Abs, a, m_Zero);
    }
    size_t
    Root(size_t a)
    {
        return Emit(Op::Sqrt, a, m_Zero);
    }
    Pair
    Scalar(size_t a) const
    {
        return {a, m_Zero};
    }
    size_t
    Norm(Pair a)
    {
        return Add(Mul(a.X, a.X), Mul(a.Y, a.Y));
    }
    Pair
    Product(Pair a, Pair b)
    {
        if (b.Y == m_Zero)
            return {Mul(a.X, b.X), a.Y == m_Zero ? m_Zero : Mul(a.Y, b.X)};
        if (a.Y == m_Zero)
            return {Mul(a.X, b.X), Mul(a.X, b.Y)};
        auto xy = Mul(a.X, b.Y);
        return {Sub(Mul(a.X, b.X), Mul(a.Y, b.Y)),
                Add(xy, a.X == b.X && a.Y == b.Y ? xy : Mul(a.Y, b.X))};
    }
    Pair
    Quotient(Pair a, Pair b)
    {
        if (b.Y == m_Zero)
            return {Div(a.X, b.X), a.Y == m_Zero ? m_Zero : Div(a.Y, b.X)};
        auto denom = Norm(b);
        auto v = Product(a, {b.X, Neg(b.Y)});
        return {Div(v.X, denom), Div(v.Y, denom)};
    }
    void
    Copy(size_t dest, size_t src)
    {
        m_Tape.push_back({Op::Copy, dest, src, m_Zero});
    }
    // Defer emitting the second branch until after the jump. In particular a
    // guarded division must never reach MPIR on the untaken path.
    template <class Yes, class No>
    void
    Branch(size_t condition, Yes yes, No no)
    {
        auto skip = m_Tape.size();
        m_Tape.push_back({Op::JumpZero, 0, condition, m_Zero});
        yes();
        auto finish = m_Tape.size();
        m_Tape.push_back({Op::Jump, 0, m_Zero, m_Zero});
        m_Tape[skip].Out = m_Tape.size();
        no();
        m_Tape[finish].Out = m_Tape.size();
    }
    Pair
    ComplexRoot(Pair a)
    {
        // Compute the larger component first, then use 2uv = y. Avoid
        // cancellation near the real axis and the 0/0 special case at zero.
        Pair result{New(), New()};
        auto large = Root(Div(Add(Root(Norm(a)), Abs(a.X)), Add(m_One, m_One)));
        Branch(
            large,
            [&] {
                auto small = Div(a.Y, Add(large, large));
                Branch(
                    Emit(Op::Less, a.X, m_Zero),
                    [&] {
                        Copy(result.X, Abs(small));
                        Branch(
                            Emit(Op::Less, a.Y, m_Zero),
                            [&] { Copy(result.Y, Neg(large)); },
                            [&] { Copy(result.Y, large); });
                    },
                    [&] {
                        Copy(result.X, large);
                        Copy(result.Y, small);
                    });
            },
            [&] {
                Copy(result.X, m_Zero);
                Copy(result.Y, m_Zero);
            });
        return result;
    }
    Pair
    Lower(const Expression &expr)
    {
        const auto &op = expr.Op;
        if (op == "literal") {
            auto v = New();
            if (mpf_set_str(m_Values[v].backend(), expr.Decimal.c_str(), 10) != 0)
                throw FractalSharkSeriousException("Invalid MPIR decimal literal");
            MpfNormalize(m_Values[v].backend());
            return Scalar(v);
        }
        if (op == "slot")
            return m_Slots[expr.Slot];
        if (op == "pixel")
            return m_Point;
        if (op == "index")
            return Scalar(m_Index);
        auto a = Lower(expr.Args.at(0));
        if (op == "neg")
            return {Neg(a.X), a.Y == m_Zero ? m_Zero : Neg(a.Y)};
        if (op == "real")
            return Scalar(a.X);
        if (op == "imag")
            return Scalar(a.Y);
        if (op == "flip")
            return {a.Y, a.X};
        if (op == "conj")
            return {a.X, Neg(a.Y)};
        if (op == "abs")
            return {Abs(a.X), Abs(a.Y)};
        if (op == "norm")
            return Scalar(Norm(a));
        if (op == "cabs")
            return Scalar(Root(Norm(a)));
        if (op == "sqr")
            return Product(a, a);
        if (op == "sqrt")
            return expr.Result == Type::Real ? Scalar(Root(a.X)) : ComplexRoot(a);
        if (op == "!")
            return Scalar(Emit(Op::Equal, a.X, m_Zero));
        if (op == "pow") {
            const auto exponent = static_cast<int>(expr.Args[1].Literal);
            // Do not multiply the first factor by one. The common z^2
            // case then needs exactly the same tape as sqr(z).
            auto result = Scalar(m_One);
            bool first = true;
            for (int bits = std::abs(exponent); bits; bits >>= 1) {
                if (bits & 1) {
                    result = first ? a : Product(result, a);
                    first = false;
                }
                if (bits > 1)
                    a = Product(a, a);
            }
            return exponent < 0 ? Quotient(Scalar(m_One), result) : result;
        }
        if (op == "&&" || op == "||") {
            const auto result = New();
            Copy(result, a.X);
            auto rhs = [&] { Copy(result, Lower(expr.Args[1]).X); };
            if (op == "&&")
                Branch(a.X, rhs, [] {});
            else
                Branch(a.X, [] {}, rhs);
            return Scalar(result);
        }
        auto b = Lower(expr.Args.at(1));
        if (op == "pair")
            return {a.X, b.X};
        if (op == "+")
            return {Add(a.X, b.X), Add(a.Y, b.Y)};
        if (op == "-")
            return {Sub(a.X, b.X), Sub(a.Y, b.Y)};
        if (op == "*")
            return Product(a, b);
        if (op == "/")
            return Quotient(a, b);
        if (op == "<")
            return Scalar(Emit(Op::Less, a.X, b.X));
        if (op == ">")
            return Scalar(Emit(Op::Less, b.X, a.X));
        if (op == "<=")
            return Scalar(Emit(Op::LessEqual, a.X, b.X));
        if (op == ">=")
            return Scalar(Emit(Op::LessEqual, b.X, a.X));
        if (op == "==")
            return Scalar(Emit(Op::Equal, a.X, b.X));
        if (op == "!=")
            return Scalar(Emit(Op::NotEqual, a.X, b.X));
        throw FractalSharkSeriousException("Unknown MPIR operation " + op);
    }
    void
    Block(const std::vector<Statement> &statements)
    {
        for (const auto &statement : statements) {
            auto v = Lower(statement.Value);
            if (statement.Value.Result == Type::Predicate) {
                Branch(v.X, [&] { Block(statement.Then); }, [&] { Block(statement.Else); });
            } else {
                auto dest = m_Slots[statement.Slot];
                if (v.Y == dest.X) {
                    auto temp = New();
                    Copy(temp, v.Y);
                    v.Y = temp;
                }
                Copy(dest.X, v.X);
                Copy(dest.Y, v.Y);
            }
        }
    }
    void
    Run(size_t pc, size_t end)
    {
        while (pc < end) {
            auto [op, dest, x, y] = m_Tape[pc++];
            auto a = m_Values[x].backend();
            auto b = m_Values[y].backend();
            if (op == Op::Jump || op == Op::JumpZero) {
                if (op == Op::Jump || !mpf_sgn(a))
                    pc = dest;
                continue;
            }
            auto out = m_Values[dest].backend();
            switch (op) {
                case Op::Copy:
                    mpf_set(out, a);
                    break;
                case Op::Add:
                    mpf_add(out, a, b);
                    break;
                case Op::Sub:
                    mpf_sub(out, a, b);
                    break;
                case Op::Mul:
                    mpf_mul(out, a, b);
                    break;
                case Op::Div:
                    if (!mpf_sgn(b))
                        throw FractalSharkSeriousException("Division by zero in reference");
                    mpf_div(out, a, b);
                    break;
                case Op::Neg:
                    mpf_neg(out, a);
                    break;
                case Op::Abs:
                    mpf_abs(out, a);
                    break;
                case Op::Sqrt:
                    if (mpf_sgn(a) < 0)
                        throw FractalSharkSeriousException("Negative real square root in reference");
                    mpf_sqrt(out, a);
                    break;
                case Op::Equal:
                    mpf_set_ui(out, mpf_cmp(a, b) == 0);
                    break;
                case Op::NotEqual:
                    mpf_set_ui(out, mpf_cmp(a, b) != 0);
                    break;
                case Op::Less:
                    mpf_set_ui(out, mpf_cmp(a, b) < 0);
                    break;
                case Op::LessEqual:
                    mpf_set_ui(out, mpf_cmp(a, b) <= 0);
                    break;
                default:
                    break;
            }
            // Bound runaway auxiliary variables before a later multiply can
            // overflow the signed MPIR limb exponent.
            constexpr auto limit = std::numeric_limits<mp_exp_t>::max() / 4;
            if (out->_mp_exp > limit || out->_mp_exp < -limit)
                throw FractalSharkSeriousException("Reference exponent overflow");
        }
    }

public:
    Machine(const Program &program, uint64_t bits, const HighPrecision &x, const HighPrecision &y)
        : m_Bits(bits)
    {
        m_Scratch = New();
        m_Zero = New();
        m_One = New();
        mpf_set_ui(m_Values[m_One].backend(), 1);
        m_Index = New();
        m_Point = {New(), New()};
        m_Values[m_Point.X].setFrom(x);
        m_Values[m_Point.Y].setFrom(y);
        for (size_t i = 0; i < program.Slots.size(); ++i)
            m_Slots.push_back({New(), New()});
        Block(program.Init);
        m_Step = m_Tape.size();
        Block(program.Step);
        m_Test = program.Continue.Op.empty() ? m_One : Lower(program.Continue).X;
        Run(0, m_Step);
    }
    bool
    Advance()
    {
        Run(m_Step, m_Tape.size());
        auto n = m_Values[m_Index].backend();
        mpf_add_ui(n, n, 1);
        return mpf_sgn(m_Values[m_Test].backend()) != 0;
    }
    template <class T>
    GPUReferenceIter<T, PerturbExtras::Disable>
    Sample()
    {
        auto z = m_Slots.front();
        auto project = [&](size_t index) -> T {
            const auto &value = m_Values[index];
            if constexpr (std::is_same_v<T, CudaDblflt<MattDblflt>>) {
                // Supply a nonfinite sentinel so the common orbit loop stops
                // before publishing the first out-of-range sample.
                if (!std::isfinite(static_cast<float>(mpf_get_d(value.backend())))) {
                    T sentinel;
                    sentinel.d.head = std::numeric_limits<float>::infinity();
                    return sentinel;
                }
                return ProjectPair(value, m_Values[m_Scratch]);
            } else
                return ProjectRefOrbitSample<T>(value.backend()).Published;
        };
        return {project(z.X), project(z.Y)};
    }
};

uint64_t
WorkingBits(const OrbitRequest &request)
{
    return request.OverrideBits ? request.OverrideBits
                                : PrecisionCalculator::GetPrecision(request.View, false);
}
AddPointOptions
Storage(const OrbitRequest &request)
{
    return request.Storage == AddPointOptions::DontSave ? AddPointOptions::DontSave
                                                        : AddPointOptions::EnableWithoutSave;
}
template <class T> struct Samples {
    GrowableVector<GPUReferenceIter<T, PerturbExtras::Disable>> Data;
    std::optional<OrbitView<T>> Published;
};
} // namespace

struct MpirRefOrbitCalc::Cache {
    std::string Source;
    HighPrecision X, Y;
    uint64_t Bits, Override;
    AddPointOptions Mode;
    bool Stopped{};
    std::tuple<Samples<float>, Samples<double>, Samples<CudaDblflt<MattDblflt>>> Buffers;
    std::unique_ptr<Machine> State;

    explicit Cache(const OrbitRequest &request)
        : Source(request.Reference.Source),
          X((request.View.GetMinX() + request.View.GetMaxX()) / HighPrecision{2}),
          Y((request.View.GetMinY() + request.View.GetMaxY()) / HighPrecision{2}),
          Bits(WorkingBits(request)), Override(request.OverrideBits), Mode(Storage(request))
    {
    }
};
MpirRefOrbitCalc::MpirRefOrbitCalc(uint64_t commitLimit) : m_CommitLimit(commitLimit) {}
MpirRefOrbitCalc::~MpirRefOrbitCalc() = default;
void
MpirRefOrbitCalc::ClearPerturbationResults()
{
    m_Cache.reset();
}

template <class T>
const OrbitView<T> *
MpirRefOrbitCalc::GetUsefulPerturbationResults(const OrbitRequest &request) const
{
    if (!m_Cache)
        return nullptr;
    const auto &cache = *m_Cache;
    const auto &view = request.View;
    // Like RefOrbitCalc, keep the actual anchor while it is inside the view.
    // A compatible short prefix can be extended from its exact MPIR checkpoint.
    if (cache.Source != request.Reference.Source || cache.Override != request.OverrideBits ||
        cache.Bits < WorkingBits(request) || cache.Mode != Storage(request) ||
        cache.X < view.GetMinX() || cache.X > view.GetMaxX() || cache.Y < view.GetMinY() ||
        cache.Y > view.GetMaxY())
        return nullptr;
    const auto &published = std::get<Samples<T>>(cache.Buffers).Published;
    return published ? &*published : nullptr;
}

template <class T>
const OrbitView<T> *
MpirRefOrbitCalc::GetAndCreateUsefulPerturbationResults(const OrbitRequest &request)
{
    if (request.Reference.Code.Context != Section::Reference)
        throw FractalSharkSeriousException("Expected a reference program");
    const auto *hit = GetUsefulPerturbationResults<T>(request);
    if (hit && (hit->Samples.size() > request.Limit || m_Cache->Stopped)) {
        m_Action = "reused";
        return hit;
    }
    if (AbortMonitor::GetStopCalculatingGlobal())
        return nullptr;
    if (!hit && m_CommitLimit / 2 && Platform::ProcessCommitChargeBytes() > m_CommitLimit / 2)
        ClearPerturbationResults();
    auto fresh = hit ? nullptr : std::make_unique<Cache>(request);
    auto &cache = hit ? *m_Cache : *fresh;
    auto &buffer = std::get<Samples<T>>(cache.Buffers);
    auto &data = buffer.Data;
    if (!hit)
        data = {cache.Mode, L""};
    // Only the published span is live. Write the tail with a private copy of
    // the machine so a cancelled extension can be retried without copying the
    // (potentially very large) prefix or replaying its recurrence.
    auto machine = hit ? std::make_unique<Machine>(*cache.State)
                       : std::make_unique<Machine>(request.Reference.Code, cache.Bits, cache.X, cache.Y);
    size_t count = hit ? hit->Samples.size() : 0;
    bool stopped = false;
    std::optional<RefOrbitProgress> progress;
    if (request.Progress)
        progress.emplace(*request.Progress, std::chrono::steady_clock::now());
    constexpr size_t PollSteps = 64;
    constexpr size_t GrowthBytes = 1024 * 1024;
    while (count <= request.Limit) {
        if (count % PollSteps == 0 && AbortMonitor::GetStopCalculatingGlobal())
            return nullptr;
        if (count)
            stopped = !machine->Advance();
        auto value = machine->template Sample<T>();
        if (!std::isfinite(static_cast<double>(value.x)) ||
            !std::isfinite(static_cast<double>(value.y))) {
            stopped = true;
            break;
        }
        if (count == data.GetCapacity()) {
            constexpr auto chunk = GrowthBytes / sizeof(value);
            if (count > SIZE_MAX / sizeof(value) - chunk)
                throw FractalSharkSeriousException("Custom reference exceeds addressable storage");
            data.MutableReserveKeepFileSize(count + chunk);
        }
        data.GetData()[count++] = value;
        if (progress && count % PollSteps == 0)
            progress->Batch(
                std::span<const GPUReferenceIter<T, PerturbExtras::Disable>>{data.GetData(), count},
                RefOrbitProgressBackend::CpuST,
                static_cast<uint32_t>((cache.Bits + 31) / 32),
                count - 1,
                request.Limit,
                stopped || count > request.Limit,
                std::chrono::steady_clock::now());
        if (stopped)
            break;
    }
    if (AbortMonitor::GetStopCalculatingGlobal())
        return nullptr;
    if (!count || (request.Limit && count < 2))
        throw FractalSharkSeriousException(
            "Reference has no usable first step. Check range or select FP64.");
    // Publish the size only after successful evaluation. GrowableVector
    // reserves the address range up front, so extending it preserves the prefix.
    data.MutableResize(data.GetCapacity(), count);
    cache.Stopped = stopped;
    cache.State = std::move(machine);
    buffer.Published.emplace(OrbitView<T>{cache.X, cache.Y, {data.GetData(), count}, ++m_Generation});
    m_Action = hit ? "extended" : "generated";
    if (fresh)
        m_Cache = std::move(fresh);
    return &*buffer.Published;
}

std::string
MpirRefOrbitCalc::GetSomeDetails() const
{
    if (!m_Cache)
        return {};
    const auto &cache = *m_Cache;
    const auto &single = std::get<Samples<float>>(cache.Buffers).Published;
    const auto &wide = std::get<Samples<double>>(cache.Buffers).Published;
    const auto &pair = std::get<Samples<CudaDblflt<MattDblflt>>>(cache.Buffers).Published;
    std::ostringstream text;
    text << "Custom reference = " << m_Action << ", " << cache.Bits << " bits, "
         << (single ? single->Samples.size()
             : wide ? wide->Samples.size()
                    : pair->Samples.size())
         << " samples, " << (cache.Mode == AddPointOptions::DontSave ? "RAM" : "temporary mapped file")
         << "\r\nReference coordinate = (" << cache.X << ", " << cache.Y << ")\r\n";
    return text.str();
}

template const OrbitView<float> *MpirRefOrbitCalc::GetUsefulPerturbationResults<float>(
    const OrbitRequest &) const;
template const OrbitView<double> *MpirRefOrbitCalc::GetUsefulPerturbationResults<double>(
    const OrbitRequest &) const;
template const OrbitView<CudaDblflt<MattDblflt>> *MpirRefOrbitCalc::GetUsefulPerturbationResults<
    CudaDblflt<MattDblflt>>(const OrbitRequest &) const;
template const OrbitView<float> *MpirRefOrbitCalc::GetAndCreateUsefulPerturbationResults<float>(
    const OrbitRequest &);
template const OrbitView<double> *MpirRefOrbitCalc::GetAndCreateUsefulPerturbationResults<double>(
    const OrbitRequest &);
template const OrbitView<CudaDblflt<MattDblflt>> *MpirRefOrbitCalc::
    GetAndCreateUsefulPerturbationResults<CudaDblflt<MattDblflt>>(const OrbitRequest &);
} // namespace FractalShark::Formula
