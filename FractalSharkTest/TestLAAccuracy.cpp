#include "../FractalSharkGpuLib/LAv3Step.h"
#include "ConsoleLog.h"
#include "Fractal.h"
#include "LAReference.h"
#include "LAv3Construction.h"
#include "PerturbationResults.h"
#include "PointZoomBBConverter.h"
#include "RefOrbit/RefOrbitVectorCursor.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// Independent CPU oracle for already captured native count planes. No LA
// coefficients, AT, device arithmetic or count from either plane is used
// to accept a step. All radii are absolute Euclidean distances.
namespace FractalShark::Tests {

namespace {
// Disk enclosures use the unsquared radius, while the renderer compares its square.
constexpr int BailoutExponent = 1;
static_assert((1 << (2 * BailoutExponent)) == PixelBailoutSquared);

struct Integer {
    mpz_t m_Value;
    Integer() { mpz_init(m_Value); }
    Integer(const Integer &other) { mpz_init_set(m_Value, other.m_Value); }
    Integer(Integer &&other) noexcept : Integer() { mpz_swap(m_Value, other.m_Value); }
    ~Integer() { mpz_clear(m_Value); }
    Integer &
    operator=(Integer other) noexcept
    {
        mpz_swap(m_Value, other.m_Value);
        return *this;
    }
    operator mpz_ptr() { return m_Value; }
    operator mpz_srcptr() const { return m_Value; }
};

struct Point {
    Integer m_X, m_Y;
};

// Nonnegative dyadics, rounded up to 30 significant bits. Two products
// fit in 61 bits. Alignment must retain a sticky unit even across the
// tens of thousands of exponent positions of a deep-zoom displacement.
class Upper {
    static constexpr int Width = 30;
    uint64_t m_Head{};
    int m_Exponent{};

    static uint64_t
    RoundUp(uint64_t value, int shift)
    {
        if (shift >= 64)
            return value != 0;
        return (value >> shift) + ((value & ((uint64_t{1} << shift) - 1)) != 0);
    }

public:
    Upper() = default;
    Upper(uint64_t value, int exponent)
    {
        if (!value)
            return;
        const int shift = int(std::bit_width(value)) - Width;
        m_Head = shift > 0 ? RoundUp(value, shift) : value << -shift;
        m_Exponent = exponent + shift;
        if (m_Head == (uint64_t{1} << Width)) {
            m_Head >>= 1;
            ++m_Exponent;
        }
    }

    static Upper
    Power(int exponent)
    {
        return Upper{1, exponent};
    }
    bool
    Empty() const
    {
        return m_Head == 0;
    }
    int
    CeilingExponent() const
    {
        return Empty() ? -1'000'000 : m_Exponent + Width - int(std::has_single_bit(m_Head));
    }
    friend bool
    operator<=(Upper a, Upper b)
    {
        if (a.Empty() || b.Empty())
            return a.Empty();
        return a.m_Exponent == b.m_Exponent ? a.m_Head <= b.m_Head : a.m_Exponent < b.m_Exponent;
    }
    friend bool
    operator<(Upper a, Upper b)
    {
        return !(b <= a);
    }
    friend Upper
    operator+(Upper a, Upper b)
    {
        if (a.Empty() || b.Empty())
            return a.Empty() ? b : a;
        if (a.m_Exponent < b.m_Exponent)
            std::swap(a, b);
        return Upper{a.m_Head + RoundUp(b.m_Head, a.m_Exponent - b.m_Exponent), a.m_Exponent};
    }
    friend Upper
    operator*(Upper a, Upper b)
    {
        return Upper{a.m_Head * b.m_Head, a.m_Exponent + b.m_Exponent};
    }

    // A disk centered at z is outside when |z| >= 2 + radius. The exact
    // dyadic comparison includes tangency. A disk straddling the circle
    // leaves the first rejected step unresolved.
    bool
    Outside(const Point &z, int exponent) const
    {
        const int unit = std::min({0, exponent, m_Exponent});
        Integer norm, threshold;
        mpz_mul(norm, z.m_X, z.m_X);
        mpz_addmul(norm, z.m_Y, z.m_Y);
        mpz_mul_2exp(norm, norm, 2 * (exponent - unit));
        mpz_set_ui(threshold, static_cast<unsigned long>(m_Head));
        mpz_mul_2exp(threshold, threshold, m_Exponent - unit);
        Integer bailout;
        mpz_setbit(bailout, BailoutExponent - unit);
        mpz_add(threshold, threshold, bailout);
        mpz_mul(threshold, threshold, threshold);
        return mpz_cmp(norm, threshold) >= 0;
    }
};

int
Width(const Point &v)
{
    return int(std::max(mpz_sizeinbase(v.m_X, 2), mpz_sizeinbase(v.m_Y, 2)));
}

// Bound both leading magnitudes outward before the square root. The
// hardware sqrt is a guess only. Integer comparisons check its result.
Upper
Norm(const Point &v, int exponent)
{
    constexpr int keep = 28;
    const auto shift = std::max(0, Width(v) - keep);
    Integer head;
    const auto component = [&](const Integer &a) -> uint64_t {
        mpz_tdiv_q_2exp(head, a, shift);
        return uint64_t(mpz_get_ui(head)) + (shift != 0);
    };
    const auto x = component(v.m_X);
    const auto y = component(v.m_Y);
    const auto square = x * x + y * y;
    auto root = uint64_t(std::sqrt(double(square)));
    while (root * root < square)
        ++root;
    return Upper{root, exponent + shift};
}

struct Disk {
    Point m_Center;
    int m_Exponent{};
    Upper m_Size, m_Radius;

    Upper
    Full() const
    {
        return m_Size + m_Radius;
    }

    void
    Trim(int precision)
    {
        const int shift = Width(m_Center) - precision;
        if (shift > 0) {
            mpz_tdiv_q_2exp(m_Center.m_X, m_Center.m_X, shift);
            mpz_tdiv_q_2exp(m_Center.m_Y, m_Center.m_Y, shift);
            m_Exponent += shift;
            // Two component truncations cost less than two grid units.
            m_Radius = m_Radius + Upper::Power(m_Exponent + 1);
        }
        m_Size = Norm(m_Center, m_Exponent);
    }

    static Disk
    FromGrid(const Point &v, int bits, int precision, Upper error)
    {
        Disk result{v, -bits, {}, error};
        result.Trim(precision);
        return result;
    }

    Disk
    Twice() const
    {
        Disk result{*this};
        ++result.m_Exponent;
        result.m_Size = result.m_Size * Upper::Power(1);
        result.m_Radius = result.m_Radius * Upper::Power(1);
        return result;
    }
};

Disk
Add(const Disk &a, const Disk &b, int precision)
{
    Disk sum;
    sum.m_Exponent = std::min(a.m_Exponent, b.m_Exponent);
    Integer part;
    const auto combine = [&](Integer &out, const Integer &x, const Integer &y) {
        mpz_mul_2exp(out, x, a.m_Exponent - sum.m_Exponent);
        mpz_mul_2exp(part, y, b.m_Exponent - sum.m_Exponent);
        mpz_add(out, out, part);
    };
    combine(sum.m_Center.m_X, a.m_Center.m_X, b.m_Center.m_X);
    combine(sum.m_Center.m_Y, a.m_Center.m_Y, b.m_Center.m_Y);
    sum.m_Radius = a.m_Radius + b.m_Radius;
    sum.Trim(precision);
    return sum;
}

Disk
Multiply(const Disk &a, const Disk &b, int precision)
{
    Disk product;
    auto &z = product.m_Center;
    const auto &x = a.m_Center;
    const auto &y = b.m_Center;
    mpz_mul(z.m_X, x.m_X, y.m_X);
    mpz_submul(z.m_X, x.m_Y, y.m_Y);
    mpz_mul(z.m_Y, x.m_X, y.m_Y);
    mpz_addmul(z.m_Y, x.m_Y, y.m_X);
    product.m_Exponent = a.m_Exponent + b.m_Exponent;
    product.m_Radius = a.Full() * b.m_Radius + b.m_Size * a.m_Radius;
    product.Trim(precision);
    return product;
}

// The fixed-grid orbit is only an anchor. Its local residual is charged
// on every transition, so no claim about its accumulated accuracy is
// required. Store just the enclosing short disks for subsequent walks.
void
Advance(Point &z, const Point &c, int bits)
{
    Point next;
    mpz_add(next.m_X, z.m_X, z.m_Y);
    mpz_sub(next.m_Y, z.m_X, z.m_Y);
    mpz_mul(next.m_X, next.m_X, next.m_Y);
    mpz_mul(next.m_Y, z.m_X, z.m_Y);
    mpz_fdiv_q_2exp(next.m_X, next.m_X, bits);
    mpz_fdiv_q_2exp(next.m_Y, next.m_Y, bits - 1);
    mpz_add(z.m_X, next.m_X, c.m_X);
    mpz_add(z.m_Y, next.m_Y, c.m_Y);
}

constexpr int NoDomain = -1'000'000;

// An admissible block maps a displacement d to A*d+B*dc+error, and
// certifies that every *intermediate* sample is inside the bailout.
// A leaf encloses 2Z+d in A. This accounts for the full quadratic
// remainder without assuming that a linear approximation is accurate.
struct Block {
    Disk m_A, m_B;
    Upper m_Error;
    int m_Domain{NoDomain};

    Upper
    Offset(Upper pitch) const
    {
        return m_B.Full() * pitch + m_Error;
    }
    Upper
    Image(Upper displacement, Upper pitch) const
    {
        return m_A.Full() * displacement + Offset(pitch);
    }
};

Block
Compose(const Block &left, const Block &right, Upper pitch, int precision)
{
    if (left.m_Domain == NoDomain || right.m_Domain == NoDomain)
        return {};
    // Reserve half the right domain for dc and the anchor residual.
    // The explicit image check remains authoritative after rounding.
    const int domain = std::min(left.m_Domain, right.m_Domain - 1 - left.m_A.Full().CeilingExponent());
    if (domain <= NoDomain || !(left.Image(Upper::Power(domain), pitch) <= Upper::Power(right.m_Domain)))
        return {};
    Block result;
    result.m_A = Multiply(right.m_A, left.m_A, precision);
    result.m_B = Add(Multiply(right.m_A, left.m_B, precision), right.m_B, precision);
    result.m_Error = right.m_A.Full() * left.m_Error + right.m_Error;
    result.m_Domain = domain;
    return result;
}

enum class Verdict { Escaped, Capped, Overlap, Budget, ModelOutside };
struct Evidence {
    Verdict m_Verdict{Verdict::Budget};
    uint32_t m_Prefix{};
    uint32_t m_Scalar{};
    uint32_t m_Blocks{};
    uint32_t m_Longest{};
    uint32_t m_Rebases{};
    int m_ErrorExponent{NoDomain};
};

// A separate scalar path checks the shorter captures without any anchor
// or rebasing. Floor the exact pixel to a 2^-precision grid. The nested
// floors of center + offset round just once because center is on the
// finer grid. The pixel error and each complex multiplication each cost
// less than two grid units. Radius propagation also covers the square of
// the previous error, which matters near an escape.
struct ScalarOracle {
    const Point &m_Center;
    int m_Bits;
    int m_Precision;

    Evidence
    Evaluate(const Point &offset, uint32_t limit, std::chrono::steady_clock::time_point stop) const
    {
        ASSERT_TRUE(m_Precision <= m_Bits);
        Point c, z;
        const auto coordinate = [&](Integer &out, const Integer &center, const Integer &delta) {
            mpz_add(out, center, delta);
            mpz_fdiv_q_2exp(out, out, m_Bits - m_Precision);
        };
        coordinate(c.m_X, m_Center.m_X, offset.m_X);
        coordinate(c.m_Y, m_Center.m_Y, offset.m_Y);
        const auto local = Upper::Power(2 - m_Precision);
        Evidence result;
        Upper size, radius;
        while (result.m_Prefix < limit) {
            if (result.m_Prefix % 256 == 0 && std::chrono::steady_clock::now() >= stop)
                return result;
            radius = (size * Upper::Power(1) + radius) * radius + local;
            Advance(z, c, m_Precision);
            ++result.m_Scalar;
            size = Norm(z, -m_Precision);
            result.m_ErrorExponent = radius.CeilingExponent();
            if (!(size + radius < Upper::Power(BailoutExponent))) {
                result.m_Verdict = radius.Outside(z, -m_Precision) ? Verdict::Escaped : Verdict::Overlap;
                return result;
            }
            ++result.m_Prefix;
        }
        result.m_Verdict = Verdict::Capped;
        return result;
    }
};

// Keep the immutable tree in one contiguous arena. Storing a full MPIR
// allocation for each coordinate would keep the original 23k-bit capacity
// after trimming and leave over a million individual frees at teardown.
struct PackedDisk {
    size_t m_Offset{};
    int m_X{}, m_Y{}, m_Exponent{};
    Upper m_Size, m_Radius;

    Upper
    Full() const
    {
        return m_Size + m_Radius;
    }
};

struct PackedBlock {
    PackedDisk m_A, m_B;
    Upper m_Error;
    int m_Domain{NoDomain};
};

class Oracle {
    int m_Precision;
    Upper m_Residual;
    Upper m_Pitch;
    std::vector<mp_limb_t> m_Words;
    std::vector<PackedDisk> m_Reference;
    std::vector<std::vector<PackedBlock>> m_Levels;

    PackedDisk
    Store(const Disk &disk)
    {
        const auto index = m_Words.size();
        const auto save = [&](const Integer &v) {
            const auto count = mpz_size(v.m_Value);
            if (!count)
                return 0;
            const auto begin = m_Words.size();
            m_Words.resize(begin + count);
            size_t copied{};
            mpz_export(m_Words.data() + begin, &copied, -1, sizeof(mp_limb_t), 0, GMP_NAIL_BITS, v);
            ASSERT_EQ(copied, count);
            return mpz_sgn(v.m_Value) < 0 ? -int(count) : int(count);
        };
        return {index,
                save(disk.m_Center.m_X),
                save(disk.m_Center.m_Y),
                disk.m_Exponent,
                disk.m_Size,
                disk.m_Radius};
    }

    Disk
    Load(const PackedDisk &disk) const
    {
        auto index = disk.m_Offset;
        const auto read = [&](Integer &v, int count) {
            if (count) {
                mpz_import(
                    v, std::abs(count), -1, sizeof(mp_limb_t), 0, GMP_NAIL_BITS, m_Words.data() + index);
                if (count < 0)
                    mpz_neg(v, v);
                index += std::abs(count);
            }
        };
        Disk result{{}, disk.m_Exponent, disk.m_Size, disk.m_Radius};
        read(result.m_Center.m_X, disk.m_X);
        read(result.m_Center.m_Y, disk.m_Y);
        return result;
    }

    PackedBlock
    Store(const Block &b)
    {
        return {Store(b.m_A), Store(b.m_B), b.m_Error, b.m_Domain};
    }
    Block
    Load(const PackedBlock &b) const
    {
        return {Load(b.m_A), Load(b.m_B), b.m_Error, b.m_Domain};
    }

public:
    Oracle(const Point &c, int bits, uint32_t length, Upper pitch, int accuracy)
        : m_Precision{accuracy + 64}, m_Residual{Upper::Power(1 - bits)}, m_Pitch{pitch}
    {
        ASSERT_TRUE(bits > m_Precision && length > 1 && accuracy > 0);
        Point z;
        // One complex anchor per iteration and fewer than two blocks
        // of two complex coefficients each. Two coordinates per complex.
        const auto limbs = (m_Precision + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS;
        m_Words.reserve(size_t(length + 1) * 10 * limbs);
        m_Reference.reserve(length + 1);
        for (uint32_t i = 0; i <= length; ++i) {
            m_Reference.push_back(Store(Disk::FromGrid(z, bits, m_Precision, {})));
            ASSERT_TRUE(m_Reference.back().Full() < Upper::Power(BailoutExponent));
            if (i != length)
                Advance(z, c, bits);
        }

        Disk one;
        mpz_set_ui(one.m_Center.m_X, 1);
        one.Trim(m_Precision);
        auto &leaves = m_Levels.emplace_back();
        leaves.reserve(length - 1);
        // The first step at Z=0 is always evaluated quadratically.
        for (uint32_t i = 1; i < length; ++i) {
            Block leaf;
            const auto size = m_Reference[i].Full();
            if (!size.Empty()) {
                leaf.m_Domain = size.CeilingExponent() - accuracy;
                leaf.m_A = Load(m_Reference[i]).Twice();
                const auto domain = Upper::Power(leaf.m_Domain);
                leaf.m_A.m_Radius = leaf.m_A.m_Radius + domain;
                leaf.m_B = one;
                leaf.m_Error = m_Residual;
                if (!(m_Reference[i + 1].Full() + leaf.Image(domain, pitch) <
                      Upper::Power(BailoutExponent)))
                    leaf.m_Domain = NoDomain;
            }
            leaves.push_back(Store(leaf));
        }
        while (m_Levels.back().size() > 1) {
            const auto &level = m_Levels.back();
            std::vector<PackedBlock> parents;
            parents.reserve(level.size() / 2);
            for (size_t i = 1; i < level.size(); i += 2)
                parents.push_back(
                    Store(Compose(Load(level[i - 1]), Load(level[i]), pitch, m_Precision)));
            m_Levels.push_back(std::move(parents));
        }
    }

    Evidence
    Evaluate(const Disk &dc,
             uint32_t limit,
             std::chrono::steady_clock::time_point stop,
             bool allowBlocks) const
    {
        ASSERT_TRUE(dc.Full() <= m_Pitch);
        Evidence result;
        Disk delta;
        uint32_t cursor = 0;
        while (result.m_Prefix < limit) {
            if ((result.m_Scalar + result.m_Blocks) % 256 == 0 &&
                std::chrono::steady_clock::now() >= stop)
                return result;

            bool skipped = false;
            if (cursor && allowBlocks) {
                const auto index = cursor - 1;
                const int top = std::min(int(m_Levels.size()) - 1, std::countr_zero(index));
                const auto size = delta.Full();
                for (int k = top; k >= 1; --k) {
                    const auto steps = uint32_t{1} << k;
                    if (steps > limit - result.m_Prefix || (index >> k) >= m_Levels[k].size())
                        continue;
                    const auto &block = m_Levels[k][index >> k];
                    if (block.m_Domain == NoDomain || !(size <= Upper::Power(block.m_Domain)))
                        continue;
                    delta = Add(Multiply(Load(block.m_A), delta, m_Precision),
                                Multiply(Load(block.m_B), dc, m_Precision),
                                m_Precision);
                    delta.m_Radius = delta.m_Radius + block.m_Error;
                    result.m_Prefix += steps;
                    ++result.m_Blocks;
                    result.m_Longest = std::max(result.m_Longest, steps);
                    cursor += steps;
                    skipped = true;
                    break;
                }
            }
            if (!skipped) {
                const auto twice = Load(m_Reference[cursor]).Twice();
                delta =
                    Add(Multiply(Add(twice, delta, m_Precision), delta, m_Precision), dc, m_Precision);
                delta.m_Radius = delta.m_Radius + m_Residual;
                ++cursor;
                ++result.m_Scalar;
            }
            result.m_ErrorExponent = delta.m_Radius.CeilingExponent();

            // Rebasing merely changes coordinates. A full z disk that
            // straddles radius two cannot license either an escape or another step.
            const auto &reference = m_Reference[cursor];
            const bool last = cursor + 1 == m_Reference.size();
            const bool near = !(reference.Full() + delta.Full() < Upper::Power(BailoutExponent));
            if (last || near || reference.Full() <= delta.Full()) {
                auto actual = Add(Load(reference), delta, m_Precision);
                if (!skipped && near && !(actual.Full() < Upper::Power(BailoutExponent))) {
                    result.m_ErrorExponent = actual.m_Radius.CeilingExponent();
                    result.m_Verdict = actual.m_Radius.Outside(actual.m_Center, actual.m_Exponent)
                                           ? Verdict::Escaped
                                           : Verdict::Overlap;
                    return result;
                }
                if (last || actual.Full() <= delta.Full()) {
                    delta = std::move(actual);
                    cursor = 0;
                    ++result.m_Rebases;
                }
            }
            if (!skipped)
                ++result.m_Prefix;
        }
        result.m_Verdict = Verdict::Capped;
        return result;
    }
};

// Arithmetic in the reconstructed transform is enclosed at high precision.
// Only the three stored coefficient values differ from the ideal affine
// model. The GPU's original handoff index, not a new stopping rule, fixes
// how many times the transformed recurrence is applied.
struct TransformFields {
    Point m_Reference;
    Point m_Parameter;
    Point m_Inverse;
};

struct TransformTables {
    TransformFields m_Builder;
    TransformFields m_Pair;
};

TransformTables RebuildTransforms(Fractal &camera,
                                  int bits,
                                  const std::filesystem::path &planes,
                                  const std::filesystem::path &directory);

// Independently enclose a near-critical return, including *every*
// intermediate iterate. P(u,v) approximates f_{c+v}^k(z), u=z^2. On
// |u|<=U, |v|<=V, the retained coefficients are disks. A separate
// uniform radius covers the omitted terms, even across repeated returns.
// The length is a proposed skip, never an assumption of periodicity.
class ReturnMap {
    int m_Degree;
    int m_Precision;
    uint32_t m_Length;
    Upper m_SquaredDomain, m_Pitch;
    Disk m_Center;
    std::vector<Disk> m_Coefficients;
    Upper m_Tail;

    // Triangular layout, indexed by the powers of u and v respectively.
    static size_t
    Index(int a, int b)
    {
        return size_t((a + b) * (a + b + 1) / 2 + a);
    }

    void
    Build()
    {
        Disk one;
        mpz_set_ui(one.m_Center.m_X, 1);
        one.Trim(m_Precision);
        m_Coefficients[Index(0, 0)] = m_Center;
        m_Coefficients[Index(1, 0)] = one;
        m_Coefficients[Index(0, 1)] = one;
        std::vector<Upper> weights(m_Coefficients.size());
        weights[0] = Upper::Power(0);
        for (int d = 1; d <= m_Degree; ++d) {
            weights[Index(0, d)] = weights[Index(0, d - 1)] * m_Pitch;
            for (int a = 1; a <= d; ++a)
                weights[Index(a, d - a)] = weights[Index(a - 1, d - a)] * m_SquaredDomain;
        }

        std::vector<Upper> norms(m_Degree + 1);
        for (uint32_t step = 1;; ++step) {
            Upper total;
            for (int d = 0; d <= m_Degree; ++d) {
                Upper norm;
                for (int a = 0; a <= d; ++a) {
                    const auto i = Index(a, d - a);
                    norm = norm + m_Coefficients[i].Full() * weights[i];
                }
                norms[d] = norm;
                total = total + norm;
            }
            ASSERT_TRUE(total + m_Tail < Upper::Power(BailoutExponent));
            if (step == m_Length)
                return;

            // (P+e)^2-P^2 = (2P+e)e. Charge every ordered product
            // above the cutoff, as well as both cross terms with e.
            Upper tail = (total * Upper::Power(1) + m_Tail) * m_Tail;
            std::vector<Disk> next(m_Coefficients.size());
            for (int d = 0; d <= m_Degree; ++d) {
                for (int e = 0; e <= m_Degree; ++e) {
                    if (d + e > m_Degree) {
                        tail = tail + norms[d] * norms[e];
                        continue;
                    }
                    for (int a = 0; a <= d; ++a) {
                        const auto i = Index(a, d - a);
                        if (m_Coefficients[i].Full().Empty())
                            continue;
                        for (int b = 0; b <= e; ++b) {
                            const auto j = Index(b, e - b);
                            if (j < i || m_Coefficients[j].Full().Empty())
                                continue;
                            const auto term =
                                Multiply(m_Coefficients[i], m_Coefficients[j], m_Precision);
                            auto &coefficient = next[Index(a + b, d + e - a - b)];
                            coefficient = Add(coefficient, i == j ? term : term.Twice(), m_Precision);
                        }
                    }
                }
            }
            next[0] = Add(next[0], m_Center, m_Precision);
            next[Index(0, 1)] = Add(next[Index(0, 1)], one, m_Precision);
            m_Coefficients.swap(next);
            m_Tail = tail;
        }
    }

public:
    ReturnMap(const Point &center,
              int bits,
              int precision,
              int degree,
              uint32_t length,
              Upper squaredDomain,
              Upper pitch)
        : m_Degree{degree}, m_Precision{precision}, m_Length{length}, m_SquaredDomain{squaredDomain},
          m_Pitch{pitch}, m_Center{Disk::FromGrid(center, bits, precision, {})},
          m_Coefficients(Index(0, degree + 1))
    {
        ASSERT_TRUE(degree >= 1 && length > 1 && precision < bits);
        Build();
    }

    Evidence
    Evaluate(const Disk &dc,
             uint32_t limit,
             std::chrono::steady_clock::time_point stop,
             bool allowBlocks) const
    {
        return Continue(dc, {}, 0, limit, stop, allowBlocks);
    }

    enum class Order { Linear, OnlySquaredState, Quadratic };

    // A counterfactual, never a reference for accepting pixels. Freeze the
    // recorded number of AT returns, use the exact Taylor coefficients up
    // to the selected order, then continue without LA. Here u = z^2, v = dc.
    // Deliberately omit the Taylor remainder ONLY in the simulated prefix.
    // Disk arithmetic still bounds all rounding in this artificial model.
    Evidence
    Model(const Disk &dc,
          uint32_t handoff,
          Order order,
          uint32_t limit,
          std::chrono::steady_clock::time_point stop) const
    {
        ASSERT_TRUE(m_Degree >= 2 && handoff <= limit && handoff % m_Length == 0);
        const auto product = [&](const Disk &x, const Disk &y) { return Multiply(x, y, m_Precision); };
        const auto sum = [&](const Disk &x, const Disk &y) { return Add(x, y, m_Precision); };
        const auto coefficient = [&](int a, int b) -> const Disk & {
            return m_Coefficients[Index(a, b)];
        };
        auto constant = coefficient(0, 1);
        auto linear = coefficient(1, 0);
        if (order == Order::Quadratic) {
            constant = sum(constant, product(coefficient(0, 2), dc));
            linear = sum(linear, product(coefficient(1, 1), dc));
        }
        constant = sum(coefficient(0, 0), product(constant, dc));
        Disk z;
        for (uint32_t n = 0; n < handoff; n += m_Length) {
            const auto u = product(z, z);
            auto slope = linear;
            if (order != Order::Linear)
                slope = sum(slope, product(coefficient(2, 0), u));
            z = sum(constant, product(slope, u));
            if (!(z.Full() < Upper::Power(BailoutExponent))) {
                // A modeled return outside the bailout cannot identify an
                // escape within the skipped block. Keep that outcome distinct.
                Evidence result;
                result.m_Verdict = z.m_Radius.Outside(z.m_Center, z.m_Exponent) ? Verdict::ModelOutside
                                                                                : Verdict::Overlap;
                result.m_Prefix = n + m_Length;
                return result;
            }
        }
        return Continue(dc, std::move(z), handoff, limit, stop, true);
    }

    // Reconstruct the normalized coefficients before any binary64 LA
    // composition. The inverse uses an integer quotient only as a guess.
    // If |A*r - 1| <= e <= 1/2, then |1/A - r| <= 2*e*|r|.
    TransformFields
    Rounded(int bits, int significant) const
    {
        const auto &a = m_Coefficients[Index(1, 0)];
        const auto &b = m_Coefficients[Index(0, 1)];
        const auto &c = m_Coefficients[Index(0, 0)];
        const auto &x = a.m_Center.m_X;
        const auto &y = a.m_Center.m_Y;
        Integer denominator;
        mpz_mul(denominator, x, x);
        mpz_addmul(denominator, y, y);
        ASSERT_TRUE(mpz_sgn(denominator.m_Value) > 0 && bits > a.m_Exponent);
        const auto quotient = [&](const Integer &v) {
            Integer numerator;
            mpz_mul_2exp(numerator, v, static_cast<mp_bitcnt_t>(bits - a.m_Exponent));
            mpz_tdiv_q(numerator, numerator, denominator);
            return numerator;
        };
        Point r{quotient(x), quotient(y)};
        mpz_neg(r.m_Y, r.m_Y);
        auto inverse = Disk::FromGrid(r, bits, m_Precision, {});
        Disk minusOne;
        mpz_set_si(minusOne.m_Center.m_X, -1);
        minusOne.Trim(m_Precision);
        const auto residual = Add(Multiply(a, inverse, m_Precision), minusOne, m_Precision).Full();
        ASSERT_TRUE(residual <= Upper::Power(-1));
        inverse.m_Radius = inverse.m_Radius + Upper::Power(1) * residual * inverse.Full();

        // Round each real component once. Require an open nearest cell
        // around a non-boundary significand. A tie or a binade boundary
        // is intentionally inconclusive for this controlled experiment.
        const auto round = [&](const Disk &z) {
            const auto component = [&](const Integer &v) {
                const int shift = int(mpz_sizeinbase(v, 2)) - significant;
                ASSERT_TRUE(shift > 0 && bits + z.m_Exponent + shift >= 0);
                Integer half, q, error;
                mpz_setbit(half, shift - 1);
                mpz_add(q, v, half);
                mpz_fdiv_q_2exp(q, q, shift);
                mpz_abs(error, q);
                ASSERT_TRUE(int(mpz_sizeinbase(error, 2)) == significant && mpz_popcount(error) > 1);
                mpz_mul_2exp(error, q, shift);
                mpz_sub(error, error, v);
                mpz_abs(error, error);
                mpz_sub(half, half, error);
                ASSERT_TRUE(mpz_sgn(half.m_Value) > 0);
                const int margin = int(mpz_sizeinbase(half, 2)) - 1 + z.m_Exponent;
                ASSERT_TRUE(z.m_Radius.CeilingExponent() < margin);
                mpz_mul_2exp(q, q, static_cast<mp_bitcnt_t>(bits + z.m_Exponent + shift));
                return q;
            };
            return Point{component(z.m_Center.m_X), component(z.m_Center.m_Y)};
        };
        return {round(Multiply(a, c, m_Precision)), round(Multiply(a, b, m_Precision)), round(inverse)};
    }

    // ATInfo stores normalized coefficients. Keep the stored inverse
    // independent of the forward coefficients, including its rounding.
    Evidence
    Encoded(const Disk &dc,
            uint32_t handoff,
            const TransformFields &fields,
            int bits,
            uint32_t limit,
            std::chrono::steady_clock::time_point stop) const
    {
        ASSERT_TRUE(handoff <= limit && handoff % m_Length == 0);
        const auto field = [&](const Point &p) { return Disk::FromGrid(p, bits, m_Precision, {}); };
        const auto constant = Add(field(fields.m_Reference),
                                  Multiply(field(fields.m_Parameter), dc, m_Precision),
                                  m_Precision);
        const auto inverse = field(fields.m_Inverse);
        Disk w, z;
        for (uint32_t n = 0; n < handoff; n += m_Length) {
            w = Add(Multiply(w, w, m_Precision), constant, m_Precision);
            z = Multiply(w, inverse, m_Precision);
            if (!(z.Full() < Upper::Power(BailoutExponent))) {
                Evidence result;
                result.m_Verdict = z.m_Radius.Outside(z.m_Center, z.m_Exponent) ? Verdict::ModelOutside
                                                                                : Verdict::Overlap;
                result.m_Prefix = n + m_Length;
                return result;
            }
        }
        return Continue(dc, std::move(z), handoff, limit, stop, true);
    }

private:
    Evidence
    Continue(const Disk &dc,
             Disk z,
             uint32_t handoff,
             uint32_t limit,
             std::chrono::steady_clock::time_point stop,
             bool allowBlocks) const
    {
        ASSERT_TRUE(dc.Full() <= m_Pitch);
        // Specialize P in v once per pixel. Horner evaluation retains
        // the uncertainty of the exact rational pixel displacement.
        std::vector<Disk> coefficients;
        for (int a = 0; a <= m_Degree; ++a) {
            Disk term = m_Coefficients[Index(a, m_Degree - a)];
            for (int b = m_Degree - a - 1; b >= 0; --b)
                term = Add(Multiply(term, dc, m_Precision), m_Coefficients[Index(a, b)], m_Precision);
            coefficients.push_back(std::move(term));
        }

        Evidence result;
        result.m_Prefix = handoff;
        const auto parameter = Add(m_Center, dc, m_Precision);
        while (result.m_Prefix < limit) {
            if ((result.m_Scalar + result.m_Blocks) % 256 == 0 &&
                std::chrono::steady_clock::now() >= stop)
                return result;
            const auto u = Multiply(z, z, m_Precision);
            if (allowBlocks && m_Length <= limit - result.m_Prefix && u.Full() <= m_SquaredDomain) {
                z = coefficients.back();
                for (int i = m_Degree - 1; i >= 0; --i)
                    z = Add(Multiply(z, u, m_Precision), coefficients[i], m_Precision);
                z.m_Radius = z.m_Radius + m_Tail;
                result.m_Prefix += m_Length;
                result.m_Longest = m_Length;
                ++result.m_Blocks;
            } else {
                // Outside the enclosure or near the cap, re-enter the
                // scalar recurrence. A first escape never counts as safe.
                z = Add(u, parameter, m_Precision);
                ++result.m_Scalar;
                if (!(z.Full() < Upper::Power(BailoutExponent))) {
                    result.m_ErrorExponent = z.m_Radius.CeilingExponent();
                    result.m_Verdict = z.m_Radius.Outside(z.m_Center, z.m_Exponent) ? Verdict::Escaped
                                                                                    : Verdict::Overlap;
                    return result;
                }
                ++result.m_Prefix;
            }
            result.m_ErrorExponent = z.m_Radius.CeilingExponent();
        }
        result.m_Verdict = Verdict::Capped;
        return result;
    }
};

constexpr uint32_t WidthPixels = 3840;
constexpr uint32_t HeightPixels = 2160;
constexpr uint32_t Limit = 2'147'483'646;
constexpr uint32_t AnchorLength = 116'694;

// Use the exact stored box before any device projection. Compute the
// rational pixel pitch, with a single floor per component on the grid.
struct Axis {
    Integer m_Center;
    Integer m_Span;
    uint32_t m_Count;

    Axis(const HighPrecision &first, const HighPrecision &last, uint32_t count, int bits)
        : m_Count{count}
    {
        const auto encode = [&](Integer &out, const HighPrecision &value) {
            HighPrecision scaled{0};
            scaled.precisionInBits(bits + 128);
            mpf_mul_2exp(scaled.backend(), value.backend(), bits);
            ASSERT_TRUE(mpf_integer_p(scaled.backend()));
            mpz_set_f(out, scaled.backend());
        };
        Integer a, b;
        encode(a, first);
        encode(b, last);
        mpz_add(m_Center, a, b);
        ASSERT_FALSE(mpz_tstbit(m_Center, 0));
        mpz_fdiv_q_2exp(m_Center, m_Center, 1);
        mpz_sub(m_Span, b, a);
    }

    void
    Offset(Integer &out, uint32_t pixel) const
    {
        mpz_mul_si(out, m_Span, 2 * int(pixel) - int(m_Count));
        mpz_fdiv_q_ui(out, out, 2 * m_Count);
    }
};

struct Sample {
    size_t m_Index;
    uint32_t m_First;
    uint32_t m_Second;
    std::string m_Group;
    std::optional<Point> m_DeviceOffset{};
    uint32_t m_AfterTransform{};
};

std::vector<uint64_t>
ReadPlane(const std::filesystem::path &path)
{
    static_assert(std::endian::native == std::endian::little);
    std::vector<uint64_t> plane(size_t(WidthPixels) * HeightPixels);
    const auto bytes = sizeof(uint64_t) * plane.size();
    ASSERT_EQ(std::filesystem::file_size(path), bytes);
    std::ifstream input{path, std::ios::binary};
    input.read(reinterpret_cast<char *>(plane.data()), bytes);
    ASSERT_TRUE(input.good());
    return plane;
}

std::vector<Sample>
SelectSamples(const std::filesystem::path &first, const std::filesystem::path &second, uint32_t limit)
{
    const auto a = ReadPlane(first);
    const auto b = ReadPlane(second);
    std::vector<size_t> crossing, different, equal;
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(a[i] <= limit && b[i] <= limit);
        if (a[i] == b[i])
            equal.push_back(i);
        else if (a[i] == limit || b[i] == limit)
            crossing.push_back(i);
        else
            different.push_back(i);
    }
    const auto earlier = [&](size_t i) { return std::min(a[i], b[i]); };
    const auto order = [&](size_t i, size_t j) {
        return earlier(i) == earlier(j) ? i < j : earlier(i) < earlier(j);
    };
    std::sort(crossing.begin(), crossing.end(), order);
    std::sort(different.begin(), different.end(), order);
    std::vector<Sample> cases;
    const auto append = [&](size_t i, const char *group) {
        cases.push_back({i, uint32_t(a[i]), uint32_t(b[i]), group});
    };
    // Every cap crossing plus deterministic strata of the strictly
    // escaping differences and spatially distributed matched controls.
    constexpr size_t strata = 32;
    // Correct publication can eliminate every disagreement. In that case
    // retain the controls and never invent or duplicate an escaping witness.
    ASSERT_TRUE(equal.size() >= strata);
    for (size_t i = 0; i < std::max(strata, crossing.size()); ++i) {
        if (i < std::min(strata, different.size())) {
            const size_t rank =
                different.size() < strata ? i : i * (different.size() - 1) / (strata - 1);
            append(different[rank], "escape");
        }
        if (i < strata)
            append(equal[i * (equal.size() - 1) / (strata - 1)], "control");
        if (i < crossing.size())
            append(crossing[i], "crossing");
    }
    return cases;
}

// Freeze a second panel from the original count planes before looking at
// the output of a new builder. Disjoint raster quantiles cover both types
// of agreement and finite disagreements. Also probe one horizontal neighbor
// of a previous crossing (or of a finite disagreement if crossings are rare).
std::vector<Sample>
SelectHoldout(const std::filesystem::path &first, const std::filesystem::path &second, uint32_t limit)
{
    const auto original = SelectSamples(first, second, limit);
    const auto a = ReadPlane(first);
    const auto b = ReadPlane(second);
    std::vector<bool> used(a.size());
    for (const auto &sample : original)
        used[sample.m_Index] = true;

    constexpr size_t perGroup = 16;
    std::vector<Sample> result;
    const auto append = [&](size_t i, const char *group) {
        ASSERT_FALSE(used[i]);
        result.push_back({i, uint32_t(a[i]), uint32_t(b[i]), group});
        used[i] = true;
    };
    // The other pixel of a two-column pair stays in the same scanline.
    static_assert(WidthPixels % 2 == 0);
    for (const auto *group : {"crossing", "escape"}) {
        for (const auto &sample : original) {
            const auto neighbor = sample.m_Index ^ size_t(1);
            if (result.size() < perGroup && sample.m_Group == group && !used[neighbor])
                append(neighbor, "neighbor");
        }
    }
    ASSERT_EQ(result.size(), perGroup);
    std::vector<size_t> capped, matched, different;
    for (size_t i = 0; i < a.size(); ++i) {
        if (used[i])
            continue;
        if (a[i] == b[i])
            (a[i] == limit ? capped : matched).push_back(i);
        else {
            // All crossings are already in the original study.
            ASSERT_TRUE(a[i] < limit && b[i] < limit);
            different.push_back(i);
        }
    }
    const auto stratify = [&](const auto &pool, const char *group) {
        ASSERT_TRUE(pool.size() >= perGroup);
        for (size_t j = 0; j < perGroup; ++j)
            append(pool[(2 * j + 1) * pool.size() / (2 * perGroup)], group);
    };
    stratify(capped, "capped");
    stratify(matched, "matched");
    stratify(different, "different");
    return result;
}

// Decode a captured HDR 2x32 displacement exactly onto the oracle grid.
// Binary32 subnormals have the minimum normal exponent and no leading one.
// Add the two signed significands as integers, avoiding a binary64 sum.
Integer
DecodePair(int64_t exponent, uint32_t head, uint32_t tail, int bits)
{
    Integer result;
    for (const uint32_t word : {head, tail}) {
        constexpr int fraction = 23;
        const auto field = (word >> fraction) & 255u;
        ASSERT_TRUE(field < 255);
        const auto hidden = 1u << fraction;
        const auto magnitude = (word & (hidden - 1)) + (field ? hidden : 0u);
        if (!magnitude)
            continue;
        ASSERT_TRUE(exponent >= -bits && exponent <= 3);
        const auto shift = bits + exponent + std::max(field, 1u) - 127 - fraction;
        ASSERT_TRUE(shift >= 0);
        Integer part;
        mpz_set_ui(part, magnitude);
        mpz_mul_2exp(part, part, static_cast<mp_bitcnt_t>(shift));
        if (word >> 31)
            mpz_sub(result, result, part);
        else
            mpz_add(result, result, part);
    }
    return result;
}

// TestLAPair records the same hierarchy twice with AT switched on/off.
// Split changes by whether the original v2/v3 comparison could detect
// them. Compare both the exact raster and the captured device coordinate.
std::vector<Sample>
SelectTransform(const std::filesystem::path &planes, unsigned view, uint32_t limit, int bits)
{
    const auto stem = "frame-" + std::to_string(view);
    const auto v2 = ReadPlane(planes / (stem + "-2.bin"));
    const auto v3 = ReadPlane(planes / (stem + "-3.bin"));
    constexpr size_t stride = 4093; // TestLAPair::SampleStride
    struct Capture {
        uint32_t m_Count;
        std::optional<Point> m_Offset;
        uint32_t m_AfterTransform;
    };
    std::vector<Capture> on, off;
    std::ifstream file{planes / ("steps-" + std::to_string(view) + ".txt")};
    ASSERT_TRUE(file.good());
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream row{line};
        int builder, traversal, enabled;
        uint32_t index, cap, length, afterTransform, afterRows, cursor, count;
        row >> builder >> traversal >> enabled >> index >> cap >> length >> afterTransform >>
            afterRows >> cursor >> count;
        ASSERT_TRUE(row && builder == 3 && traversal == 3 && (enabled == 0 || enabled == 1));
        auto &target = enabled ? on : off;
        ASSERT_TRUE(index == stride * target.size() && index < v3.size() && cap == limit && length > 0);
        ASSERT_TRUE(afterTransform <= afterRows && afterRows <= count && count <= limit);
        ASSERT_TRUE((enabled || !afterTransform) && (!enabled || v3[index] == count));
        Capture entry{count, std::nullopt, afterTransform};
        if (afterRows < limit) {
            // The handoff delta precedes the two parameter components.
            const auto read = [&] {
                int64_t exponent;
                uint32_t head, tail;
                row >> exponent >> head >> tail;
                ASSERT_TRUE(bool(row));
                return DecodePair(exponent, head, tail, bits);
            };
            read();
            read();
            entry.m_Offset = Point{read(), read()};
        }
        target.push_back(std::move(entry));
    }
    ASSERT_TRUE(file.eof() && on.size() == off.size() && on.size() == (v3.size() + stride - 1) / stride);
    std::vector<size_t> shared, different, controls;
    for (size_t i = 0; i < on.size(); ++i) {
        const auto &a = on[i];
        const auto &b = off[i];
        // A capped AT-only handoff has no scalar trace. Never silently
        // drop a changed row or claim that such a handoff was observed.
        if (!a.m_Offset || !b.m_Offset) {
            ASSERT_TRUE(a.m_Count == limit && b.m_Count == limit);
            continue;
        }
        ASSERT_TRUE(mpz_cmp(a.m_Offset->m_X, b.m_Offset->m_X) == 0 &&
                    mpz_cmp(a.m_Offset->m_Y, b.m_Offset->m_Y) == 0);
        if (a.m_Count == b.m_Count) {
            if (a.m_Count < limit)
                controls.push_back(i);
        } else if (v2[i * stride] == a.m_Count)
            shared.push_back(i);
        else
            different.push_back(i);
    }
    std::vector<Sample> cases;
    const auto select = [&](const auto &group, size_t budget, const std::string &label) {
        const size_t n = std::min(budget, group.size());
        for (size_t j = 0; j < n; ++j) {
            const auto i = group[n == 1 ? 0 : j * (group.size() - 1) / (n - 1)];
            cases.push_back({i * stride, on[i].m_Count, off[i].m_Count, label});
            cases.push_back({i * stride,
                             on[i].m_Count,
                             off[i].m_Count,
                             "pair-" + label,
                             on[i].m_Offset,
                             on[i].m_AfterTransform});
        }
    };
    select(shared, 32, "shared");
    select(different, 32, "different");
    select(controls, 8, "control");
    ASSERT_FALSE(cases.empty());
    return cases;
}

std::filesystem::path
StudyDirectory()
{
    const auto &options = TestFramework::CurrentOptions();
    ASSERT_FALSE(options.OutputDirectory.empty());
    const auto directory = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(directory);
    return directory;
}

void
SetCamera(Fractal &camera, unsigned view)
{
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(view, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.ResetDimensions(WidthPixels, HeightPixels, 1);
}

const char *
Describe(Verdict verdict)
{
    switch (verdict) {
        case Verdict::Escaped:
            return "escaped";
        case Verdict::Capped:
            return "capped";
        case Verdict::Overlap:
            return "overlap";
        case Verdict::Budget:
            return "budget";
        case Verdict::ModelOutside:
            return "outside";
    }
    return "invalid";
}
} // namespace

TEST(LAAccuracy_DiskBlocks)
{
    constexpr int bits = 512;
    constexpr int accuracy = 128;
    constexpr uint32_t steps = 127;
    const auto noDeadline = std::chrono::steady_clock::time_point::max();
    Point c;
    mpz_setbit(c.m_X, bits - 1);
    mpz_neg(c.m_X, c.m_X);
    const Oracle bounded{c, bits, 32, Upper::Power(-192), accuracy};
    Point small;
    mpz_setbit(small.m_Y, bits - 200);
    const auto dc = Disk::FromGrid(small, bits, accuracy + 64, {});
    const auto skipped = bounded.Evaluate(dc, steps, noDeadline, true);
    const auto exact = bounded.Evaluate(dc, steps, noDeadline, false);
    ASSERT_TRUE(skipped.m_Verdict == Verdict::Capped && exact.m_Verdict == Verdict::Capped);
    ASSERT_EQ(skipped.m_Prefix, steps);
    ASSERT_TRUE(skipped.m_Longest >= 8 && skipped.m_Rebases > 1 && skipped.m_Scalar < steps);
    ASSERT_EQ(exact.m_Scalar, steps);
    ASSERT_TRUE(bounded.Evaluate(dc, steps, {}, true).m_Verdict == Verdict::Budget);

    const Oracle simple{Point{}, bits, 8, Upper::Power(5), accuracy};
    // c = 3/2 escapes on the second attempt, with a nonzero margin.
    Disk parameter;
    mpz_set_ui(parameter.m_Center.m_X, 3);
    parameter.m_Exponent = -1;
    parameter.Trim(accuracy);
    const auto escape = simple.Evaluate(parameter, steps, noDeadline, true);
    ASSERT_TRUE(escape.m_Verdict == Verdict::Escaped);
    ASSERT_EQ(escape.m_Prefix, 1u);
    ASSERT_TRUE(simple.Evaluate(parameter, 1, noDeadline, true).m_Verdict == Verdict::Capped);
    mpz_set_ui(parameter.m_Center.m_X, 4);
    parameter.Trim(accuracy);
    ASSERT_TRUE(Upper{}.Outside(parameter.m_Center, parameter.m_Exponent));
    ASSERT_FALSE(Upper::Power(-12).Outside(parameter.m_Center, parameter.m_Exponent));
    mpz_set_ui(parameter.m_Center.m_X, 5);
    parameter.Trim(accuracy);
    ASSERT_EQ(simple.Evaluate(parameter, steps, noDeadline, true).m_Prefix, 0u);
    ASSERT_FALSE(Upper::Power(0) + Upper::Power(-21824) <= Upper::Power(0));
}

TEST(LAAccuracy_ReturnMap)
{
    constexpr int bits = 512;
    constexpr int precision = 224;
    constexpr uint32_t length = 7;
    constexpr uint32_t limit = 103;
    const auto noDeadline = std::chrono::steady_clock::time_point::max();
    const ReturnMap bounded{Point{}, bits, precision, 3, length, Upper::Power(-6), Upper::Power(-10)};
    // A separate small domain is needed for the truncated map. Use a
    // nonzero displacement so the v terms and discarded tail participate.
    Point offset;
    mpz_setbit(offset.m_Y, bits - 12);
    const auto dc = Disk::FromGrid(offset, bits, precision, {});
    const auto byBlocks = bounded.Evaluate(dc, limit, noDeadline, true);
    const auto byScalar = bounded.Evaluate(dc, limit, noDeadline, false);
    ASSERT_TRUE(byBlocks.m_Verdict == Verdict::Capped && byScalar.m_Verdict == Verdict::Capped);
    ASSERT_EQ(byBlocks.m_Blocks, limit / length);
    ASSERT_EQ(byBlocks.m_Scalar, limit % length);
    ASSERT_EQ(byBlocks.m_Prefix, byScalar.m_Prefix);
    ASSERT_TRUE(bounded.Evaluate(dc, limit, {}, true).m_Verdict == Verdict::Budget);

    // An escaping parameter fits the two-step enclosure only at the
    // origin. Near 3/4 the walk returns to scalar steps and rejects z3.
    Point center;
    mpz_setbit(center.m_X, bits - 1);
    mpz_setbit(center.m_X, bits - 2);
    const ScalarOracle scalar{center, bits, precision};
    ASSERT_EQ(scalar.Evaluate(offset, limit, noDeadline).m_Prefix, 2u);
    ASSERT_TRUE(scalar.Evaluate(offset, 2, noDeadline).m_Verdict == Verdict::Capped);
    ASSERT_TRUE(scalar.Evaluate(offset, limit, {}).m_Verdict == Verdict::Budget);
    const ReturnMap escaping{center, bits, precision, 2, 2, Upper::Power(-4), Upper::Power(-10)};
    const auto escape = escaping.Evaluate(dc, limit, noDeadline, true);
    ASSERT_TRUE(escape.m_Verdict == Verdict::Escaped);
    ASSERT_EQ(escape.m_Blocks, 1u);
    ASSERT_EQ(escape.m_Prefix, 2u);
    ASSERT_EQ(escape.m_Prefix, escaping.Evaluate(dc, limit, noDeadline, false).m_Prefix);
}

namespace {
enum class Planes { Publication, Hierarchy, Transform, Holdout };

void
CheckCountPlanes(unsigned view, Planes kind, uint32_t anchorLength)
{
    // Only the opt-in CPU proof export consumes externally captured frames.
    const auto saved = Platform::EnvironmentVariable("FS_PUBLICATION_PLANES");
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces || !saved)
        return;
    const auto directory = StudyDirectory();
    const auto planes = std::filesystem::absolute(*saved);
    const auto stop = std::chrono::steady_clock::now() + std::chrono::minutes(90);
    const bool native = kind != Planes::Publication;
    const bool transform = kind == Planes::Transform;
    const auto stem = "frame-" + std::to_string(view);

    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, view);
    const auto limit = camera.GetNumIterations<uint32_t>();
    const auto &box = camera.GetPtz();
    const int bits = int(HighPrecision::defaultPrecisionInBits()) + 2048;
    const bool holdout = kind == Planes::Holdout;
    const auto samples =
        holdout     ? SelectHoldout(planes / (stem + "-2.bin"), planes / (stem + "-3.bin"), limit)
        : transform ? SelectTransform(planes, view, limit, bits)
                    : SelectSamples(planes / (native ? stem + "-2.bin" : "st-v3.bin"),
                                    planes / (native ? stem + "-3.bin" : "direct-v3.bin"),
                                    limit);
    const auto filename = holdout     ? stem + "-holdout.txt"
                          : transform ? stem + "-transform.txt"
                          : native    ? stem + "-oracle.txt"
                                      : "publication-oracle.txt";
    std::ofstream report{directory / filename};
    report << "group index x y "
           << (transform ? "on off"
               : native  ? "v2 v3"
                         : "st direct")
           << " accuracy grid verdict prefix scalar blocks longest rebases errorExp "
           << (native ? "degree" : "ms") << '\n';
    if (view == 14) {
        ASSERT_EQ(limit, Limit);
        ASSERT_EQ(bits, 23872);
    }
    const Axis x{box.GetMinX(), box.GetMaxX(), WidthPixels, bits};
    const Axis y{box.GetMaxY(), box.GetMinY(), HeightPixels, bits};
    const Point center{x.m_Center, y.m_Center};
    const auto pitch = Norm(Point{x.m_Span, y.m_Span}, -bits);
    ASSERT_FALSE(pitch.Empty());
    if (view == 14)
        ASSERT_TRUE(pitch <= Upper::Power(-21000));

    // Spend a bounded share on every sample. A second pass increases
    // precision for overlaps and checks completed cases against a different
    // partition. Timeout or overlap is never classified by agreement.
    // The host allocator serializes MPIR temporaries across workers.
    constexpr unsigned workers = 2;
    struct Answer {
        Evidence m_First;
        unsigned m_Checked{};
    };
    std::vector<Answer> answers(samples.size());
    const auto complete = [](const Answer &answer) { return answer.m_Checked >= 2; };
    const auto evaluate = [&](const auto &oracle, int accuracy, int degree) {
        std::atomic<size_t> next{};
        std::mutex output;
        const auto run = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= samples.size())
                    return;
                auto &prior = answers[i];
                if (complete(prior))
                    continue;
                const auto &sample = samples[i];
                const auto column = uint32_t(sample.m_Index % WidthPixels);
                const auto row = uint32_t(sample.m_Index / WidthPixels);
                Point offset;
                x.Offset(offset.m_X, column);
                y.Offset(offset.m_Y, row);
                if (sample.m_DeviceOffset) {
                    // Catch coordinate sign, stride or origin mistakes before
                    // attributing any escape difference to arithmetic.
                    Point difference;
                    mpz_sub(difference.m_X, offset.m_X, sample.m_DeviceOffset->m_X);
                    mpz_sub(difference.m_Y, offset.m_Y, sample.m_DeviceOffset->m_Y);
                    ASSERT_TRUE(Norm(difference, -bits) <= pitch * Upper::Power(-36));
                    offset = *sample.m_DeviceOffset;
                }
                const auto before = std::chrono::steady_clock::now();
                const auto budget = std::chrono::seconds(accuracy == 160 ? 40 : 180);
                const auto deadline = std::min(stop, before + budget);
                const auto proof = [&] {
                    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(oracle)>, ScalarOracle>) {
                        return oracle.Evaluate(offset, limit, deadline);
                    } else {
                        const auto dc =
                            Disk::FromGrid(offset, bits, accuracy + 64, Upper::Power(1 - bits));
                        return oracle.Evaluate(dc, limit, deadline, true);
                    }
                }();
                const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - before);
                if (proof.m_Verdict == Verdict::Capped || proof.m_Verdict == Verdict::Escaped) {
                    if (prior.m_Checked != 0) {
                        ASSERT_EQ(prior.m_First.m_Prefix, proof.m_Prefix);
                        ASSERT_TRUE(prior.m_First.m_Verdict == proof.m_Verdict);
                    } else {
                        prior.m_First = proof;
                    }
                    ++prior.m_Checked;
                }
                std::lock_guard lock{output};
                report << sample.m_Group << ' ' << sample.m_Index << ' ' << column << ' ' << row << ' '
                       << sample.m_First << ' ' << sample.m_Second << ' ' << accuracy << ' ' << bits
                       << ' ' << Describe(proof.m_Verdict) << ' ' << proof.m_Prefix << ' '
                       << proof.m_Scalar << ' ' << proof.m_Blocks << ' ' << proof.m_Longest << ' '
                       << proof.m_Rebases << ' ' << proof.m_ErrorExponent << ' '
                       << (native ? degree : elapsed.count()) << '\n';
                report.flush();
                ASSERT_TRUE(report.good());
            }
        };
        std::vector<std::future<void>> tasks;
        for (unsigned i = 0; i < workers; ++i)
            tasks.push_back(std::async(std::launch::async, run));
        for (auto &task : tasks)
            task.get();
    };
    // The two shorter views permit two full scalar replays. The first
    // pass already needs thousands of bits at the late View 5 escapes.
    // Keep a third, wider tier for overlaps, never for a tie-break.
    const auto schedule = view == 5    ? std::vector<int>{1920, 2176, 2368}
                          : view == 11 ? std::vector<int>{3200, 3840, 4544}
                                       : std::vector<int>{160, 640, 1280, 1536};
    for (int accuracy : schedule) {
        if (std::chrono::steady_clock::now() >= stop ||
            std::all_of(answers.begin(), answers.end(), complete))
            break;
        if (view == 5 || view == 11) {
            const ScalarOracle oracle{center, bits, accuracy};
            evaluate(oracle, accuracy, 0);
        } else if (view == 28) {
            // View 28 lies near a 16045-step return at |z| about 2^-76.
            // The first step sees z^2. A generous 2^-146 bound leaves
            // room for excursions and is checked again at every skip.
            const int degree = accuracy == 160 ? 4 : accuracy == 640 ? 6 : accuracy == 1280 ? 8 : 10;
            const ReturnMap oracle{
                center, bits, accuracy + 64, degree, anchorLength, Upper::Power(-146), pitch};
            evaluate(oracle, accuracy, degree);
        } else {
            const Oracle oracle{center, bits, anchorLength, pitch, accuracy};
            evaluate(oracle, accuracy, 0);
        }
    }
    report.close();
    ASSERT_TRUE(report.good());
    // The authoritative report distinguishes exhaustion from an
    // inconclusive comparison. An incomplete sample set fails the study.
    ASSERT_TRUE(std::all_of(answers.begin(), answers.end(), complete));
}
} // namespace

TEST(LAAccuracy_Publication14) { CheckCountPlanes(14, Planes::Publication, AnchorLength); }

TEST(LAAccuracy_Holdout5) { CheckCountPlanes(5, Planes::Holdout, 0); }

TEST(LAAccuracy_Holdout11) { CheckCountPlanes(11, Planes::Holdout, 0); }

TEST(LAAccuracy_Holdout14) { CheckCountPlanes(14, Planes::Holdout, AnchorLength); }

TEST(LAAccuracy_Holdout28) { CheckCountPlanes(28, Planes::Holdout, 16'045); }

TEST(LAAccuracy_Native5) { CheckCountPlanes(5, Planes::Hierarchy, 0); }

TEST(LAAccuracy_Native11) { CheckCountPlanes(11, Planes::Hierarchy, 0); }

TEST(LAAccuracy_Native14) { CheckCountPlanes(14, Planes::Hierarchy, AnchorLength); }

TEST(LAAccuracy_Native28) { CheckCountPlanes(28, Planes::Hierarchy, 16'045); }

TEST(LAAccuracy_Transform5) { CheckCountPlanes(5, Planes::Transform, 0); }

TEST(LAAccuracy_Transform11) { CheckCountPlanes(11, Planes::Transform, 0); }

TEST(LAAccuracy_Transform14) { CheckCountPlanes(14, Planes::Transform, AnchorLength); }

TEST(LAAccuracy_Transform28) { CheckCountPlanes(28, Planes::Transform, 16'045); }

TEST(LAAccuracy_TransformOrder28)
{
    const auto saved = Platform::EnvironmentVariable("FS_PUBLICATION_PLANES");
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces || !saved)
        return;
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, 28);
    const auto limit = camera.GetNumIterations<uint32_t>();
    const auto &box = camera.GetPtz();
    const int bits = int(HighPrecision::defaultPrecisionInBits()) + 2048;
    const Axis x{box.GetMinX(), box.GetMaxX(), WidthPixels, bits};
    const Axis y{box.GetMaxY(), box.GetMinY(), HeightPixels, bits};
    const Point center{x.m_Center, y.m_Center};
    const auto pitch = Norm(Point{x.m_Span, y.m_Span}, -bits);
    const auto planes = std::filesystem::absolute(*saved);
    const auto samples = SelectTransform(planes, 28, limit, bits);
    const auto reconstructed = RebuildTransforms(camera, bits, planes, StudyDirectory());
    constexpr uint32_t length = 16'045;
    std::ofstream report{StudyDirectory() / "frame-28-order.txt"};
    report << "index handoff model precision verdict prefix scalar blocks\n";
    // Two independently built coefficient enclosures. These are comparisons
    // between mathematical models, never GPU performance measurements.
    const ReturnMap first{center, bits, 704, 6, length, Upper::Power(-146), pitch};
    const ReturnMap second{center, bits, 1344, 8, length, Upper::Power(-146), pitch};
    // Keep storage precision separate from the arithmetic precision of
    // each walk. The 48-bit control is uniform, unlike a pair of floats.
    const auto controls = std::vector<int>{48, 53, 64, 80, 96};
    std::vector<TransformFields> rounded;
    std::ofstream fields{StudyDirectory() / "frame-28-fields.txt"};
    fields << "width grid field x y\n";
    for (int width : controls) {
        const auto &a = rounded.emplace_back(first.Rounded(bits, width));
        const auto b = second.Rounded(bits, width);
        const auto store = [&](const char *name, const Point &p, const Point &q) {
            ASSERT_TRUE(mpz_cmp(p.m_X, q.m_X) == 0 && mpz_cmp(p.m_Y, q.m_Y) == 0);
            const auto decimal = [](const Integer &v) {
                std::vector<char> digits(mpz_sizeinbase(v, 10) + 3);
                return std::string(mpz_get_str(digits.data(), 10, v));
            };
            fields << width << ' ' << bits << ' ' << name << ' ' << decimal(p.m_X) << ' '
                   << decimal(p.m_Y) << '\n';
        };
        store("RefC", a.m_Reference, b.m_Reference);
        store("CCoeff", a.m_Parameter, b.m_Parameter);
        store("InvZCoeff", a.m_Inverse, b.m_Inverse);
    }
    fields.close();
    ASSERT_TRUE(fields.good());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(30);
    for (const auto &sample : samples) {
        if (!sample.m_DeviceOffset)
            continue;
        const auto compare = [&](const char *name, const auto &evaluate) {
            const auto run = [&](const ReturnMap &map, int precision) {
                const auto dc = Disk::FromGrid(*sample.m_DeviceOffset, bits, precision, {});
                const auto result = evaluate(map, dc);
                report << sample.m_Index << ' ' << sample.m_AfterTransform << ' ' << name << ' '
                       << precision << ' ' << Describe(result.m_Verdict) << ' ' << result.m_Prefix << ' '
                       << result.m_Scalar << ' ' << result.m_Blocks << '\n';
                report.flush();
                ASSERT_TRUE(report.good());
                ASSERT_TRUE(result.m_Verdict != Verdict::Budget && result.m_Verdict != Verdict::Overlap);
                return result;
            };
            const auto a = run(first, 704);
            const auto b = run(second, 1344);
            ASSERT_TRUE(a.m_Verdict == b.m_Verdict);
            ASSERT_EQ(a.m_Prefix, b.m_Prefix);
        };
        const auto ideal = [&](ReturnMap::Order order, const char *name) {
            compare(name, [&](const ReturnMap &map, const Disk &dc) {
                return map.Model(dc, sample.m_AfterTransform, order, limit, deadline);
            });
        };
        const auto encoded = [&](const TransformFields &fields, const char *name) {
            compare(name, [&](const ReturnMap &map, const Disk &dc) {
                return map.Encoded(dc, sample.m_AfterTransform, fields, bits, limit, deadline);
            });
        };
        ideal(ReturnMap::Order::Linear, "linear");
        ideal(ReturnMap::Order::OnlySquaredState, "uu");
        ideal(ReturnMap::Order::Quadratic, "quadratic");
        encoded(reconstructed.m_Builder, "builder");
        encoded(reconstructed.m_Pair, "pair");
        for (size_t i = 0; i < controls.size(); ++i) {
            const auto name = "round" + std::to_string(controls[i]);
            encoded(rounded[i], name.c_str());
        }
    }
}

namespace {
// Only model construction and host replay here. CPU arithmetic on a pair
// does not emulate all device instructions, in particular flush-to-zero.
using HostOrbit = PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable>;
using PairWord = CudaDblflt<MattDblflt>;
using PairSample = HDRFloat<PairWord>;
using PairTable = LAReference<uint32_t, PairSample, PairWord, PerturbExtras::Disable>;

// A portable logical representation, independent of C++ object padding.
// Compare the entire stream across builds. Zero signs, shared exponents,
// fallback links, terminal rows and both threshold fields all matter.
template <class T>
void
EncodeScalar(std::vector<uint64_t> &words, const HDRFloat<T> &x)
{
    const auto m = x.getMantissa();
    if constexpr (std::is_same_v<T, PairWord>) {
        words.push_back(uint64_t(std::bit_cast<uint32_t>(m.d.head)) |
                        (uint64_t(std::bit_cast<uint32_t>(m.d.tail)) << 32));
    } else if constexpr (std::is_same_v<T, double>) {
        words.push_back(std::bit_cast<uint64_t>(m));
    } else {
        words.push_back(std::bit_cast<uint32_t>(m));
    }
    words.push_back(static_cast<uint64_t>(x.getExp()));
}

template <class T>
void
EncodeComplex(std::vector<uint64_t> &words, const HDRFloatComplex<T> &x)
{
    EncodeScalar(words, x.getRe());
    EncodeScalar(words, x.getIm());
}

template <class Table>
std::vector<uint64_t>
TableWords(const Table &table)
{
    const auto &stages = table.GetLAStages();
    const auto count = table.LogicalRows();
    std::vector<uint64_t> words{stages.GetSize(), count};
    words.reserve(2 + 4 * stages.GetSize() + 18 * count);
    for (size_t i = 0; i < stages.GetSize(); ++i) {
        const auto &stage = stages[i];
        words.push_back(stage.LAIndex);
        words.push_back(stage.MacroItCount);
        EncodeScalar(words, stage.LAThresholdC);
    }
    for (size_t i = 0; i < count; ++i) {
        const auto row = table.LogicalRow(i);
        EncodeComplex(words, row.Ref);
        EncodeComplex(words, row.ZCoeff);
        EncodeComplex(words, row.CCoeff);
        EncodeScalar(words, row.LAThreshold);
        EncodeScalar(words, row.LAThresholdC);
        words.push_back(row.LAi.StepLength);
        words.push_back(row.LAi.NextStageLAIndex);
    }
    return words;
}

template <class Table>
void
RecordTable(const std::filesystem::path &directory,
            const std::string &name,
            const Table &table,
            const std::vector<uint64_t> &words)
{
    std::ofstream fields{directory / (name + ".fields"), std::ios::binary};
    fields.write(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint64_t));
    fields.close();
    ASSERT_TRUE(fields.good());
    // The normal metadata writer emits the AT and its scalar coefficients
    // using the cache's integer encoding, outside every timing interval.
    std::ofstream metadata{directory / (name + ".metadata")};
    ASSERT_TRUE(table.WriteMetadata(metadata));
    metadata.close();
    ASSERT_TRUE(metadata.good());
}

template <class IterType, class T, PerturbExtras extras>
const auto *
Reference(RefOrbitCalc &calculator, const PointZoomBBConverter &box)
{
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calculator.ResetGuess((box.GetMinX() + box.GetMaxX()) / HighPrecision{2},
                          (box.GetMinY() + box.GetMaxY()) / HighPrecision{2});
    const auto *original =
        calculator.GetAndCreateUsefulPerturbationResults<IterType,
                                                         HDRFloat<T>,
                                                         T,
                                                         extras,
                                                         RefOrbitCalc::Extras::None>(box);
    ASSERT_TRUE(original && original->GetCountOrbitEntries() > 1);
    return original;
}

// The normal cache writer emits the raw shared exponent and binary64
// patterns. Each binary32 component is widened exactly for serialization.
// Decode them separately on the integer grid to avoid renormalizing or
// summing a head-tail pair through a host floating point operation.
TransformFields
ReadTransform(const std::filesystem::path &path, int bits, bool pair)
{
    std::ifstream input{path};
    ASSERT_TRUE(input.good());
    bool enabled = false;
    bool length = false;
    std::optional<Point> reference, parameter, inverse;
    std::string line;
    while (std::getline(input, line)) {
        if (line == "UseAT(bool): 1")
            enabled = true;
        if (line == "StepLength: 16045")
            length = true;
        std::istringstream row{line};
        std::string key;
        row >> key;
        if (key != "RefC:" && key != "CCoeff:" && key != "InvZCoeff:")
            continue;
        const auto read = [&](const char *label) {
            std::string name, value;
            row >> name >> value;
            ASSERT_TRUE(row && name == label);
            return std::stoull(value, nullptr, 16);
        };
        const auto real = read(pair ? "mantissaOneBits(base16):" : "mantissaRealBits(base16):");
        const auto realLow = pair ? read("mantissaTwoBits(base16):") : 0;
        const auto imag = read(pair ? "mantissaOneBits(base16):" : "mantissaImagBits(base16):");
        const auto imagLow = pair ? read("mantissaTwoBits(base16):") : 0;
        const auto exponent = std::bit_cast<int64_t>(read("exp2(base16):"));
        ASSERT_TRUE(-bits < exponent && exponent < bits);
        const auto component = [&](uint64_t high, uint64_t low) {
            Integer result;
            for (const auto word : {high, low}) {
                const double value = std::bit_cast<double>(word);
                ASSERT_TRUE(std::isfinite(value));
                if (pair)
                    ASSERT_TRUE(static_cast<double>(static_cast<float>(value)) == value);
                if (value == 0)
                    continue;
                int scale;
                constexpr int digits = std::numeric_limits<double>::digits;
                const auto fraction = std::frexp(value, &scale);
                const auto shift = bits + exponent + scale - digits;
                ASSERT_TRUE(shift >= 0);
                Integer term;
                mpz_set_d(term, std::ldexp(fraction, digits));
                mpz_mul_2exp(term, term, static_cast<mp_bitcnt_t>(shift));
                mpz_add(result, result, term);
            }
            return result;
        };
        auto &field = key == "RefC:" ? reference : key == "CCoeff:" ? parameter : inverse;
        ASSERT_FALSE(field.has_value());
        field = Point{component(real, realLow), component(imag, imagLow)};
    }
    ASSERT_TRUE(input.eof() && enabled && length && reference && parameter && inverse);
    return {*reference, *parameter, *inverse};
}

TransformTables
RebuildTransforms(Fractal &camera,
                  int bits,
                  const std::filesystem::path &planes,
                  const std::filesystem::path &directory)
{
    // The archived GPU study retained counts and shape, but no table
    // bytes. Reconstruct using the authoritative CPU orbit and reject a
    // different shape. Matching dimensions alone cannot prove equal rows.
    std::ifstream build{planes / "build-28.txt"};
    std::string kind;
    uint64_t first, second, entries, period, limit, start, finish;
    build >> kind >> first >> second >> entries >> period >> limit >> start >> finish;
    ASSERT_TRUE(build && kind == "orbit" && limit == camera.GetNumIterations<uint32_t>());
    RefOrbitCalc calculator(camera, UINT64_MAX);
    const auto *source =
        Reference<uint32_t, double, PerturbExtras::Disable>(calculator, camera.GetPtz());
    ASSERT_EQ(entries, source->GetCountOrbitEntries());
    ASSERT_EQ(period, source->GetPeriodMaybeZero());
    const auto parameters = FractalShark::LAv3::ConstructionParameters(camera.GetLAParameters());
    LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> table{
        parameters, true, AddPointOptions::DontSave, L"", L""};
    table.GenerateApproximationData(*source, source->GetMaxRadius(), true);
    PairTable pair{AddPointOptions::DontSave, L"", L""};
    pair.CopyLAReference(table);
    ASSERT_TRUE(table.IsValid() && pair.IsValid() && table.ValidateTables() && pair.ValidateTables());
    for (const unsigned version : {2u, 3u}) {
        uint64_t recorded, stages, rows;
        build >> kind >> recorded >> stages >> rows >> start >> finish;
        ASSERT_TRUE(build && kind == "table" && recorded == version);
        if (version == 3) {
            ASSERT_EQ(stages, pair.GetLAStageCount());
            ASSERT_EQ(rows, pair.GetLAs().GetSize());
        }
    }
    const auto extract = [&](const auto &hierarchy, const std::string &name, bool converted) {
        const auto path = directory / (name + ".metadata");
        std::ofstream output{path};
        ASSERT_TRUE(hierarchy.WriteMetadata(output));
        output.close();
        ASSERT_TRUE(output.good());
        return ReadTransform(path, bits, converted);
    };
    return {extract(table, "order28-double", false), extract(pair, "order28-pair", true)};
}

// Reuse is legal for the same stored samples. The hierarchy, including
// the AT policy, is replaceable. A fresh lookup must be indistinguishable
// from rebuilding on the original double source and then converting.
template <class IterType, PerturbExtras extras>
void
CheckHierarchyLifetime()
{
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(5, false);
    // Both the native and converted lookups must request the same storage
    // as the source. A different method intentionally misses the cache.
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    camera.SetOrbitStorage({RefOrbitVectorMethod<extras>});
    camera.SetIterType(sizeof(IterType) == 4 ? IterTypeEnum::Bits32 : IterTypeEnum::Bits64);
    camera.SetNumIterations<IterType>(18'000);
    constexpr auto v2 = RefOrbitCalc::Extras::IncludeLAv2;
    constexpr auto v3 = RefOrbitCalc::Extras::IncludeLAv3;
    constexpr auto none = RefOrbitCalc::Extras::None;
    const auto &box = camera.GetPtz();
    RefOrbitCalc cache{camera, UINT64_MAX};
    cache.SetOptions(AddPointOptions::DontSave);
    const auto *source = Reference<IterType, double, extras>(cache, box);
    const auto *original = source->GetOrbitData();
    const auto sourceId = source->GetGenerationNumber();
    const auto fetch = [&]<RefOrbitCalc::Extras mode, class Output>() {
        return cache.GetAndCreateUsefulPerturbationResults<IterType,
                                                           HDRFloat<double>,
                                                           double,
                                                           extras,
                                                           mode,
                                                           Output>(box);
    };
    const auto peek = [&]<RefOrbitCalc::Extras mode, class Output>() {
        return cache
            .GetUsefulPerturbationResults<IterType, HDRFloat<double>, double, extras, mode, Output>();
    };

    ASSERT_TRUE(source->GetLaReference() == nullptr);
    ASSERT_TRUE((peek.template operator()<v3, PairSample>() == nullptr));
    const auto *pair = fetch.template operator()<v3, PairSample>();
    ASSERT_TRUE(pair && pair->GetLaReference() && pair->GetLaReference()->ValidateTables());
    ASSERT_TRUE(source->GetLaReference() && source->GetLaReference()->ValidateTables());
    const auto expected = TableWords(*pair->GetLaReference());
    const auto pairId = pair->GetGenerationNumber();
    const auto *converted = pair->GetOrbitData();
    const auto initialUpload = pair->GetUploadGeneration();
    ASSERT_EQ(pair->GetConversionSourceGeneration(), sourceId);
    ASSERT_TRUE((peek.template operator()<v3, PairSample>() == pair));
    ASSERT_TRUE((peek.template operator()<v2, PairSample>() == nullptr));
    ASSERT_TRUE((fetch.template operator()<v3, PairSample>() == pair));
    ASSERT_EQ(initialUpload, pair->GetUploadGeneration());

    // A native double request needs a different AT exponent policy.
    // It can replace the source hierarchy without invalidating a good
    // converted table, whose sample lineage has not changed.
    ASSERT_TRUE((peek.template operator()<v3, HDRFloat<double>>() == nullptr));
    ASSERT_TRUE((fetch.template operator()<v3, HDRFloat<double>>() == source));
    ASSERT_TRUE((peek.template operator()<v3, HDRFloat<double>>() == source));
    ASSERT_TRUE((fetch.template operator()<v3, PairSample>() == pair));
    ASSERT_EQ(pair->GetUploadGeneration(), initialUpload);

    ASSERT_TRUE((fetch.template operator()<v2, PairSample>() == pair));
    const auto v2Upload = pair->GetUploadGeneration();
    ASSERT_TRUE(v2Upload > initialUpload);
    ASSERT_TRUE((peek.template operator()<v3, PairSample>() == nullptr));
    ASSERT_TRUE((fetch.template operator()<v3, PairSample>() == pair));
    ASSERT_TRUE(pair->GetUploadGeneration() > v2Upload);
    ASSERT_TRUE(TableWords(*pair->GetLaReference()) == expected);

    auto &settings = camera.GetLAParameters();
    const auto defaults = settings;
    const auto previous = pair->GetUploadGeneration();
    settings.AdjustLAThresholdCScaleExponent(-1);
    ASSERT_TRUE((peek.template operator()<v3, PairSample>() == nullptr));
    ASSERT_TRUE((fetch.template operator()<v3, PairSample>() == pair));
    ASSERT_TRUE(pair->GetUploadGeneration() > previous);
    ASSERT_TRUE(TableWords(*pair->GetLaReference()) != expected);
    const auto changed = pair->GetUploadGeneration();
    settings = defaults;
    cache.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
    ASSERT_TRUE(!source->GetLaReference() && !pair->GetLaReference());
    const auto detached = pair->GetUploadGeneration();
    ASSERT_TRUE(detached > changed);
    ASSERT_TRUE((peek.template operator()<none, PairSample>() == pair));
    ASSERT_TRUE((fetch.template operator()<none, PairSample>() == pair));
    ASSERT_EQ(pair->GetUploadGeneration(), detached);
    ASSERT_TRUE((fetch.template operator()<v3, PairSample>() == pair));
    ASSERT_TRUE(pair->GetUploadGeneration() > detached);
    ASSERT_TRUE(TableWords(*pair->GetLaReference()) == expected);
    ASSERT_EQ(pair->GetGenerationNumber(), pairId);
    ASSERT_EQ(source->GetGenerationNumber(), sourceId);
    ASSERT_TRUE(source->GetOrbitData() == original && pair->GetOrbitData() == converted);
    const auto lastUpload = pair->GetUploadGeneration();

    // Fresh allocation must not revive an old upload, even after a full
    // clear. Compare all logical row words, including fallback links.
    cache.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    ASSERT_TRUE((peek.template operator()<none, PairSample>() == nullptr));
    const auto *fresh = fetch.template operator()<v3, PairSample>();
    ASSERT_TRUE(fresh && fresh->GetLaReference());
    ASSERT_TRUE(fresh->GetGenerationNumber() > lastUpload);
    ASSERT_TRUE(TableWords(*fresh->GetLaReference()) == expected);
    cache.SetReferencePrecisionOverride(1024);
    ASSERT_TRUE((peek.template operator()<none, PairSample>() == nullptr));
}

} // namespace

// Estimate row reuse apart from orbit compression. Full rows include
// absolute next-stage links, which usually differ even for an exactly
// repeating return. A second count keeps those links in a separate stream.
// Sorting the bounded test fixture avoids treating a hash collision as proof.
TEST(OrbitStorage_IndependentLAGrouping)
{
    RenderTests::ScopedDirectory directory{"OrbitStorage_IndependentLAGrouping"};
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera{96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    const bool measure = Platform::EnvironmentVariable("FS_ORBIT_STORAGE_BENCH") == "1";
    if (measure) {
        // Project large 64-bit references from row counts without allocating
        // a large fixture. Report the actual layout, including ABI padding.
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "LosslessLayout source_row="
            << sizeof(LAInfoDeep<uint64_t, HDRFloat<double>, double, PerturbExtras::Disable>)
            << " paired_row="
            << sizeof(LAInfoDeep<uint64_t,
                                 HDRFloat<CudaDblflt<MattDblflt>>,
                                 CudaDblflt<MattDblflt>,
                                 PerturbExtras::Disable>)
            << " construction=" << sizeof(LAConstructionInfo<HDRFloat<double>>)
            << " source_sample=" << sizeof(GPUReferenceIter<HDRFloat<double>, PerturbExtras::Disable>)
            << " paired_sample="
            << sizeof(GPUReferenceIter<HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable>)
            << " paired_waypoint="
            << sizeof(
                   GPUReferenceIter<HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::SimpleCompression>);
    }
    for (unsigned view : {5u, 28u}) {
        camera.View(view, false);
        camera.SetIterType(IterTypeEnum::Bits32);
        // Four stage-zero workers on the longer fixture exercise the
        // bounded merge on hosts with enough hardware threads.
        const auto longer = measure && Platform::EnvironmentVariable("FS_ORBIT_STORAGE_LONG") == "1";
        const uint32_t view28Limit = longer ? 1'000'000u : 200'000u;
        camera.SetNumIterations<uint32_t>(view == 28 ? view28Limit : 18'000u);
        ASSERT_TRUE(camera.SetRenderAlgorithm(
            GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
        RefOrbitCalc cache{camera, UINT64_MAX};
        cache.SetOptions(AddPointOptions::DontSave);
        cache.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
        const auto fetch = [&](bool encoded) {
            camera.SetOrbitStorage(
                {encoded ? RefOrbitStorageMode::LosslessFma : RefOrbitStorageMode::Uncompressed});
            return cache.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                               HDRFloat<double>,
                                                               double,
                                                               PerturbExtras::Disable,
                                                               RefOrbitCalc::Extras::IncludeLAv2>(
                camera.GetPtz());
        };
        for (auto grouping : {LAParameters::Grouping::Fine,
                              LAParameters::Grouping::Medium,
                              LAParameters::Grouping::Compact}) {
            camera.GetLAParameters().SetGrouping(grouping);
            const auto *raw = fetch(false);
            const auto *packed = fetch(true);
            ASSERT_TRUE(raw && packed && !raw->GetBlocks() && packed->GetBlocks());
            const auto &table = *packed->GetLaReference();
            const auto words = TableWords(table);
            ASSERT_TRUE(words == TableWords(*raw->GetLaReference()));
            if (view == 28 && grouping == LAParameters::Grouping::Fine) {
                for (auto storage : {AddPointOptions::DontSave, AddPointOptions::EnableWithoutSave}) {
                    LAConstructionStudy study{};
                    study.MergeRowLimit = 1;
                    LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> staged{
                        camera.GetLAParameters(), storage, L"staged.LAs", L"staged.LAStages"};
                    staged.ObserveConstruction(&study);
                    staged.GenerateApproximationData(*packed, packed->GetMaxRadius(), false);
                    ASSERT_TRUE(staged.ValidateTables());
                    ASSERT_TRUE(words == TableWords(staged));
                    ASSERT_TRUE(study.Identical);
                    ASSERT_EQ(study.Ranges, study.MergeBatches);
                    if (std::thread::hardware_concurrency() >= 4)
                        ASSERT_TRUE(study.MergeBatches > 1);
                }
            }
            if (!measure)
                continue;
            constexpr size_t rowWords = 18;
            const size_t first = 2 + 4 * table.GetLAStages().GetSize();
            const auto count = table.GetLAs().GetSize();
            // Count again after the normal conversion for the paired
            // upload. Two unequal double coefficients can share a pair.
            const auto measureRows = [&](const std::vector<uint64_t> &fields) {
                ASSERT_EQ(fields.size(), first + rowWords * count);
                std::vector<std::array<uint64_t, rowWords>> rows(count);
                for (size_t i = 0; i < count; ++i)
                    std::copy_n(fields.data() + first + rowWords * i, rowWords, rows[i].begin());
                const auto distinct = [&]() {
                    std::sort(rows.begin(), rows.end());
                    size_t unique = 0;
                    for (size_t i = 0; i < count; ++i)
                        unique += !i || rows[i] != rows[i - 1];
                    return unique;
                };
                const auto full = distinct();
                for (auto &row : rows)
                    row.back() = 0;
                return std::pair{full, distinct()};
            };
            const auto [full, withoutLink] = measureRows(words);
            PairTable pair{AddPointOptions::DontSave, L"", L""};
            pair.CopyLAReference(table);
            const auto [pairedFull, pairedWithoutLink] = measureRows(TableWords(pair));
            ASSERT_TRUE(pairedFull <= full && pairedWithoutLink <= withoutLink);
            const auto &storage = packed->GetBlocks()->GetView();
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "LosslessRows view=" << view << " divisor=" << static_cast<int>(grouping)
                << " samples=" << storage.Count << " physical=" << storage.PhysicalCount
                << " spans=" << storage.SpanCount << " bytes=" << storage.Bytes() << " rows=" << count
                << " distinct=" << full << " distinct_without_link=" << withoutLink
                << " paired_distinct=" << pairedFull << " paired_without_link=" << pairedWithoutLink;
        }
    }
}

// Compare the published field words, including terminal rows and the
// representation-specific shared exponent of each stored complex. A paired
// conversion must retain the very same logical order as its dense control.
TEST(LosslessRows_ConstructionAndCache)
{
    RenderTests::ScopedDirectory directory{"LosslessRows_ConstructionAndCache"};
    MPIRPrecision precision{256};
    Fractal camera{32, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(28, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(200000);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    camera.SetOrbitStorage({RefOrbitStorageMode::LosslessFmaBitmap});
    RefOrbitCalc cache{camera, UINT64_MAX};
    cache.SetOptions(AddPointOptions::DontSave);
    cache.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    const auto *orbit =
        cache.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                    HDRFloat<double>,
                                                    double,
                                                    PerturbExtras::Disable,
                                                    RefOrbitCalc::Extras::IncludeLAv2>(camera.GetPtz());
    ASSERT_TRUE(orbit && orbit->GetBlocks());
    using Table = LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable>;
    const auto check = [](const auto &dense, const auto &indexed) {
        ASSERT_TRUE(dense.IsValid() && indexed.IsValid() && indexed.ValidateTables());
        ASSERT_FALSE(dense.UsesDeduplication());
        ASSERT_TRUE(indexed.UsesDeduplication());
        ASSERT_TRUE(TableWords(dense) == TableWords(indexed));
        ASSERT_EQ(dense.LogicalRows(), indexed.LogicalRows());
        ASSERT_TRUE(indexed.GetLAs().GetSize() < indexed.LogicalRows());
        ASSERT_TRUE(indexed.GetRowIndex().IndexedPages() != 0);
        for (size_t i = 0; i < dense.LogicalRows(); ++i) {
            const auto &row = dense.GetLAs()[i];
            const auto actual = indexed.LogicalRow(i);
            ASSERT_TRUE(LA::PayloadKey::Read(actual) == LA::PayloadKey::Read(row));
            ASSERT_EQ(actual.LAi.NextStageLAIndex, row.LAi.NextStageLAIndex);
        }
    };
    for (bool v3 : {false, true}) {
        for (auto threading : {LAParameters::LAThreadingAlgorithm::SingleThreaded,
                               LAParameters::LAThreadingAlgorithm::MultiThreaded}) {
            auto options =
                v3 ? LAv3::ConstructionParameters(camera.GetLAParameters()) : camera.GetLAParameters();
            options.SetThreading(threading);
            Table dense{options, v3, AddPointOptions::DontSave, L"", L""};
            dense.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
            PairTable pair{AddPointOptions::DontSave, L"", L""};
            pair.CopyLAReference(dense);
            options.SetStorage(LAParameters::Storage::Deduplicated);
            ASSERT_FALSE(dense.MatchesConstruction(options, v3, false));
            const auto prefix = std::to_wstring(static_cast<int>(threading)) + (v3 ? L"-3" : L"-2");
            const auto rows = prefix + L".LAs";
            const auto stages = prefix + L".LAStages";
            const std::filesystem::path metadata = prefix + L".met";
            {
                Table indexed{options, v3, AddPointOptions::EnableWithSave, rows, stages};
                LAConstructionStudy study{};
                study.MergeRowLimit = 1;
                indexed.ObserveConstruction(&study);
                indexed.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
                check(dense, indexed);
                // A corrupt parent can still point at a valid child ID. The
                // child partition must cover the exact same scalar interval.
                ASSERT_TRUE(indexed.GetLAStageCount() > 1);
                const auto parent = indexed.GetLAStages()[1].LAIndex;
                const auto where = indexed.GetRowIndex().View().Locate(parent);
                auto &length = indexed.GetLAs()[where.Physical].LAi.StepLength;
                const auto saved = length;
                ++length;
                ASSERT_FALSE(indexed.ValidateTablesForOrbit(orbit->GetCountOrbitEntries()));
                length = saved;
                ASSERT_TRUE(indexed.ValidateTablesForOrbit(orbit->GetCountOrbitEntries()));
                PairTable converted{AddPointOptions::DontSave, L"", L""};
                converted.CopyLAReference(indexed);
                check(pair, converted);
                std::ofstream file{metadata};
                ASSERT_TRUE(indexed.WriteMetadata(file));
            }
            {
                Table mapped{AddPointOptions::OpenExistingWithSave, rows, stages};
                std::ifstream file{metadata};
                ASSERT_TRUE(mapped.ReadMetadata(file, orbit->GetCountOrbitEntries()));
                ASSERT_TRUE(mapped.MatchesConstruction(options, v3, false));
                check(dense, mapped);
                ASSERT_FALSE(mapped.ValidateTablesForOrbit(orbit->GetCountOrbitEntries() + 1));
            }
            // Corrupt the first stage-zero link, leaving all payload IDs intact.
            {
                std::fstream links{std::filesystem::path{rows + L".index"},
                                   std::ios::binary | std::ios::in | std::ios::out};
                links.seekp(sizeof(uint32_t));
                const uint32_t wrong = UINT32_MAX;
                links.write(reinterpret_cast<const char *>(&wrong), sizeof(wrong));
                ASSERT_TRUE(links.good());
            }
            Table invalid{AddPointOptions::OpenExistingWithSave, rows, stages};
            std::ifstream file{metadata};
            ASSERT_FALSE(invalid.ReadMetadata(file, orbit->GetCountOrbitEntries()));
        }
    }
}

// Exercise the real autosave and explicit-save lifetime. The first bundle
// is still mapped when its replacement is built. Closing both calculators
// must leave two independent snapshots with the correct rows and metadata.
TEST(LAStorage_SavedHierarchyLifetime)
{
    RenderTests::ScopedDirectory directory{"LAStorage_SavedHierarchyLifetime"};
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(5, false);
    camera.SetIterType(IterTypeEnum::Bits32);
    camera.SetNumIterations<uint32_t>(18'000);
    const auto &box = camera.GetPtz();
    constexpr auto v2 = RefOrbitCalc::Extras::IncludeLAv2;
    constexpr auto v3 = RefOrbitCalc::Extras::IncludeLAv3;
    const auto prepare = [&](RefOrbitCalc &cache) {
        cache.SetOptions(AddPointOptions::EnableWithSave);
        cache.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
        cache.ResetGuess((box.GetMinX() + box.GetMaxX()) / HighPrecision{2},
                         (box.GetMinY() + box.GetMaxY()) / HighPrecision{2});
    };
    const auto fetch = [&]<RefOrbitCalc::Extras mode>(RefOrbitCalc &cache) {
        return cache.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                           HDRFloat<double>,
                                                           double,
                                                           PerturbExtras::Disable,
                                                           mode,
                                                           PairSample>(box);
    };
    std::vector<uint64_t> first;
    std::vector<uint64_t> second;
    {
        RefOrbitCalc writer{camera, UINT64_MAX};
        prepare(writer);
        const auto *pair = fetch.template operator()<v3>(writer);
        ASSERT_TRUE(pair && pair->GetLaReference() && pair->GetLaReference()->ValidateTables());
        first = TableWords(*pair->GetLaReference());
        const auto initial = pair->GetUploadGeneration();
        ASSERT_TRUE(fetch.template operator()<v2>(writer) == pair);
        ASSERT_TRUE(pair->GetUploadGeneration() > initial);
        ASSERT_TRUE(pair->GetLaReference() && pair->GetLaReference()->ValidateTables());
        second = TableWords(*pair->GetLaReference());
        writer.SaveAllOrbits();
        writer.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
    }
    RefOrbitCalc reader{camera, UINT64_MAX};
    prepare(reader);
    reader.LoadAllOrbits();
    const auto check = [&]<RefOrbitCalc::Extras mode>(const std::vector<uint64_t> &expected) {
        const auto *saved = reader.GetUsefulPerturbationResults<uint32_t,
                                                                HDRFloat<double>,
                                                                double,
                                                                PerturbExtras::Disable,
                                                                mode,
                                                                PairSample>();
        // A mapped pair owns its table. It does not inherit the source
        // generation of an unrelated double orbit loaded from disk.
        ASSERT_TRUE(saved && saved->GetLaReference() && saved->GetLaReference()->ValidateTables());
        ASSERT_EQ(saved->GetConversionSourceGeneration(), 0u);
        ASSERT_TRUE(TableWords(*saved->GetLaReference()) == expected);
        ASSERT_TRUE(fetch.template operator()<mode>(reader) == saved);
    };
    check.template operator()<v3>(first);
    check.template operator()<v2>(second);
}

TEST(LAStorage_ConvertedHierarchyLifetime)
{
    CheckHierarchyLifetime<uint32_t, PerturbExtras::Disable>();
    CheckHierarchyLifetime<uint64_t, PerturbExtras::SimpleCompression>();
}

namespace {

template <class T, PerturbExtras extras>
void
MeasureBuild(const std::filesystem::path &directory,
             std::ostream &timing,
             unsigned view,
             const std::string &format,
             bool newest,
             const LAParameters &settings,
             int trials)
{
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, view);
    RefOrbitCalc calculator(camera, UINT64_MAX);
    const auto *orbit = Reference<uint32_t, T, extras>(calculator, camera.GetPtz());
    const auto parameters = newest ? FractalShark::LAv3::ConstructionParameters(settings) : settings;
    const auto name = format + "-" + std::to_string(view) + (newest ? "-3" : "-2");
    const auto ns = [](auto span) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(span).count();
    };
    std::vector<uint64_t> native, converted;
    for (int trial = -1; trial < trials; ++trial) {
        LAConstructionStudy study{};
        const auto start = std::chrono::steady_clock::now();
        LAReference<uint32_t, HDRFloat<T>, T, extras> table{
            parameters, newest, AddPointOptions::DontSave, L"", L""};
        if (trial < 0)
            table.ObserveConstruction(&study);
        table.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), true);
        const auto built = std::chrono::steady_clock::now();
        auto end = built;
        if constexpr (std::is_same_v<T, double> && extras == PerturbExtras::Disable) {
            PairTable pair{AddPointOptions::DontSave, L"", L""};
            pair.CopyLAReference(table);
            end = std::chrono::steady_clock::now();
            ASSERT_TRUE(pair.IsValid() && pair.ValidateTables());
            if (trial < 0) {
                converted = TableWords(pair);
                RecordTable(directory, name + "-pair", pair, converted);
            } else {
                ASSERT_TRUE(converted == TableWords(pair));
            }
        }
        ASSERT_TRUE(study.Identical && table.ValidateTables() && table.IsValid());
        if (trial < 0) {
            native = TableWords(table);
            RecordTable(directory, name, table, native);
        } else {
            ASSERT_TRUE(native == TableWords(table));
        }
        timing << view << ' ' << format << ' ' << (newest ? 3 : 2) << ' ' << trial << ' '
               << orbit->GetCountOrbitEntries() << ' ' << table.GetLAStageCount() << ' '
               << table.GetLAs().GetSize() << ' ' << study.StageZero << ' ' << study.Merge << ' '
               << study.Composition << ' ' << study.Transform << ' ' << ns(built - start) << ' '
               << ns(end - built) << ' ' << ns(end - start) << '\n';
        timing.flush();
        ASSERT_TRUE(timing.good());
    }
}
} // namespace

namespace {
// The production cursor accepts an indexable view. Check the physical
// address before fetching, including the case where logical successors
// remain but the last real waypoint has already been consumed.
template <class T> struct CheckedWaypoints {
    const GPUReferenceIter<T, PerturbExtras::SimpleCompression> *m_Data;
    size_t m_Size;
    const auto &
    operator[](size_t i) const
    {
        ASSERT_TRUE(i < m_Size);
        return m_Data[i];
    }
};

template <class I, class M>
void
CheckCompressedCursor()
{
    using T = HDRFloat<M>;
    const T cx{0.25f}, cy{0.125f};
    constexpr I entries = 12;
    for (const auto &slots : {std::vector<I>{0}, std::vector<I>{0, 3, 4, 8}, std::vector<I>{0, 11}}) {
        std::vector<GPUReferenceIter<T, PerturbExtras::SimpleCompression>> points;
        std::vector<std::pair<T, T>> decoded;
        T x{}, y{};
        for (I i = 0; i < entries; ++i) {
            if (std::ranges::find(slots, i) != slots.end()) {
                // Reset to a distinct exact dyadic to catch skipped anchors.
                x = T{static_cast<M>(i) / M{32}};
                y = T{-static_cast<M>(i) / M{64}};
                points.emplace_back(x, y, static_cast<IterTypeFull>(i));
            }
            decoded.emplace_back(x, y);
            const auto oldX = x;
            x = x * x - y * y + cx;
            HdrReduce(x);
            y = T{2} * oldX * y + cy;
            HdrReduce(y);
        }
        CheckedWaypoints<T> table{points.data(), points.size()};
        const auto stored = static_cast<I>(points.size());
        FractalShark::RefOrbitStorageCursor<FractalShark::RefOrbitStorageMode::LossyRC, I, T> cursor;
        for (I start = entries; start > 0; --start) {
            cursor.Seek(table, stored, entries, start - 1, cx, cy);
            for (I i = start - 1; i < entries; ++i) {
                const auto &[real, imag] = decoded[i];
                ASSERT_EQ(cursor.Index, i);
                ASSERT_EQ(cursor.NextSlot,
                          static_cast<I>(std::ranges::upper_bound(slots, i) - slots.begin()));
                ASSERT_TRUE(cursor.zx.getExp() == real.getExp() &&
                            cursor.zx.getMantissa() == real.getMantissa() &&
                            cursor.zy.getExp() == imag.getExp() &&
                            cursor.zy.getMantissa() == imag.getMantissa());
                if (i + 1 < entries)
                    cursor.Advance(table, stored, cx, cy);
            }
        }
    }
    // A virtual table reaches the high half of the index range without
    // allocating billions of entries. CompressionIndex has 63 usable bits.
    constexpr I count = (std::numeric_limits<I>::max)() >> (sizeof(I) == 8 ? 1 : 0);
    const auto virtualTable = [](I slot) {
        return GPUReferenceIter<T, PerturbExtras::SimpleCompression>{
            T{}, T{}, static_cast<IterTypeFull>(slot)};
    };
    struct Dense {
        decltype(virtualTable) m_Point;
        auto
        operator[](I slot) const
        {
            return m_Point(slot);
        }
    };
    FractalShark::RefOrbitStorageCursor<FractalShark::RefOrbitStorageMode::LossyRC, I, T> cursor;
    cursor.Seek(Dense{virtualTable}, count, count, count - 1, cx, cy);
    ASSERT_EQ(cursor.NextSlot, count);
    ASSERT_EQ(cursor.Index, count - 1);
}

// Materialize the exact host descriptor used for InitializePerturb.
// In the gap after the final stored waypoint a sequential reader must
// advance arithmetically. No sentinel at index GetCompressedSize() is
// part of the transfer. Compare every sample with the host reader.
template <class IterType, class T>
size_t
TraceCompressedOrbit(std::ostream &out, unsigned view, IterType cappedAt)
{
    constexpr auto extras = PerturbExtras::SimpleCompression;
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, view);
    if constexpr (std::is_same_v<IterType, uint64_t>) {
        camera.SetIterType(IterTypeEnum::Bits64);
    }
    if (cappedAt != 0) {
        camera.SetNumIterations<IterType>(cappedAt);
    }
    RefOrbitCalc calculator(camera, UINT64_MAX);
    const auto *source = Reference<IterType, T, extras>(calculator, camera.GetPtz());
    const auto stored = source->GetCompressedOrUncompressedOrbitSize();
    const auto count = source->GetCountOrbitEntries();
    ASSERT_TRUE(stored > 0 && stored <= count);
    const GPUPerturbResults<IterType, HDRFloat<T>, extras> descriptor{static_cast<IterType>(stored),
                                                                      count,
                                                                      source->GetOrbitXLow(),
                                                                      source->GetOrbitYLow(),
                                                                      source->GetOrbitData(),
                                                                      source->GetPeriodMaybeZero()};
    ASSERT_EQ(descriptor.GetCompressedSize(), stored);
    ASSERT_EQ(descriptor.GetUncompressedSize(), count);
    const auto *points = descriptor.GetFullOrbit();
    ASSERT_EQ(points[0].u.f.CompressionIndex, 0ull);
    RefOrbitStorageReader<IterType, HDRFloat<T>, extras> reader{*source};
    CheckedWaypoints<HDRFloat<T>> table{points, static_cast<size_t>(stored)};
    FractalShark::
        RefOrbitStorageCursor<FractalShark::RefOrbitStorageMode::LossyRC, IterType, HDRFloat<T>>
            cursor;
    cursor.Seek(
        table, static_cast<IterType>(stored), count, 0, source->GetOrbitXLow(), source->GetOrbitYLow());
    size_t afterLast = 0;
    for (IterType i = 1; i < count; ++i) {
        if (cursor.NextSlot == stored)
            ++afterLast;
        cursor.Advance(
            table, static_cast<IterType>(stored), source->GetOrbitXLow(), source->GetOrbitYLow());
        HDRFloat<T> actualX, actualY;
        reader.Read(i, actualX, actualY);
        ASSERT_EQ(cursor.Index, i);
        ASSERT_TRUE(cursor.zx.getExp() == actualX.getExp() && cursor.zy.getExp() == actualY.getExp());
        ASSERT_TRUE(cursor.zx.getMantissa() == actualX.getMantissa() &&
                    cursor.zy.getMantissa() == actualY.getMantissa());
    }
    ASSERT_EQ(cursor.NextSlot, stored);
    const auto last = points[stored - 1].u.f.CompressionIndex;
    ASSERT_EQ(last + afterLast + 1, count);
    out << view << ' ' << std::numeric_limits<IterType>::digits << ' ' << cappedAt << ' '
        << std::numeric_limits<T>::digits << ' ' << stored << ' ' << count << ' ' << last << ' '
        << afterLast << '\n';
    return afterLast;
}
} // namespace

TEST(LAAccuracy_CompressedCursor)
{
    CheckCompressedCursor<uint32_t, float>();
    CheckCompressedCursor<uint32_t, double>();
    CheckCompressedCursor<uint64_t, float>();
    CheckCompressedCursor<uint64_t, double>();
}

TEST(LAAccuracy_CompressedTail)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    std::ofstream report{StudyDirectory() / "compressed-tail.txt"};
    report << "view counter cap significand stored entries last uncovered\n";
    for (const unsigned view : {5u, 11u, 14u, 28u}) {
        constexpr uint32_t fullOrbit = 0;
        TraceCompressedOrbit<uint32_t, float>(report, view, fullOrbit);
        TraceCompressedOrbit<uint32_t, double>(report, view, fullOrbit);
    }
    // A periodic endpoint can hide a missing lookahead check by forcing a
    // final waypoint. An ordinary iteration cap can end inside a gap instead.
    constexpr uint32_t prefix = 1024;
    const auto tail32 = TraceCompressedOrbit<uint32_t, double>(report, 5, prefix);
    const auto tail64 = TraceCompressedOrbit<uint64_t, double>(report, 5, prefix);
    ASSERT_TRUE(tail32 > 0);
    ASSERT_EQ(tail32, tail64);
    report.close();
    ASSERT_TRUE(report.good());
}

// Time the same uncompressed HDR source as Auto, without paired conversion.
// Keep the high-period case separate from StudyHost's fixed control matrix.
TEST(LAAccuracy_ProfileView10)
{
    if (Platform::EnvironmentVariable("FS_LA_VIEW10") != "1")
        return;
    const auto directory = StudyDirectory();
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera{WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    SetCamera(camera, 10);
    RefOrbitCalc calculator{camera, UINT64_MAX};
    const auto *orbit = Reference<uint32_t, float, PerturbExtras::Disable>(calculator, camera.GetPtz());
    ASSERT_TRUE(orbit->GetPeriodMaybeZero() > 0);
    std::ofstream workers{directory / "view10-workers.txt"};
    workers << "version worker startNs finishNs boundaryWaitNs rows launchedNs joinedNs\n";
    std::ofstream timing{directory / "view10-host.txt"};
    timing << "version parallel trial entries period stages rows stageZeroNs mergeNs ranges copied "
              "higherNs atNs totalNs verificationNs planningNs plannedStages peakStageWorkers\n";
    const auto run = [&](bool newest, bool parallel, int trials) {
        auto settings = camera.GetLAParameters();
        if (newest)
            settings = FractalShark::LAv3::ConstructionParameters(settings);
        if (!parallel)
            settings.SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
        std::vector<uint64_t> expected;
        for (int trial = -1; trial < trials; ++trial) {
            LAConstructionStudy study{};
            LAReference<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable> table{
                settings, newest, AddPointOptions::DontSave, L"", L""};
            // The diagnostic merge checks copied ranges. Exclude this run
            // when comparing wall times with and without the optimization.
            if (trial < 0)
                table.ObserveConstruction(&study);
            const auto start = std::chrono::steady_clock::now();
            table.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            ASSERT_TRUE(study.Identical && table.ValidateTables() && table.IsValid());
            timing << (newest ? 3 : 2) << ' ' << parallel << ' ' << trial << ' '
                   << orbit->GetCountOrbitEntries() << ' ' << orbit->GetPeriodMaybeZero() << ' '
                   << table.GetLAStageCount() << ' ' << table.GetLAs().GetSize() << ' '
                   << study.StageZero << ' ' << study.Merge << ' ' << study.Ranges << ' '
                   << study.CopiedRows << ' ' << study.Composition << ' ' << study.Transform << ' '
                   << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << ' '
                   << study.Verification << ' ' << study.Planning << ' ' << study.ParallelStages << ' '
                   << study.PeakStageWorkers << std::endl;
            ASSERT_TRUE(timing.good());
            if (trial < 0) {
                for (size_t k = 0; k < study.Workers.size(); ++k) {
                    const auto &worker = study.Workers[k];
                    workers << (newest ? 3 : 2) << ' ' << k << ' ' << worker.Begin << ' ' << worker.End
                            << ' ' << worker.BoundaryWait << ' ' << worker.Rows << ' ' << study.Launched
                            << ' ' << study.Joined << '\n';
                }
                ASSERT_TRUE(workers.good());
                if (parallel && std::thread::hardware_concurrency() > 1) {
                    ASSERT_TRUE(study.Ranges > 0 && study.PeakStageWorkers > 1);
                }
                expected = TableWords(table);
                const auto name = std::string{newest ? "v3" : "v2"} + (parallel ? "-mt" : "-st");
                RecordTable(directory, name, table, expected);
            } else {
                ASSERT_TRUE(expected == TableWords(table));
            }
        }
    };
    run(true, true, 7);
    run(true, false, 2);
    run(false, true, 3);
}

TEST(LAAccuracy_HostBuild)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    const auto directory = StudyDirectory();
    std::ofstream timing{directory / "la-host.txt"};
    timing << "view format version trial entries stages rows firstNs mergeNs higherNs atNs buildNs "
              "convertNs fullNs\n";
    // The uncompressed path builds in binary64 before publishing paired
    // mantissas. The shorter controls exercise a second detection schedule,
    // single-worker boundaries, compressed reads and single precision.
    constexpr int repeat = 11;
    for (const unsigned view : {5u, 11u, 14u, 28u})
        MeasureBuild<double, PerturbExtras::Disable>(
            directory, timing, view, "hdr64", true, LAParameters{}, repeat);
    MeasureBuild<double, PerturbExtras::Disable>(
        directory, timing, 11, "hdr64", false, LAParameters{}, repeat);
    LAParameters serial;
    serial.SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
    MeasureBuild<double, PerturbExtras::Disable>(directory, timing, 11, "serial", true, serial, repeat);
    MeasureBuild<float, PerturbExtras::Disable>(
        directory, timing, 11, "hdr32", true, LAParameters{}, repeat);
    MeasureBuild<double, PerturbExtras::SimpleCompression>(
        directory, timing, 11, "compressed", true, LAParameters{}, repeat);
}

namespace {
struct Publication {
    HDRFloat<double> m_TowardZero;
    HDRFloat<double> m_Window;
    HDRFloat<double> m_Nearest;
    HDRFloat<double> m_Repaired;
    bool m_InspectedTail{};
};

// An independent integer projection. Keep 53 bits of magnitude, then
// examine either eleven more bits or all remaining bits for a sticky
// tie. On negative inputs round the magnitude before restoring the sign.
Publication
Project(const Integer &value, int bits)
{
    const int sign = mpz_sgn(value.m_Value);
    if (!sign)
        return {};
    const int width = int(mpz_sizeinbase(value, 2));
    ASSERT_TRUE(width >= 64);
    Integer magnitude, head;
    mpz_abs(magnitude, value);
    const int dropped = width - std::numeric_limits<double>::digits;
    mpz_fdiv_q_2exp(head, magnitude, dropped);
    const auto round = [&](int cutoff) {
        const bool half = mpz_tstbit(magnitude, dropped - 1) != 0;
        const bool odd = mpz_tstbit(head, 0) != 0;
        const bool sticky = mpz_scan1(magnitude, cutoff) < static_cast<mp_bitcnt_t>(dropped - 1);
        return half && (odd || sticky);
    };
    const auto sample = [&](bool increment) {
        const auto mantissa = std::ldexp(mpz_get_d(head) + int(increment), -53);
        HDRFloat<double> out{width - bits, sign * mantissa};
        HdrReduce(out);
        return out;
    };
    // A 64-bit window has eleven low bits below the binary64 significand.
    // Only an even significand at exactly half can change when the omitted
    // magnitude is nonzero. Inspect the tail only for that bit pattern.
    // Use divisibility, independent of the full oracle's scan for a set bit.
    constexpr unsigned windowBits = 64;
    constexpr unsigned discarded = windowBits - std::numeric_limits<double>::digits;
    constexpr unsigned evenHalf = 1u << (discarded - 1);
    constexpr unsigned lowMaskModulus = 1u << (discarded + 1);
    const unsigned outside = width - windowBits;
    Integer window;
    mpz_fdiv_q_2exp(window, magnitude, outside);
    const bool inspect = outside && mpz_fdiv_ui(window, lowMaskModulus) == evenHalf;
    const bool repair = inspect && !mpz_divisible_2exp_p(magnitude, outside);
    const bool increment = round(outside);
    return {sample(false), sample(increment), sample(round(0)), sample(increment || repair), inspect};
}

bool
SamePublished(HDRFloat<double> a, HDRFloat<double> b)
{
    HdrReduce(a);
    HdrReduce(b);
    return a.getMantissa() == b.getMantissa() && a.getExp() == b.getExp();
}

struct ReplayRows {
    LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> &source;
    const auto &
    Row(uint32_t level, uint32_t slot) const
    {
        return source.GetLAs()[source.GetLAStages()[level].LAIndex + slot];
    }
};

struct ReplayOrbit {
    using SubType = double;
    static constexpr bool IsHDR = true;
    struct Components {
        HDRFloat<double> m_X, m_Y;
    };
    std::vector<Components> m_Points;
    struct SeqWorkspace {
        uint32_t m_Position;
        HDRFloat<double> zx, zy;
        SeqWorkspace(const ReplayOrbit &source, uint32_t cursor)
            : m_Position{cursor}, zx{source.m_Points.at(cursor).m_X}, zy{source.m_Points.at(cursor).m_Y}
        {
        }
    };
    void
    GetIterSeq(SeqWorkspace &workspace) const
    {
        const auto &v = m_Points.at(++workspace.m_Position);
        workspace.zx = v.m_X;
        workspace.zy = v.m_Y;
    }
    uint32_t
    GetCountOrbitEntries() const
    {
        return static_cast<uint32_t>(m_Points.size());
    }
};

// Observe the first transformed return as well as the output from each
// phase. A CPU run may differ from the native device run. Record both
// values and leave an unfinished scalar prefix explicitly unclassified.
struct TransformStart {
    uint32_t m_Length{};
    HDRFloatComplex<double> m_Delta{};
    void
    AtReturn(uint32_t before, uint32_t length, const HDRFloatComplex<double> &delta)
    {
        if (before == 0) {
            m_Length = length;
            m_Delta = delta;
        }
    }
};

void
ReplayPublication(const std::filesystem::path &directory,
                  const std::vector<Sample> &samples,
                  const PointZoomBBConverter &box,
                  const HostOrbit &source,
                  const HostOrbit &projected,
                  const std::string &name)
{
    const auto parameters = FractalShark::LAv3::ConstructionParameters(LAParameters{});
    LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> table{
        parameters, true, AddPointOptions::DontSave, L"", L""};
    table.GenerateApproximationData(projected, source.GetMaxRadius(), true);
    ASSERT_TRUE(table.IsValid() && table.ValidateTables());
    PairTable pair{AddPointOptions::DontSave, L"", L""};
    pair.CopyLAReference(table);
    RecordTable(directory, name, table, TableWords(table));
    RecordTable(directory, name + "-pair", pair, TableWords(pair));
    // CUDA's paired operators are device-only. Replay the original HDR64
    // builder on the host and audit the converted PAIR WORDS separately.
    ReplayOrbit orbit;
    orbit.m_Points.reserve(projected.GetCountOrbitEntries());
    for (uint32_t i = 0; i < projected.GetCountOrbitEntries(); ++i) {
        const auto &z = projected.GetOrbitData()[i];
        orbit.m_Points.push_back({HDRFloat<double>{z.x}, HDRFloat<double>{z.y}});
    }

    const HDRFloat<double> dx{box.GetDeltaX(WidthPixels, 1)}, dy{box.GetDeltaY(HeightPixels, 1)};
    const HDRFloat<double> centerX{source.GetHiX() - box.GetMinX()},
        centerY{source.GetHiY() - box.GetMaxY()};
    std::ofstream out{directory / (name + "-hdr64-phases.txt")};
    out << "index st direct firstLength firstX exp firstY exp at atX exp atY exp "
           "la cursor laX exp laY exp count complete\n";
    for (const auto &point : samples) {
        const auto x = dx * HDRFloat<double>(int(point.m_Index % WidthPixels)) - centerX;
        const auto y = -dy * HDRFloat<double>(int(point.m_Index / WidthPixels)) - centerY;
        const HDRFloatComplex<double> dc{x, y};
        uint32_t count{}, cursor{};
        HDRFloatComplex<double> delta{};
        TransformStart first;
        table.InitializePixel(Limit, dc, count, delta, first);
        std::vector<uint64_t> words{point.m_Index, point.m_First, point.m_Second, first.m_Length};
        EncodeComplex(words, first.m_Delta);
        words.push_back(count);
        EncodeComplex(words, delta);
        FractalShark::LAv3::Traverse(ReplayRows{table}, Limit, dc, count, cursor, delta);
        words.push_back(count);
        words.push_back(cursor);
        EncodeComplex(words, delta);

        constexpr uint32_t tailLimit = 500'000;
        const auto stop = count + std::min(Limit - count, tailLimit);
        auto deltaX = delta.getRe();
        auto deltaY = delta.getIm();
        FractalShark::LAv3::ScalarTail<FractalShark::LAv3::ClassicPolicy>(
            orbit, stop, x, y, count, cursor, deltaX, deltaY);
        for (const auto word : words)
            out << word << ' ';
        out << count << ' ' << (count < stop || stop == Limit) << '\n';
    }
    out.close();
    ASSERT_TRUE(out.good());
}
} // namespace

// Force the ambiguous halfway bin and its neighbors without needing
// any saved planes. The low 16 bits are discarded. Eleven are in the
// publication window and the bottom five are invisible to it.
TEST(LAAccuracy_RoundingTies)
{
    constexpr int fractionalBits = 68;
    constexpr int halfBit = 15;
    constexpr int bottomWindowBit = 5;
    for (const bool negative : {false, true}) {
        Integer x;
        mpz_setbit(x, fractionalBits);
        mpz_setbit(x, halfBit);
        const auto project = [&] {
            Integer a{x};
            if (negative)
                mpz_neg(a, a);
            const auto result = Project(a, fractionalBits);
            ASSERT_TRUE(SamePublished(result.m_Repaired, result.m_Nearest));
            return result;
        };
        const auto even = project();
        ASSERT_TRUE(even.m_InspectedTail);
        ASSERT_TRUE(SamePublished(even.m_TowardZero, even.m_Window));
        ASSERT_TRUE(SamePublished(even.m_Nearest, even.m_Window));
        mpz_setbit(x, 0);
        const auto outside = project();
        ASSERT_TRUE(outside.m_InspectedTail);
        ASSERT_TRUE(SamePublished(outside.m_Window, even.m_Window));
        ASSERT_FALSE(SamePublished(outside.m_Window, outside.m_Nearest));
        mpz_setbit(x, bottomWindowBit);
        const auto inside = project();
        ASSERT_FALSE(inside.m_InspectedTail);
        ASSERT_TRUE(SamePublished(inside.m_Window, outside.m_Nearest));
        ASSERT_TRUE(SamePublished(inside.m_Nearest, inside.m_Window));
        mpz_clrbit(x, 0);
        mpz_clrbit(x, bottomWindowBit);
        mpz_setbit(x, halfBit + 1);
        const auto odd = project();
        ASSERT_FALSE(odd.m_InspectedTail);
        ASSERT_TRUE(SamePublished(odd.m_TowardZero, inside.m_Window));
        ASSERT_FALSE(SamePublished(odd.m_Window, odd.m_TowardZero));
        ASSERT_TRUE(SamePublished(odd.m_Window, odd.m_Nearest));

        // Largest significand plus half an ulp crosses the binade.
        mpz_set_ui(x, 0);
        mpz_setbit(x, fractionalBits + 1);
        Integer half;
        mpz_setbit(half, halfBit);
        mpz_sub(x, x, half);
        const auto carry = project();
        ASSERT_TRUE(SamePublished(carry.m_Window, HDRFloat<double>{1, negative ? -1.0 : 1.0}));
        ASSERT_TRUE(SamePublished(carry.m_Window, carry.m_Nearest));
        ASSERT_FALSE(SamePublished(carry.m_Window, carry.m_TowardZero));
    }
}

TEST(LAAccuracy_ProjectedRows)
{
    const auto saved = Platform::EnvironmentVariable("FS_PUBLICATION_PLANES");
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces || !saved)
        return;
    const auto directory = StudyDirectory();
    const auto planes = std::filesystem::absolute(*saved);
    const auto samples = SelectSamples(planes / "st-v3.bin", planes / "direct-v3.bin", Limit);
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, 14);
    const auto &box = camera.GetPtz();
    RefOrbitCalc calculator(camera, UINT64_MAX);
    const auto *actual = Reference<uint32_t, double, PerturbExtras::Disable>(calculator, box);
    ASSERT_EQ(actual->GetCountOrbitEntries(), AnchorLength + 1);
    const int bits = int(HighPrecision::defaultPrecisionInBits()) + 2048;
    const Axis x{box.GetMinX(), box.GetMaxX(), WidthPixels, bits};
    const Axis y{box.GetMaxY(), box.GetMinY(), HeightPixels, bits};
    const Point center{x.m_Center, y.m_Center};
    Point z;
    // Reconstruct the historical CPU frexp fraction alongside its
    // normalized encoding. Keep the same truncation bits in both controls
    // to separate the effects of encoding and rounding.
    HostOrbit truncated{AddPointOptions::DontSave, 0}, canonical{AddPointOptions::DontSave, 0};
    const auto frexpForm = [](const HDRFloat<double> &value) {
        if (value.getMantissa() == 0)
            return HDRFloat<double>{};
        return HDRFloat<double>{value.getExp() + 1, value.getMantissa() * 0.5};
    };
    HostOrbit window{AddPointOptions::DontSave, 0}, nearest{AddPointOptions::DontSave, 0};
    size_t rounded{}, mismatches{}, inspected{};
    std::ofstream components{directory / "projection.txt"};
    components << "index component truncated window nearest exponent\n";
    const auto observe =
        [&](uint32_t index, char component, const Publication &quote, HDRFloat<double> native) {
            ASSERT_EQ(native.getExp(), quote.m_Nearest.getExp());
            ASSERT_EQ(native.getMantissa(), quote.m_Nearest.getMantissa());
            ASSERT_TRUE(SamePublished(quote.m_Repaired, quote.m_Nearest));
            inspected += quote.m_InspectedTail;
            rounded += !SamePublished(quote.m_TowardZero, quote.m_Window);
            if (!SamePublished(quote.m_Window, quote.m_Nearest)) {
                ++mismatches;
                components << index << ' ' << component << ' '
                           << std::bit_cast<uint64_t>(quote.m_TowardZero.getMantissa()) << ' '
                           << std::bit_cast<uint64_t>(quote.m_Window.getMantissa()) << ' '
                           << std::bit_cast<uint64_t>(quote.m_Nearest.getMantissa()) << ' '
                           << quote.m_Nearest.getExp() << '\n';
            }
        };
    for (uint32_t i = 0; i <= AnchorLength; ++i) {
        const auto real = Project(z.m_X, bits);
        const auto imag = Project(z.m_Y, bits);
        observe(i, 'x', real, actual->GetOrbitData()[i].x);
        observe(i, 'y', imag, actual->GetOrbitData()[i].y);
        truncated.AddUncompressedIteration({frexpForm(real.m_TowardZero), frexpForm(imag.m_TowardZero)});
        canonical.AddUncompressedIteration({real.m_TowardZero, imag.m_TowardZero});
        window.AddUncompressedIteration({real.m_Window, imag.m_Window});
        nearest.AddUncompressedIteration({real.m_Nearest, imag.m_Nearest});
        Advance(z, center, bits);
    }
    // These counts tie the independently reconstructed windows to the
    // original publication study, without assuming either frame correct.
    ASSERT_EQ(rounded, 116478u);
    ASSERT_EQ(mismatches, 72u);
    ASSERT_TRUE(inspected >= mismatches);
    std::ofstream summary{directory / "tail-checks.txt"};
    summary << "components inspected corrected unresolved\n"
            << 2 * (AnchorLength + 1) << ' ' << inspected << ' ' << mismatches << " 0\n";
    summary.close();
    ASSERT_TRUE(summary.good());
    components.close();
    ASSERT_TRUE(components.good());
    ReplayPublication(directory, samples, box, *actual, truncated, "truncate");
    ReplayPublication(directory, samples, box, *actual, canonical, "canonical");
    ReplayPublication(directory, samples, box, *actual, window, "window");
    ReplayPublication(directory, samples, box, *actual, nearest, "nearest");
    ReplayPublication(directory, samples, box, *actual, *actual, "published");
}

namespace {
namespace PairedReplay {

// The device operators in dblflt.cuh are unavailable to the host compiler.
// Use its binary32 rounding points, including each fused cross product. Never
// rebuild a stored pair through MattDblflt(head, tail), which runs TwoSum.
struct Word {
    struct {
        float head{}, tail{};
    } d;
    Word() = default;
    explicit Word(int n) : d{static_cast<float>(n), 0.0f} {}
    explicit Word(PairWord x) : d{x.d.head, x.d.tail} {}
    Word(float hi, float lo) : d{hi, lo} {}
    PairWord
    Stored() const
    {
        PairWord value;
        value.d.head = d.head;
        value.d.tail = d.tail;
        return value;
    }

    friend bool
    operator==(Word a, Word b)
    {
        return a.d.head == b.d.head && a.d.tail == b.d.tail;
    }
    friend bool
    operator<(Word a, Word b)
    {
        return a.d.head == b.d.head ? a.d.tail < b.d.tail : a.d.head < b.d.head;
    }
    friend Word
    operator-(Word a)
    {
        return {-a.d.head, -a.d.tail};
    }
    friend Word
    operator+(Word a, Word b)
    {
        const float high = a.d.head + b.d.head;
        const float split = high - a.d.head;
        float error = (a.d.head + (split - high)) + (b.d.head - split);
        const float low = a.d.tail + b.d.tail;
        const float part = low - a.d.tail;
        const float rest = (a.d.tail + (part - low)) + (b.d.tail - part);
        error += low;
        const float sum = high + error;
        error = ((high - sum) + error) + rest;
        const float result = sum + error;
        return {result, (sum - result) + error};
    }
    friend Word
    operator-(Word a, Word b)
    {
        return a + (-b);
    }
    friend Word
    operator*(Word a, Word b)
    {
        const float high = a.d.head * b.d.head;
        float low = std::fma(a.d.head, b.d.head, -high);
        low = std::fma(a.d.tail, b.d.tail, low);
        low = std::fma(a.d.head, b.d.tail, low);
        low = std::fma(a.d.tail, b.d.head, low);
        const float sum = high + low;
        return {sum, (high - sum) + low};
    }
};

constexpr int ZeroExponent = PairSample::MIN_BIG_EXPONENT();
Word
Multiplier(int exp)
{
    return Word{PairSample::getMultiplier(exp)};
}

// Keep the device distinction between an unreduced intermediate and a
// normalized comparison operand. Reuse the production pair normalization.
struct Scalar {
    Word mantissa{};
    int m_Exponent = ZeroExponent;
    Scalar() = default;
    Scalar(int exp, Word word) : mantissa{word}, m_Exponent{exp} {}
    template <HDROrder order>
    explicit Scalar(const HDRFloat<PairWord, order> &v) : Scalar{v.getExp(), Word{v.getMantissa()}}
    {
    }
    explicit Scalar(int n) : Scalar{PairSample{n}} {}
    explicit Scalar(float n) : Scalar{PairSample{n}} {}
    int
    getExp() const
    {
        return m_Exponent;
    }
    Word
    getMantissa() const
    {
        return mantissa;
    }
    Scalar
    square() const
    {
        return {2 * m_Exponent, mantissa * mantissa};
    }
    void
    Reduce()
    {
        PairSample temp{m_Exponent, mantissa.Stored()};
        temp.Reduce();
        *this = Scalar{temp};
    }
    friend void
    HdrReduce(Scalar &v)
    {
        v.Reduce();
    }
    friend Scalar
    HdrReduce(Scalar &&v)
    {
        v.Reduce();
        return v;
    }
    int
    compareToBothPositiveReduced(Scalar b) const
    {
        if (m_Exponent != b.m_Exponent)
            return m_Exponent < b.m_Exponent ? -1 : 1;
        return int(b.mantissa < mantissa) - int(mantissa < b.mantissa);
    }
    friend bool
    HdrCompareToBothPositiveReducedGE(Scalar a, Scalar b)
    {
        return a.compareToBothPositiveReduced(b) >= 0;
    }
    friend bool
    HdrCompareToBothPositiveReducedLT(Scalar a, Scalar b)
    {
        return a.compareToBothPositiveReduced(b) < 0;
    }
    friend Scalar
    operator-(Scalar v)
    {
        return {v.m_Exponent, -v.mantissa};
    }
    friend Scalar
    operator*(Scalar a, Scalar b)
    {
        return {std::max(ZeroExponent, a.m_Exponent + b.m_Exponent), a.mantissa * b.mantissa};
    }
    friend Scalar
    operator+(Scalar a, Scalar b)
    {
        const int diff = a.m_Exponent - b.m_Exponent;
        if (diff >= PairSample::EXPONENT_DIFF_IGNORED)
            return a;
        if (diff <= PairSample::MINUS_EXPONENT_DIFF_IGNORED)
            return b;
        const Word sum = diff >= 0 ? a.mantissa + b.mantissa * Multiplier(-diff)
                                   : a.mantissa * Multiplier(diff) + b.mantissa;
        return sum == Word{} ? Scalar{} : Scalar{std::max(a.m_Exponent, b.m_Exponent), sum};
    }
    friend Scalar
    operator-(Scalar a, Scalar b)
    {
        return a + (-b);
    }
    static void
    custom_perturb3(Scalar &x, Scalar &y, Scalar a, Scalar u, Scalar b, Scalar v, Scalar dx, Scalar dy)
    {
        x = a * u - b * v + dx;
        y = a * v + b * u + dy;
        x.Reduce();
        y.Reduce();
    }
};

struct Vector {
    int m_Exponent = ZeroExponent;
    Word m_X{}, m_Y{};
    Vector() = default;
    Vector(int e, Word x, Word y) : m_Exponent{e}, m_X{x}, m_Y{y} {}
    explicit Vector(const HDRFloatComplex<PairWord> &v)
        : Vector{v.getExp(), Word{v.getRe().getMantissa()}, Word{v.getIm().getMantissa()}}
    {
    }
    Vector(Scalar x, Scalar y)
        : m_Exponent{std::max(x.getExp(), y.getExp())},
          m_X{x.mantissa * Multiplier(x.getExp() - m_Exponent)},
          m_Y{y.mantissa * Multiplier(y.getExp() - m_Exponent)}
    {
    }
    Scalar
    getRe() const
    {
        return {m_Exponent, m_X};
    }
    Scalar
    getIm() const
    {
        return {m_Exponent, m_Y};
    }
    Scalar
    chebychevNorm() const
    {
        return {m_Exponent, std::max(m_X < Word{} ? -m_X : m_X, m_Y < Word{} ? -m_Y : m_Y)};
    }
    template <class Equal>
    bool
    SamePairWords(const Vector &v, Equal same) const
    {
        return m_Exponent == v.m_Exponent && same(m_X.d.head, v.m_X.d.head) &&
               same(m_X.d.tail, v.m_X.d.tail) && same(m_Y.d.head, v.m_Y.d.head) &&
               same(m_Y.d.tail, v.m_Y.d.tail);
    }
    Scalar
    norm_squared() const
    {
        return {2 * m_Exponent, m_X * m_X + m_Y * m_Y};
    }
    void
    Reduce()
    {
        if (m_X == Word{} && m_Y == Word{})
            return;
        Scalar x{0, m_X}, y{0, m_Y};
        x.Reduce();
        y.Reduce();
        const int old = m_Exponent;
        *this = Vector{x, y};
        m_Exponent += old;
    }
    friend Vector
    operator+(Vector a, Vector b)
    {
        const int diff = a.m_Exponent - b.m_Exponent;
        if (diff >= PairSample::EXPONENT_DIFF_IGNORED)
            return a;
        if (diff <= PairSample::MINUS_EXPONENT_DIFF_IGNORED)
            return b;
        const Word k = Multiplier(-std::abs(diff));
        return diff >= 0 ? Vector{a.m_Exponent, a.m_X + b.m_X * k, a.m_Y + b.m_Y * k}
                         : Vector{b.m_Exponent, a.m_X * k + b.m_X, a.m_Y * k + b.m_Y};
    }
    friend Vector
    operator*(Vector a, Vector b)
    {
        return {std::max(ZeroExponent, a.m_Exponent + b.m_Exponent),
                a.m_X * b.m_X - a.m_Y * b.m_Y,
                a.m_X * b.m_Y + a.m_Y * b.m_X};
    }
    friend Vector
    operator*(Vector a, Scalar b)
    {
        return {
            std::max(ZeroExponent, a.m_Exponent + b.getExp()), a.m_X * b.mantissa, a.m_Y * b.mantissa};
    }
};

// Serialization exposes the converted AT fields without a test accessor on
// LAReference. The table writer and reader preserve the stored binary words.
template <class Mantissa> struct Transform {
    bool m_Enabled{};
    ATInfo<uint32_t, HDRFloat<Mantissa>, Mantissa> m_Data;

    Transform() = default;
    template <class Table> Transform(const Table &table, const std::filesystem::path &path)
    {
        {
            std::ofstream output{path};
            ASSERT_TRUE(table.WriteMetadata(output));
            output.close();
            ASSERT_TRUE(output.good());
        }
        std::ifstream file{path};
        std::string line;
        bool seen = false;
        while (file) {
            const auto pos = file.tellg();
            if (!std::getline(file, line))
                break;
            if (line == "UseAT(bool): 1" || line == "UseAT(bool): 0") {
                seen = true;
                m_Enabled = line.back() == '1';
            }
            if (line.starts_with("StepLength: ")) {
                ASSERT_TRUE(seen);
                file.seekg(pos);
                ASSERT_TRUE(m_Data.ReadMetadata(file));
                ASSERT_FALSE(file.fail());
                return;
            }
        }
        ASSERT_TRUE(false);
    }
};

// In the paired case only the short AT loop has device-only arithmetic.
// Check the transformed input and decoded physical endpoint separately.
void
Initialize(const Transform<PairWord> &at, uint32_t limit, Vector dc, uint32_t &count, Vector &delta)
{
    const auto &data = at.m_Data;
    if (!at.m_Enabled || !data.StepLength ||
        dc.chebychevNorm().compareToBothPositiveReduced(Scalar{data.ThresholdC}) > 0)
        return;
    auto c = dc * Vector{data.CCoeff} + Vector{data.RefC};
    c.Reduce();
    Vector z{};
    const auto steps = limit / data.StepLength;
    FractalShark::LAv3::AtCycle<uint32_t, Vector> cycle;
    uint32_t i = 0;
    while (i < steps) {
        auto norm = z.norm_squared();
        norm.Reduce();
        if (norm.compareToBothPositiveReduced(Scalar{data.SqrEscapeRadius}) > 0)
            break;
        const auto candidate = z * z + c;
        auto physical = candidate * Vector{data.InvZCoeff};
        physical.Reduce();
        auto squared = physical.norm_squared();
        squared.Reduce();
        if (!WithinPixelBailout(squared))
            break;
        z = candidate;
        delta = physical;
        ++i;
        i += cycle.SkipReturns(i, steps, z);
    }
    count = i * data.StepLength;
}

template <class Mantissa>
void
Initialize(const Transform<Mantissa> &at,
           uint32_t limit,
           HDRFloatComplex<double> dc,
           uint32_t &count,
           HDRFloatComplex<double> &delta)
{
    const ATInfo<uint32_t, HDRFloat<double>, double> data{at.m_Data};
    FractalShark::LAv3::AtCycle<uint32_t, HDRFloatComplex<double>> cycle;
    data.InitializePixel(at.m_Enabled, limit, dc, {}, count, delta, cycle);
}

struct Path {
    uint32_t m_Transform{}, m_Handoff{}, m_Cursor{}, m_Final{};
    uint32_t m_Jumps{}, m_Resets{}, m_TailResets{};
    uint32_t m_FirstRebase{}, m_Fuel{}, m_Offset{}, m_Delta{};
    bool m_Complete{};
    void
    Jump(bool reset)
    {
        ++m_Jumps;
        m_Resets += reset;
    }
};

// Adapt the same stored rows to AdvancePixel (v2) and Traverse (v3).
// The observer fields are deliberately separate from the actual input state.
template <class Real, class Complex, class Table> struct Rows {
    const Table &m_Table;
    Path &m_Trace;
    struct Step {
        Complex newDzDeep{}, m_Z{}, m_C{}, m_End{};
        bool unusable = true;
        uint32_t step{}, nextStageLAindex{};
        Complex
        Evaluate(const Complex &dc) const
        {
            return FractalShark::LA::Evaluate(newDzDeep, dc, m_Z, m_C);
        }
        Complex
        getZ(const Complex &dz) const
        {
            return m_End + dz;
        }
    };
    struct Entry {
        const LAInfoI<uint32_t> &m_Info;
        Complex m_Ref, m_Z, m_C;
        Real m_Threshold, LAThresholdC;
        const auto &
        GetLAi() const
        {
            return m_Info;
        }
        Complex
        getRef() const
        {
            return m_Ref;
        }
        Step
        Prepare(const Complex &dz) const
        {
            return FractalShark::LA::Prepare<Step>(m_Ref, dz, m_Threshold);
        }
        Complex
        Evaluate(const Complex &dz, const Complex &dc) const
        {
            return FractalShark::LA::Evaluate(dz, dc, m_Z, m_C);
        }
    };
    Entry
    Read(uint32_t i) const
    {
        const auto &row = m_Table.GetLAs()[i];
        return {row.LAi,
                Complex{row.Ref},
                Complex{row.ZCoeff},
                Complex{row.CCoeff},
                Real{row.LAThreshold},
                Real{row.LAThresholdC}};
    }
    bool
    IsValid() const
    {
        return m_Table.IsValid();
    }
    uint32_t
    GetLAStageCount() const
    {
        return m_Table.GetLAStageCount();
    }
    uint32_t
    getLAIndex(uint32_t level) const
    {
        return m_Table.GetLAStages()[level].LAIndex;
    }
    uint32_t
    getMacroItCount(uint32_t level) const
    {
        return m_Table.GetLAStages()[level].MacroItCount;
    }
    bool
    IsLAStageInvalid(uint32_t level, const Complex &dc) const
    {
        return FractalShark::LA::IsThresholdExceeded(dc,
                                                     Real{m_Table.GetLAStages()[level].LAThresholdC});
    }
    // AT is run once by the caller for both traversals.
    void
    InitializePixel(uint32_t, const Complex &, uint32_t &, Complex &) const
    {
    }
    Step
    getLA(uint32_t base,
          const Complex &delta,
          const Complex &dc,
          uint32_t j,
          uint32_t count,
          uint32_t limit) const
    {
        const auto row = Read(base + j);
        Step s;
        if (count + row.m_Info.StepLength > limit)
            ++m_Trace.m_Fuel;
        else if (FractalShark::LA::IsThresholdExceeded(dc, row.LAThresholdC))
            ++m_Trace.m_Offset;
        else {
            s = row.Prepare(delta);
            if (s.unusable)
                ++m_Trace.m_Delta;
            else {
                s.step = row.m_Info.StepLength;
                s.m_Z = row.m_Z;
                s.m_C = row.m_C;
                s.m_End = Read(base + j + 1).getRef();
            }
        }
        s.nextStageLAindex = row.m_Info.NextStageLAIndex;
        return s;
    }
    void
    LaJump(uint32_t, uint32_t, uint32_t, uint32_t, const Complex &) const
    {
        m_Trace.Jump(false);
    }
    void
    LaOutput(const Complex &, const Complex &, bool reset) const
    {
        m_Trace.m_Resets += reset;
    }
    struct Traversal {
        const Rows &source;
        Entry
        Row(uint32_t level, uint32_t j) const
        {
            return source.Read(source.getLAIndex(level) + j);
        }
        void
        Accepted(uint32_t, bool reset) const
        {
            source.m_Trace.Jump(reset);
        }
        void
        RejectLimit(bool fuel) const
        {
            ++(fuel ? source.m_Trace.m_Fuel : source.m_Trace.m_Offset);
        }
        void
        RejectDelta() const
        {
            ++source.m_Trace.m_Delta;
        }
    };
};

template <class Real, class Points> struct Tail {
    using SubType = decltype(Real{}.getMantissa());
    static constexpr bool IsHDR = true;
    const Points &m_Orbit;
    Path &m_Trace;
    struct SeqWorkspace {
        uint32_t m_Index;
        Real zx, zy;
        SeqWorkspace(const Tail &src, uint32_t i)
            : m_Index{i}, zx{src.m_Orbit.GetOrbitData()[i].x}, zy{src.m_Orbit.GetOrbitData()[i].y}
        {
        }
    };
    uint32_t
    GetCountOrbitEntries() const
    {
        return m_Orbit.GetCountOrbitEntries();
    }
    void
    GetIterSeq(SeqWorkspace &s) const
    {
        const auto &p = m_Orbit.GetOrbitData()[++s.m_Index];
        s.zx = Real{p.x};
        s.zy = Real{p.y};
    }
    void
    Record(bool reset, uint32_t count, uint32_t, Real, Real, Real, Real) const
    {
        if (reset && ++m_Trace.m_TailResets == 1)
            m_Trace.m_FirstRebase = count + 1;
    }
};

template <class Policy, class Real, class Points>
Path
Finish(const Points &points, uint32_t limit, Real x, Real y, Real a, Real b, Path path)
{
    Tail<Real, Points> orbit{points, path};
    auto cursor = path.m_Cursor;
    auto count = path.m_Handoff;
    // Budget exhaustion is an unresolved prefix, even when it equals a
    // recorded escape count. Never classify it as an interior sample.
    constexpr uint32_t maxTail = 2'000'000;
    const auto stop = count + std::min(limit - count, maxTail);
    FractalShark::LAv3::ScalarTail<Policy>(orbit, stop, x, y, count, cursor, a, b);
    path.m_Complete = count < stop || stop == limit;
    path.m_Final = count;
    return path;
}

HDRFloat<double>
Widen(Scalar s)
{
    return {s.getExp(), static_cast<double>(s.mantissa.d.head) + s.mantissa.d.tail};
}

void
Write(std::ostream &out, const Sample &sample, unsigned version, const char *mode, const Path &p)
{
    const auto expected = version == 2 ? sample.m_First : sample.m_Second;
    out << sample.m_Group << ' ' << sample.m_Index << ' ' << version << ' ' << mode << ' ' << expected
        << ' ' << p.m_Transform << ' ' << p.m_Handoff << ' ' << p.m_Cursor << ' ' << p.m_Jumps << ' '
        << p.m_Resets << ' ' << p.m_Fuel << ' ' << p.m_Offset << ' ' << p.m_Delta << ' '
        << p.m_TailResets << ' ' << p.m_FirstRebase << ' ' << p.m_Final << ' ' << p.m_Complete << ' '
        << (p.m_Complete && p.m_Final == expected) << '\n';
}

// Change one input to a replay at a time. In particular a widened tail gets
// the same paired inputs and the same LA handoff as its paired counterpart.
template <class Complex> struct Start {
    uint32_t m_Count{};
    Complex m_Delta{};
};

template <class Complex, class Mantissa>
Start<Complex>
FromTransform(const Transform<Mantissa> &at, uint32_t limit, const Complex &dc)
{
    Start<Complex> start;
    Initialize(at, limit, dc, start.m_Count, start.m_Delta);
    return start;
}

// After an HDR64 transform, round the handoff exactly once into the
// representation expected by the paired traversal.
Start<Vector>
Narrow(const Start<HDRFloatComplex<double>> &start)
{
    return {start.m_Count, Vector{HDRFloatComplex<PairWord>{start.m_Delta}}};
}

template <class Real, class Complex, class Table, class Points>
void
Replay(std::ostream &out,
       const Sample &sample,
       unsigned version,
       uint32_t limit,
       const char *mode,
       const Start<Complex> &start,
       const Table &table,
       const Points &orbit,
       Real x,
       Real y)
{
    Path p;
    const Complex dc{x, y};
    Complex dz = start.m_Delta;
    uint32_t count = start.m_Count, cursor{};
    p.m_Transform = count;
    Rows<Real, Complex, Table> rows{table, p};
    if (version == 2) {
        Complex z{};
        const auto read = [&](uint32_t i) {
            const auto &v = orbit.GetOrbitData()[i];
            return Complex{Real{v.x}, Real{v.y}};
        };
        FractalShark::LA::AdvancePixel(rows,
                                       limit,
                                       dc,
                                       static_cast<uint32_t>(orbit.GetCountOrbitEntries() - 1),
                                       static_cast<uint32_t>(orbit.GetPeriodMaybeZero()),
                                       read,
                                       count,
                                       cursor,
                                       dz,
                                       z,
                                       rows);
    } else {
        FractalShark::LAv3::Traverse(
            typename Rows<Real, Complex, Table>::Traversal{rows}, limit, dc, count, cursor, dz);
    }
    ASSERT_TRUE(count <= limit);
    ASSERT_TRUE(count == limit || cursor + 1 < orbit.GetCountOrbitEntries());
    p.m_Handoff = count;
    p.m_Cursor = cursor;
    const auto a = dz.getRe(), b = dz.getIm();
    const auto base = Finish<FractalShark::LAv3::UnscreenedTailPolicy>(orbit, limit, x, y, a, b, p);
    Write(out, sample, version, mode, base);
    if constexpr (std::is_same_v<Real, Scalar>) {
        if (std::string_view{mode} != "pair")
            return;
        // Counterfactuals require an exact saved endpoint as the control.
        ASSERT_TRUE(base.m_Complete);
        ASSERT_EQ(base.m_Final, version == 2 ? sample.m_First : sample.m_Second);
        if (version == 3) {
            const auto fast =
                Finish<FractalShark::LAv3::WithPairScreen<FractalShark::LAv3::ClassicPolicy>>(
                    orbit, limit, x, y, a, b, p);
            ASSERT_EQ(fast.m_Final, base.m_Final);
            ASSERT_EQ(fast.m_Complete, base.m_Complete);
            ASSERT_EQ(fast.m_TailResets, base.m_TailResets);
            ASSERT_EQ(fast.m_FirstRebase, base.m_FirstRebase);
        }
        Write(out,
              sample,
              version,
              "tail64",
              Finish<FractalShark::LAv3::UnscreenedTailPolicy>(
                  orbit, limit, Widen(x), Widen(y), Widen(a), Widen(b), p));
    }
}

// Both builders see the same immutable reference. Keep both tables until
// the cross-over checks have exchanged the AT state in both directions.
struct Panel {
    LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> m_Wide;
    PairTable m_Pair{AddPointOptions::DontSave, L"", L""};
    Panel(const LAParameters &parameters, bool newest, const HostOrbit &source)
        : m_Wide{parameters, newest, AddPointOptions::DontSave, L"", L""}
    {
        m_Wide.GenerateApproximationData(source, source.GetMaxRadius(), true);
        m_Pair.CopyLAReference(m_Wide);
        ASSERT_TRUE(m_Wide.IsValid() && m_Wide.ValidateTables());
        ASSERT_TRUE(m_Pair.IsValid() && m_Pair.ValidateTables());
    }
};

constexpr int CoefficientBits = 256;

// Express both mantissas on a common dyadic grid without rounding
// through another floating-point format or applying the HDR exponent.
Disk
Stored(const HDRFloatComplex<double> &value)
{
    const auto x = value.getRe().getMantissa(), y = value.getIm().getMantissa();
    int ex{}, ey{};
    const auto a = std::frexp(x, &ex), b = std::frexp(y, &ey);
    const int base = std::min(ex, ey);
    constexpr int width = std::numeric_limits<double>::digits;
    Disk result;
    const auto encode = [&](Integer &out, double fraction, int exponent) {
        mpz_set_d(out, std::scalbn(fraction, width));
        mpz_mul_2exp(out, out, exponent - base);
    };
    encode(result.m_Center.m_X, a, ex);
    encode(result.m_Center.m_Y, b, ey);
    result.m_Exponent = value.getExp() + base - width;
    result.Trim(CoefficientBits);
    return result;
}

Disk
Unit(int sign)
{
    Disk result;
    mpz_set_si(result.m_Center.m_X, sign);
    result.Trim(CoefficientBits);
    return result;
}

struct EnclosedPrefix {
    Disk m_A{Unit(1)}, m_B{Unit(1)};
    Disk m_One{Unit(1)};

    void
    Step(const Disk &z)
    {
        const auto twice = z.Twice();
        m_A = Multiply(twice, m_A, CoefficientBits);
        m_B = Add(Multiply(twice, m_B, CoefficientBits), m_One, CoefficientBits);
    }
};

// Retain both sources of uncertainty. In particular a 256-bit product
// of published samples need not approximate the true derivative to 256 bits.
int
RelativeBits(const Disk &actual, const Disk &expected)
{
    const int top = Width(expected.m_Center) - 1 + expected.m_Exponent;
    ASSERT_TRUE(expected.m_Radius <= Upper::Power(top - 1));
    auto negative = expected;
    mpz_neg(negative.m_Center.m_X, negative.m_Center.m_X);
    mpz_neg(negative.m_Center.m_Y, negative.m_Center.m_Y);
    const auto error = Add(actual, negative, CoefficientBits).Full();
    // At least one component has magnitude >= 2^top before radius inflation.
    return std::min(CoefficientBits, top - 1 - error.CeilingExponent());
}

// Round integer centers once, nearest with ties to even. mpz_get_d
// truncates, which would introduce a second, directional rounding error.
HDRFloatComplex<double>
Publish(const Disk &value)
{
    const int top = Width(value.m_Center) - 1;
    const auto component = [&](const Integer &v) {
        constexpr int width = std::numeric_limits<double>::digits;
        const int shift = std::max(0, int(mpz_sizeinbase(v, 2)) - width);
        Integer a, q;
        mpz_abs(a, v);
        mpz_tdiv_q_2exp(q, a, shift);
        if (shift && mpz_tstbit(a, shift - 1) &&
            (mpz_tstbit(q, 0) || mpz_scan1(a, 0) < static_cast<unsigned>(shift - 1)))
            mpz_add_ui(q, q, 1);
        const auto result = std::scalbn(mpz_get_d(q), shift - top);
        return mpz_sgn(v.m_Value) < 0 ? -result : result;
    };
    HDRFloatComplex<double> rounded{
        component(value.m_Center.m_X), component(value.m_Center.m_Y), value.m_Exponent + top};
    HdrReduce(rounded);
    return rounded;
}

Disk
Reciprocal(const Disk &a)
{
    // Integer division provides a guess. Enclose the reciprocal via
    // |1/A-r| <= 2 |1-Ar| |r| when the residual is at most one half.
    constexpr int scale = 2 * CoefficientBits;
    Integer denominator;
    const auto &x = a.m_Center.m_X;
    const auto &y = a.m_Center.m_Y;
    mpz_mul(denominator, x, x);
    mpz_addmul(denominator, y, y);
    ASSERT_TRUE(mpz_sgn(denominator.m_Value) > 0);
    Disk r;
    mpz_mul_2exp(r.m_Center.m_X, x, scale);
    mpz_mul_2exp(r.m_Center.m_Y, y, scale);
    mpz_tdiv_q(r.m_Center.m_X, r.m_Center.m_X, denominator);
    mpz_tdiv_q(r.m_Center.m_Y, r.m_Center.m_Y, denominator);
    mpz_neg(r.m_Center.m_Y, r.m_Center.m_Y);
    r.m_Exponent = -scale - a.m_Exponent;
    r.Trim(CoefficientBits);
    const auto residual = Add(Multiply(a, r, CoefficientBits), Unit(-1), CoefficientBits).Full();
    ASSERT_TRUE(residual <= Upper::Power(-1));
    r.m_Radius = r.m_Radius + Upper::Power(1) * residual * r.Full();
    return r;
}

void
Field(std::ostream &out, const HDRFloatComplex<double> &z)
{
    out << ' ' << z.getExp() << ' ' << std::bit_cast<uint64_t>(z.getRe().getMantissa()) << ' '
        << std::bit_cast<uint64_t>(z.getIm().getMantissa());
}

// Record the actual partition rather than reconstructing thread boundaries
// or assuming the period detector took the same branch in v2 and v3.
size_t
SelectedRow(const Panel &panel, unsigned version, uint32_t length, std::ostream &out)
{
    const auto &rows = panel.m_Wide.GetLAs();
    const auto &stages = panel.m_Wide.GetLAStages();
    std::optional<size_t> selected;
    for (size_t i = 0; i < stages.GetSize(); ++i) {
        const auto &stage = stages[i];
        uint64_t start = 0;
        for (size_t j = 0; j < stage.MacroItCount && start < length; ++j) {
            const auto &row = rows[stage.LAIndex + j];
            const auto stop = start + row.LAi.StepLength;
            if (stop > length)
                break;
            ASSERT_TRUE(stop > start);
            out << "row " << version << ' ' << i << ' ' << start << ' ' << stop << ' '
                << row.LAi.NextStageLAIndex;
            Field(out, row.ZCoeff);
            Field(out, row.CCoeff);
            out << '\n';
            if (!start && stop == length)
                selected = stage.LAIndex;
            start = stop;
        }
    }
    ASSERT_TRUE(selected.has_value());
    return *selected;
}

struct Coefficients {
    EnclosedPrefix m_Source, m_Stored;
    Disk m_Final, m_Endpoint;
};

Coefficients
Accumulate(const HostOrbit &orbit, uint32_t length, std::ostream &out)
{
    // The original MPIR parameter lies exactly on this fine integer grid.
    // Bound the radius before trimming each sample to the coefficient grid.
    // Every step charges the two floors in Advance, including the last one.
    const int bits = static_cast<int>(std::max(mpf_get_prec(orbit.GetHiX().backend()),
                                               mpf_get_prec(orbit.GetHiY().backend()))) +
                     2048;
    const Axis x{orbit.GetHiX(), orbit.GetHiX(), 1, bits};
    const Axis y{orbit.GetHiY(), orbit.GetHiY(), 1, bits};
    const Point c{x.m_Center, y.m_Center};
    Point z = c;
    Upper radius;
    Coefficients result;
    ASSERT_TRUE(length > 1 && length < orbit.GetCountOrbitEntries());
    for (uint32_t i = 1; i <= length; ++i) {
        const auto &entry = orbit.GetOrbitData()[i];
        const HDRFloatComplex<double> value{entry.x, entry.y};
        const auto sample = Stored(value);
        const auto direct = Disk::FromGrid(z, bits, CoefficientBits, radius);
        out << "sample " << i;
        Field(out, value);
        out << '\n';
        // Include both the exact source and the published sample effect
        // at dyadic checkpoints, before the boundary is incorporated.
        if (std::has_single_bit(i) || i == length) {
            out << "prefix " << i << ' ' << RelativeBits(sample, direct) << ' '
                << RelativeBits(result.m_Stored.m_A, result.m_Source.m_A) << ' '
                << RelativeBits(result.m_Stored.m_B, result.m_Source.m_B) << '\n';
        }
        if (i == length) {
            result.m_Final = direct;
            result.m_Endpoint = sample;
            break;
        }
        result.m_Source.Step(direct);
        result.m_Stored.Step(sample);
        radius = (Norm(z, -bits) * Upper::Power(1) + radius) * radius + Upper::Power(1 - bits);
        ASSERT_TRUE(radius <= Upper::Power(-64));
        Advance(z, c, bits);
    }
    return result;
}

struct Variant {
    const char *m_Name;
    Transform<PairWord> m_Transform;
};

std::vector<Variant>
BuildVariants(const HostOrbit &orbit,
              const Panel &second,
              const Panel &third,
              Transform<double> &baseline,
              Transform<PairWord> &baselinePair,
              const std::filesystem::path &dir,
              const std::string &stem)
{
    const auto length = baseline.m_Data.StepLength;
    ASSERT_TRUE(baseline.m_Enabled);
    std::ofstream trace{dir / (stem + "-coefficients.txt")};
    trace << "prefix1 " << length << '\n';
    const auto index2 = SelectedRow(second, 2, length, trace);
    const auto index3 = SelectedRow(third, 3, length, trace);
    const auto &rows = third.m_Wide.GetLAs();
    const auto &current = rows[index3];
    // Replay the archived grouped builder from the selected immutable row.
    // The compensated arm comes from the application's actual table copy,
    // including its narrowing to two binary32 words. No test switch is
    // needed in the production builder.
    const auto promoted = baseline;
    const auto promotedPair = baselinePair;
    auto grouped = current;
    grouped.CreateAT(baseline.m_Data, rows[index3 + 1], true, current.LAThresholdC);
    baselinePair.m_Data = ATInfo<uint32_t, PairSample, PairWord>{baseline.m_Data};
    const auto write = [&](const char *name, const auto &at, const auto &pair) {
        const auto key = stem + "-" + name;
        std::ofstream output{dir / (key + "-wide.metadata")};
        ASSERT_TRUE(at.WriteMetadata(output));
        output.close();
        ASSERT_TRUE(output.good());
        std::ofstream converted{dir / (key + "-pair.metadata")};
        ASSERT_TRUE(pair.WriteMetadata(converted));
        converted.close();
        ASSERT_TRUE(converted.good());
    };
    write("3", baseline.m_Data, baselinePair.m_Data);
    write("compensated", promoted.m_Data, promotedPair.m_Data);
    const auto prefix = Accumulate(orbit, length, trace);
    const auto &wide = prefix.m_Stored;

    const auto report = [&](const char *name, const auto &a, const auto &b, const auto &at) {
        trace << "accuracy " << name;
        const auto compare = [&](const auto &field, const Disk &stored, const Disk &source) {
            const auto value = Stored(field);
            trace << ' ' << RelativeBits(value, stored) << ' ' << RelativeBits(value, source);
        };
        const auto &s = prefix.m_Source;
        compare(a, wide.m_A, s.m_A);
        compare(b, wide.m_B, s.m_B);
        compare(at.RefC,
                Multiply(wide.m_A, prefix.m_Endpoint, CoefficientBits),
                Multiply(s.m_A, prefix.m_Final, CoefficientBits));
        compare(at.CCoeff,
                Multiply(wide.m_A, wide.m_B, CoefficientBits),
                Multiply(s.m_A, s.m_B, CoefficientBits));
        compare(at.InvZCoeff, Reciprocal(wide.m_A), Reciprocal(s.m_A));
        trace << '\n';
    };
    const auto &prior = second.m_Wide.GetLAs()[index2];
    const Transform<double> v2{second.m_Wide, dir / (stem + "-2-wide.metadata")};
    report("v2", prior.ZCoeff, prior.CCoeff, v2.m_Data);
    report("v3", current.ZCoeff, current.CCoeff, baseline.m_Data);

    // Only A and the derived (A*B)/A are stored in the production AT.
    // The second comparison includes both of those rounding operations.
    report("compensated", promoted.m_Data.ZCoeff, promoted.m_Data.CCoeffInvZCoeff, promoted.m_Data);

    std::vector<Variant> variants{{"compensated", promotedPair}};
    const auto build = [&](const char *name, auto a, auto b, bool full) {
        auto row = current;
        row.ZCoeff = a;
        row.CCoeff = b;
        auto at = baseline.m_Data;
        row.CreateAT(at, rows[index3 + 1], true, current.LAThresholdC);
        if (full) {
            // Compute each dependent field before publishing its binary64
            // components. Leave the original thresholds as upper bounds.
            const auto product = Multiply(wide.m_A, wide.m_B, CoefficientBits);
            at.CCoeff = Publish(product);
            at.InvZCoeff = Publish(Reciprocal(wide.m_A));
            at.CCoeffSqrInvZCoeff = Publish(Multiply(product, wide.m_B, CoefficientBits));
            at.CCoeffInvZCoeff = b;
            at.RefC = Publish(Multiply(wide.m_A, prefix.m_Endpoint, CoefficientBits));
            at.RefCNormSqr = at.RefC.norm_squared();
            at.CCoeffNormSqr = at.CCoeff.norm_squared();
            HdrReduce(at.RefCNormSqr);
            HdrReduce(at.CCoeffNormSqr);
            const HDRFloat<double> limit{32, 1.};
            at.ThresholdC = HDRFloat<double>::minBothPositive(current.LAThresholdC,
                                                              limit / at.CCoeff.chebychevNorm());
        }
        at.ThresholdC = HDRFloat<double>::minBothPositive(at.ThresholdC, baseline.m_Data.ThresholdC);
        at.SqrEscapeRadius =
            HDRFloat<double>::minBothPositive(at.SqrEscapeRadius, baseline.m_Data.SqrEscapeRadius);
        auto squared = orbit.GetMaxRadius().square();
        HdrReduce(squared);
        ASSERT_TRUE(at.Usable(squared));
        ASSERT_EQ(at.StepLength, length);
        report(name, a, b, at);
        Transform<PairWord> pair;
        pair.m_Enabled = true;
        pair.m_Data = ATInfo<uint32_t, PairSample, PairWord>{at};
        write(name, at, pair.m_Data);
        variants.push_back({name, pair});
    };
    build("prefix", Publish(wide.m_A), Publish(wide.m_B), false);
    build("fields", Publish(wide.m_A), Publish(wide.m_B), true);
    trace.close();
    ASSERT_TRUE(trace.good());
    return variants;
}

enum class ReplayStudy { Attribution, Builders };

void
Check(unsigned view, ReplayStudy study)
{
    const auto saved = Platform::EnvironmentVariable("FS_PUBLICATION_PLANES");
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces || !saved)
        return;
    const auto dir = StudyDirectory();
    const auto planes = std::filesystem::absolute(*saved);
    const auto stem = "frame-" + std::to_string(view);
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, view);
    const auto limit = camera.GetNumIterations<uint32_t>();
    const auto &box = camera.GetPtz();
    auto samples = SelectSamples(planes / (stem + "-2.bin"), planes / (stem + "-3.bin"), limit);
    const bool builders = study == ReplayStudy::Builders;
    if (builders) {
        const auto extra = SelectHoldout(planes / (stem + "-2.bin"), planes / (stem + "-3.bin"), limit);
        samples.insert(samples.end(), extra.begin(), extra.end());
    }
    RefOrbitCalc calculator(camera, UINT64_MAX);
    auto *original = Reference<uint32_t, double, PerturbExtras::Disable>(calculator, box);
    const auto generation = original->GetGenerationNumber();
    const auto *orbit = calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                         HDRFloat<double>,
                                                                         double,
                                                                         PerturbExtras::Disable,
                                                                         RefOrbitCalc::Extras::None,
                                                                         PairSample>(box);
    original = calculator.GetUsefulPerturbationResults<uint32_t,
                                                       HDRFloat<double>,
                                                       double,
                                                       PerturbExtras::Disable,
                                                       RefOrbitCalc::Extras::None>();
    ASSERT_TRUE(original && original->GetGenerationNumber() == generation && orbit);
    ASSERT_EQ(original->GetCountOrbitEntries(), orbit->GetCountOrbitEntries());
    const Scalar dx{PairSample{box.GetDeltaX(WidthPixels, 1)}},
        dy{PairSample{box.GetDeltaY(HeightPixels, 1)}};
    const Scalar cx{PairSample{orbit->GetHiX() - box.GetMinX()}},
        cy{PairSample{orbit->GetHiY() - box.GetMaxY()}};
    std::ofstream out{dir / (stem + (builders ? "-builders.txt" : "-replay.txt"))};
    out << "group index version mode expected at handoff cursor jumps resets fuel offset delta "
           "rebases firstRebase final complete match\n";
    const auto &parameters = camera.GetLAParameters();
    const Panel second{parameters, false, *original};
    const Panel third{FractalShark::LAv3::ConstructionParameters(parameters), true, *original};
    const Transform<PairWord> at2{second.m_Pair, dir / (stem + "-2-pair.metadata")};
    Transform<PairWord> at3{third.m_Pair, dir / (stem + "-3-pair.metadata")};
    for (unsigned version : {2u, 3u}) {
        const auto &panel = version == 2 ? second : third;
        const auto &pair = panel.m_Pair;
        const auto &wide = panel.m_Wide;
        const auto &at = version == 2 ? at2 : at3;
        const auto &other = version == 2 ? at3 : at2;
        const auto key = stem + "-" + std::to_string(version);
        Transform<double> wideAt{wide, dir / (key + "-wide.metadata")};
        ASSERT_EQ(at.m_Enabled, wideAt.m_Enabled);
        ASSERT_EQ(at.m_Data.StepLength, wideAt.m_Data.StepLength);
        std::vector<Variant> variants;
        if (builders && version == 3)
            variants = BuildVariants(*original, second, third, wideAt, at3, dir, stem);
        for (const auto &sample : samples) {
            const auto x = dx * Scalar{int(sample.m_Index % WidthPixels)} - cx;
            const auto y = -dy * Scalar{int(sample.m_Index / WidthPixels)} - cy;
            const Vector dc{x, y};
            const HDRFloatComplex<double> wideDc{Widen(x), Widen(y)};
            const auto native = FromTransform(at, limit, dc);
            const auto math = FromTransform(at, limit, wideDc);
            const auto builder = FromTransform(wideAt, limit, wideDc);
            const auto paired = [&](const char *mode, const Start<Vector> &start) {
                Replay(out, sample, version, limit, mode, start, pair, *orbit, x, y);
            };
            paired("pair", native);
            if (builders) {
                for (const auto &variant : variants)
                    paired(variant.m_Name, FromTransform(variant.m_Transform, limit, dc));
                continue;
            }
            paired("noAT", {});
            paired("otherAT", FromTransform(other, limit, dc));
            paired("atMath64", Narrow(math));
            paired("atTable64", Narrow(builder));
            // The wider traversal uses the original pixel offsets in
            // every arm, including the unconverted reference samples.
            Replay(out, sample, version, limit, "math64", math, pair, *orbit, Widen(x), Widen(y));
            Replay(out, sample, version, limit, "table64", builder, wide, *orbit, Widen(x), Widen(y));
            Replay(out, sample, version, limit, "orbit64", builder, wide, *original, Widen(x), Widen(y));
            out.flush();
        }
    }
    out.close();
    ASSERT_TRUE(out.good());
}

} // namespace PairedReplay
} // namespace

TEST(LAAccuracy_PairedTransformPrefix)
{
    // Exercise a nontrivial transform without a saved GPU plane. Compare
    // with an integer enclosure built from the very same published samples.
    RenderTests::ScopedDirectory scratch{"LAAccuracy_PairedTransformPrefix"};
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, 5);
    RefOrbitCalc calculator(camera, UINT64_MAX);
    const auto *source =
        Reference<uint32_t, double, PerturbExtras::Disable>(calculator, camera.GetPtz());
    const PairedReplay::Panel third{
        FractalShark::LAv3::ConstructionParameters(camera.GetLAParameters()), true, *source};
    const PairedReplay::Transform<double> actual{third.m_Wide, "actual.metadata"};
    const PairedReplay::Transform<PairWord> pair{third.m_Pair, "pair.metadata"};
    ASSERT_TRUE(actual.m_Enabled && pair.m_Enabled);
    const auto &at = actual.m_Data;
    ASSERT_EQ(at.StepLength, pair.m_Data.StepLength);
    ASSERT_TRUE(at.StepLength > 1 && at.StepLength < source->GetCountOrbitEntries());
    PairedReplay::EnclosedPrefix expected;
    for (uint32_t i = 1; i < at.StepLength; ++i) {
        const auto &p = source->GetOrbitData()[i];
        expected.Step(PairedReplay::Stored(HDRFloatComplex<double>{p.x, p.y}));
    }
    ASSERT_TRUE(at.ZCoeff == PairedReplay::Publish(expected.m_A));
    const auto product = Multiply(expected.m_A, expected.m_B, PairedReplay::CoefficientBits);
    // Charge the final binary64 complex product and the conservative
    // enclosure comparison several bits beyond a single rounding.
    ASSERT_TRUE(PairedReplay::RelativeBits(PairedReplay::Stored(at.CCoeff), product) >= 49);
    std::ostringstream trace;
    const auto index = PairedReplay::SelectedRow(third, 3, at.StepLength, trace);
    const auto &rows = third.m_Wide.GetLAs();
    auto row = rows[index];
    auto grouped = at;
    row.CreateAT(grouped, rows[index + 1], true, row.LAThresholdC);
    ASSERT_TRUE(at.ThresholdC.compareToBothPositiveReduced(grouped.ThresholdC) <= 0);
    ASSERT_TRUE(at.SqrEscapeRadius.compareToBothPositiveReduced(grouped.SqrEscapeRadius) <= 0);
}

TEST(LAAccuracy_HostPairOperations)
{
    // This pair of inputs distinguishes the four FMA sequence from one
    // exact multiplication followed by splitting the result into two words.
    const PairedReplay::Word a{1.0f, 0x1p-25f}, b{1.0f, -0x1p-25f};
    const auto delta = a - b;
    ASSERT_EQ(delta.d.head, 0x1p-24f);
    ASSERT_EQ(delta.d.tail, 0.0f);
    const auto z = a * b;
    ASSERT_EQ(z.d.head, 1.0f);
    // The low-low term -2^-50 rounds away when added to -2^-25.
    // The final +2^-25 cancels that cross term exactly.
    ASSERT_EQ(z.d.tail, 0.0f);
    const auto singleProduct =
        PairedReplay::Word{1.0f + 0x1p-23f, 0} * PairedReplay::Word{1.0f - 0x1p-23f, 0};
    ASSERT_EQ(singleProduct.d.head, 1.0f);
    ASSERT_EQ(singleProduct.d.tail, -0x1p-46f);
    auto t = PairedReplay::Scalar{-8192, a} * PairedReplay::Scalar{2};
    t.Reduce();
    ASSERT_EQ(t.getExp(), -8191);
    ASSERT_TRUE(t.getMantissa() == a);
}

TEST(LAAccuracy_PairReplay5) { PairedReplay::Check(5, PairedReplay::ReplayStudy::Attribution); }
TEST(LAAccuracy_Builders5) { PairedReplay::Check(5, PairedReplay::ReplayStudy::Builders); }
TEST(LAAccuracy_PairReplay11) { PairedReplay::Check(11, PairedReplay::ReplayStudy::Attribution); }
TEST(LAAccuracy_Builders11) { PairedReplay::Check(11, PairedReplay::ReplayStudy::Builders); }
TEST(LAAccuracy_PairReplay14) { PairedReplay::Check(14, PairedReplay::ReplayStudy::Attribution); }
TEST(LAAccuracy_Builders14) { PairedReplay::Check(14, PairedReplay::ReplayStudy::Builders); }
TEST(LAAccuracy_PairReplay28) { PairedReplay::Check(28, PairedReplay::ReplayStudy::Attribution); }
TEST(LAAccuracy_Builders28) { PairedReplay::Check(28, PairedReplay::ReplayStudy::Builders); }

} // namespace FractalShark::Tests
