#include "../FractalSharkGpuLib/CompressedOrbit.h"
#include "../FractalSharkGpuLib/LAv3Step.h"
#include "Fractal.h"
#include "LAReference.h"
#include "LAv3Construction.h"
#include "PerturbationResults.h"
#include "PointZoomBBConverter.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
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
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Independent CPU oracle for already captured native count planes. No LA
// coefficients, AT, device arithmetic or count from either plane is used
// to accept a step. All radii are absolute Euclidean distances.
namespace {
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

    // Compare an exact dyadic squared norm against (16 + radius)^2.
    // Used only on the possible first escaping step. An overlap with
    // the boundary is inconclusive, including a rounded tie.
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
        Integer sixteen;
        mpz_setbit(sixteen, 4 - unit);
        mpz_add(threshold, threshold, sixteen);
        mpz_mul(threshold, threshold, threshold);
        return mpz_cmp(norm, threshold) > 0;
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
constexpr int BailoutExponent = 4;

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

enum class Verdict { Escaped, Capped, Overlap, Budget };
struct Evidence {
    Verdict m_Verdict{Verdict::Budget};
    uint32_t m_Prefix{};
    uint32_t m_Scalar{};
    uint32_t m_Blocks{};
    uint32_t m_Longest{};
    uint32_t m_Rebases{};
    int m_ErrorExponent{NoDomain};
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
            ASSERT_TRUE(m_Reference.back().Full() <= Upper::Power(BailoutExponent));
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
                if (!(m_Reference[i + 1].Full() + leaf.Image(domain, pitch) <=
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
            // overlaps 16 cannot license either an escape or another step.
            const auto &reference = m_Reference[cursor];
            const bool last = cursor + 1 == m_Reference.size();
            const bool near = !(reference.Full() + delta.Full() <= Upper::Power(BailoutExponent));
            if (last || near || reference.Full() <= delta.Full()) {
                auto actual = Add(Load(reference), delta, m_Precision);
                if (!skipped && near && !(actual.Full() <= Upper::Power(BailoutExponent))) {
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
    uint32_t m_Truncated;
    uint32_t m_Window;
    std::string m_Group;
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
SelectSamples(const std::filesystem::path &directory)
{
    const auto a = ReadPlane(directory / "st-v3.bin");
    const auto b = ReadPlane(directory / "direct-v3.bin");
    std::vector<size_t> crossing, different, equal;
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(a[i] <= Limit && b[i] <= Limit);
        if (a[i] == b[i])
            equal.push_back(i);
        else if (a[i] == Limit || b[i] == Limit)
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
    ASSERT_TRUE(different.size() >= strata && equal.size() >= strata && !crossing.empty());
    for (size_t i = 0; i < std::max(strata, crossing.size()); ++i) {
        if (i < strata) {
            append(different[i * (different.size() - 1) / (strata - 1)], "escape");
            append(equal[i * (equal.size() - 1) / (strata - 1)], "control");
        }
        if (i < crossing.size())
            append(crossing[i], "crossing");
    }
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
    Disk parameter;
    mpz_set_ui(parameter.m_Center.m_X, 1);
    parameter.Trim(accuracy);
    const auto escape = simple.Evaluate(parameter, steps, noDeadline, true);
    ASSERT_TRUE(escape.m_Verdict == Verdict::Escaped);
    ASSERT_EQ(escape.m_Prefix, 3u);
    ASSERT_TRUE(simple.Evaluate(parameter, 3, noDeadline, true).m_Verdict == Verdict::Capped);
    mpz_set_ui(parameter.m_Center.m_X, 16);
    parameter.Trim(accuracy);
    ASSERT_TRUE(simple.Evaluate(parameter, steps, noDeadline, true).m_Verdict == Verdict::Overlap);
    mpz_set_ui(parameter.m_Center.m_X, 17);
    parameter.Trim(accuracy);
    ASSERT_EQ(simple.Evaluate(parameter, steps, noDeadline, true).m_Prefix, 0u);
    ASSERT_FALSE(Upper::Power(0) + Upper::Power(-21824) <= Upper::Power(0));
}

TEST(LAAccuracy_Publication14)
{
    // The two files are produced by CudaReference_PairPublication. This
    // replay uses no GPU. Keep the expensive investigation out of CI.
    const auto *saved = std::getenv("FS_PUBLICATION_PLANES");
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces || !saved)
        return;
    const auto directory = StudyDirectory();
    const auto start = std::chrono::steady_clock::now();
    const auto stop = start + std::chrono::minutes(90);
    const auto samples = SelectSamples(std::filesystem::absolute(saved));
    std::ofstream report{directory / "publication-oracle.txt"};
    report << "group index x y st direct accuracy grid verdict prefix scalar blocks longest rebases "
              "errorExp ms\n";
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera(WidthPixels, HeightPixels, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    SetCamera(camera, 14);
    const auto &box = camera.GetPtz();
    ASSERT_EQ(HighPrecision::defaultPrecisionInBits(), 21824ull);
    constexpr int bits = 21'824 + 2048;
    const Axis x{box.GetMinX(), box.GetMaxX(), WidthPixels, bits};
    const Axis y{box.GetMaxY(), box.GetMinY(), HeightPixels, bits};
    const Point center{x.m_Center, y.m_Center};
    const auto pitch = Norm(Point{x.m_Span, y.m_Span}, -bits);
    ASSERT_TRUE(pitch <= Upper::Power(-21000) && !pitch.Empty());

    // Spend a bounded share on every sample. A second pass increases
    // precision for overlaps and checks completed cases against a different
    // partition. Timeout or overlap is never classified by agreement.
    // The host allocator serializes MPIR temporaries across workers.
    constexpr unsigned workers = 2;
    std::vector<Evidence> answers(samples.size());
    for (int accuracy : {160, 640, 1536}) {
        if (std::chrono::steady_clock::now() >= stop ||
            (accuracy > 640 && std::all_of(answers.begin(), answers.end(), [](const Evidence &row) {
                 return row.m_Verdict == Verdict::Escaped || row.m_Verdict == Verdict::Capped;
             })))
            break;
        const Oracle oracle{center, bits, AnchorLength, pitch, accuracy};
        std::atomic<size_t> next{};
        std::mutex output;
        const auto run = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= samples.size())
                    return;
                auto &prior = answers[i];
                if (accuracy > 640 &&
                    (prior.m_Verdict == Verdict::Escaped || prior.m_Verdict == Verdict::Capped))
                    continue;
                const auto &sample = samples[i];
                const auto column = uint32_t(sample.m_Index % WidthPixels);
                const auto row = uint32_t(sample.m_Index / WidthPixels);
                Point offset;
                x.Offset(offset.m_X, column);
                y.Offset(offset.m_Y, row);
                const auto dc = Disk::FromGrid(offset, bits, accuracy + 64, Upper::Power(1 - bits));
                const auto before = std::chrono::steady_clock::now();
                const auto budget = std::chrono::seconds(accuracy == 160 ? 40 : 90);
                const auto proof = oracle.Evaluate(dc, Limit, std::min(stop, before + budget), true);
                const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - before);
                if (proof.m_Verdict == Verdict::Capped || proof.m_Verdict == Verdict::Escaped) {
                    if (prior.m_Verdict == Verdict::Capped || prior.m_Verdict == Verdict::Escaped) {
                        ASSERT_EQ(prior.m_Prefix, proof.m_Prefix);
                        ASSERT_TRUE(prior.m_Verdict == proof.m_Verdict);
                    }
                    prior = proof;
                }
                std::lock_guard lock{output};
                report << sample.m_Group << ' ' << sample.m_Index << ' ' << column << ' ' << row << ' '
                       << sample.m_Truncated << ' ' << sample.m_Window << ' ' << accuracy << ' ' << bits
                       << ' ' << Describe(proof.m_Verdict) << ' ' << proof.m_Prefix << ' '
                       << proof.m_Scalar << ' ' << proof.m_Blocks << ' ' << proof.m_Longest << ' '
                       << proof.m_Rebases << ' ' << proof.m_ErrorExponent << ' ' << elapsed.count()
                       << '\n';
                report.flush();
                ASSERT_TRUE(report.good());
            }
        };
        std::vector<std::future<void>> tasks;
        for (unsigned i = 0; i < workers; ++i)
            tasks.push_back(std::async(std::launch::async, run));
        for (auto &task : tasks)
            task.get();
    }
    report.close();
    ASSERT_TRUE(report.good());
    // The authoritative report distinguishes exhaustion from an
    // inconclusive comparison. An incomplete sample set fails the study.
    ASSERT_TRUE(std::all_of(answers.begin(), answers.end(), [](const Evidence &row) {
        return row.m_Verdict == Verdict::Escaped || row.m_Verdict == Verdict::Capped;
    }));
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
    const auto &rows = table.GetLAs();
    std::vector<uint64_t> words{stages.GetSize(), rows.GetSize()};
    words.reserve(2 + 4 * stages.GetSize() + 18 * rows.GetSize());
    for (size_t i = 0; i < stages.GetSize(); ++i) {
        const auto &stage = stages[i];
        words.push_back(stage.LAIndex);
        words.push_back(stage.MacroItCount);
        EncodeScalar(words, stage.LAThresholdC);
    }
    for (size_t i = 0; i < rows.GetSize(); ++i) {
        const auto &row = rows[i];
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
        FractalShark::CompressedOrbitCursor<I, T> cursor;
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
    FractalShark::CompressedOrbitCursor<I, T> cursor;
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
    RuntimeDecompressor<IterType, HDRFloat<T>, extras> reader{*source};
    CheckedWaypoints<HDRFloat<T>> table{points, static_cast<size_t>(stored)};
    FractalShark::CompressedOrbitCursor<IterType, HDRFloat<T>> cursor;
    cursor.Seek(
        table, static_cast<IterType>(stored), count, 0, source->GetOrbitXLow(), source->GetOrbitYLow());
    size_t afterLast = 0;
    for (IterType i = 1; i < count; ++i) {
        if (cursor.NextSlot == stored)
            ++afterLast;
        cursor.Advance(
            table, static_cast<IterType>(stored), source->GetOrbitXLow(), source->GetOrbitYLow());
        HDRFloat<T> actualX, actualY;
        reader.GetCompressedComplex(i, actualX, actualY);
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
        std::vector<uint64_t> words{point.m_Index, point.m_Truncated, point.m_Window, first.m_Length};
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
    const auto *saved = std::getenv("FS_PUBLICATION_PLANES");
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces || !saved)
        return;
    const auto directory = StudyDirectory();
    const auto samples = SelectSamples(std::filesystem::absolute(saved));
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
    // The CPU producer stores a frexp fraction and the GPU producer
    // stores a normalized significand. Keep the truncation bits fixed
    // in this control so a change of representation is visible on its own.
    HostOrbit canonical{AddPointOptions::DontSave, 0};
    HostOrbit window{AddPointOptions::DontSave, 0}, nearest{AddPointOptions::DontSave, 0};
    size_t rounded{}, mismatches{}, inspected{};
    std::ofstream components{directory / "projection.txt"};
    components << "index component truncated window nearest exponent\n";
    const auto observe =
        [&](uint32_t index, char component, const Publication &quote, HDRFloat<double> native) {
            ASSERT_TRUE(SamePublished(native, quote.m_TowardZero));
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
    ReplayPublication(directory, samples, box, *actual, *actual, "truncate");
    ReplayPublication(directory, samples, box, *actual, canonical, "canonical");
    ReplayPublication(directory, samples, box, *actual, window, "window");
    ReplayPublication(directory, samples, box, *actual, nearest, "nearest");
}
