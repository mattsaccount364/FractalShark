#pragma once

#include "HpSharkFloat.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>

// Optional lossless input for the Lean checker. Value records consist of a
// decimal binary exponent and signed hexadecimal integer, with no conversion
// through decimal floating point. An audit run must not be timed.
class OrbitAudit {
    std::ofstream m_Output;
    bool m_Steps{};
    // Only the first two storage buckets are small enough for a full
    // pair of host/device traces at the View 5 period.
    static constexpr unsigned MaxTrajectoryLimbs = 512;

public:
    OrbitAudit(const char *kind, unsigned storage, unsigned active, uint64_t limit)
    {
#ifdef _WIN32
        size_t size{};
        if (getenv_s(&size, nullptr, 0, "FS_PROOF_TRACE") != 0 || size < 2)
            return;
        std::string file(size, '\0');
        if (getenv_s(&size, file.data(), size, "FS_PROOF_TRACE") != 0)
            return;
        file.resize(size - 1);
#else
        const char *file = std::getenv("FS_PROOF_TRACE");
        if (!file || !*file)
            return;
#endif
        m_Output.exceptions(std::ios::failbit | std::ios::badbit);
        m_Output.open(std::filesystem::path(file), std::ios::app);
        // Full trajectories are bounded to small buckets. Larger diagnostic
        // runs retain chunk endpoints without perturbing the launch schedule.
        m_Steps = storage <= MaxTrajectoryLimbs;
        m_Output << kind << ' ' << storage << ' ' << active << ' ' << limit << ' ' << m_Steps << '\n';
    }
    bool
    Steps() const
    {
        return m_Steps;
    }

    void
    Pair(const char *label, uint64_t index, const mpf_t x, const mpf_t y)
    {
        if (!m_Output.is_open())
            return;
        m_Output << label << ' ' << index;
        const auto emit = [&](mpf_srcptr a) {
            // Include nonzero guard limbs without first rounding through
            // an mpf_get_str conversion.
            constexpr int64_t limbBits = std::numeric_limits<mp_limb_t>::digits;
            const auto used = std::abs(a->_mp_size);
            m_Output << ' ' << (used ? limbBits * (static_cast<int64_t>(a->_mp_exp) - used) : 0) << ' ';
            if (!used)
                m_Output << '0';
            if (a->_mp_size < 0)
                m_Output << '-';
            for (auto i = used; i > 0; --i)
                m_Output << std::hex << std::setfill('0') << std::setw(limbBits / 4) << a->_mp_d[i - 1];
            m_Output << std::dec;
        };
        emit(x);
        emit(y);
        m_Output << '\n';
    }

    template <class P>
    void
    Pair(const char *label, uint64_t index, const HpSharkFloat<P> &x, const HpSharkFloat<P> &y)
    {
        if (!m_Output.is_open())
            return;
        m_Output << label << ' ' << index;
        const auto emit = [&](const auto &a) {
            m_Output << ' ' << a.Exponent << ' ';
            if (a.GetNegative())
                m_Output << '-';
            for (auto i = P::GlobalNumUint32; i > 0; --i)
                m_Output << std::hex << std::setfill('0') << std::setw(8) << a.Digits[i - 1];
            m_Output << std::dec;
        };
        emit(x);
        emit(y);
        m_Output << '\n';
    }
};

// Independent oracle for the fused endpoint. A pair of signed, unbounded
// MPIR integers models value = coefficient * 2^scale. The only discarded
// bits are the inactive input suffix and the normalized output suffix.
// Keeping these cuts separate matters when active precision is below storage.
class FusedReplay {
    struct Number {
        mpz_t Value;
        int64_t Scale{};
        Number() { mpz_init(Value); }
        ~Number() { mpz_clear(Value); }
        Number(const Number &) = delete;
        Number &operator=(const Number &) = delete;

        template <class P>
        void
        Read(const HpSharkFloat<P> &source)
        {
            mpz_import(Value, P::GlobalNumUint32, -1, sizeof(uint32_t), 0, 0, source.Digits);
            if (source.GetNegative())
                mpz_neg(Value, Value);
            Scale = source.Exponent;
        }
        void
        Crop(unsigned bits)
        {
            const size_t size = mpz_sizeinbase(Value, 2);
            if (size > bits) {
                const auto cut = static_cast<mp_bitcnt_t>(size - bits);
                mpz_tdiv_q_2exp(Value, Value, cut);
                Scale += cut;
            }
        }
        void
        Product(const Number &x, const Number &y)
        {
            mpz_mul(Value, x.Value, y.Value);
            Scale = x.Scale + y.Scale;
        }
        // The second operand is scratch and may be shifted in place. Zero
        // has no significant exponent, even when its device sentinel is huge.
        void
        Add(Number &other)
        {
            if (mpz_sgn(other.Value) == 0)
                return;
            if (mpz_sgn(Value) == 0)
                Scale = other.Scale;
            const auto common = std::min(Scale, other.Scale);
            mpz_mul_2exp(Value, Value, static_cast<mp_bitcnt_t>(Scale - common));
            mpz_mul_2exp(other.Value, other.Value, static_cast<mp_bitcnt_t>(other.Scale - common));
            mpz_add(Value, Value, other.Value);
            Scale = common;
        }
        void
        Accumulate(const Number &other, Number &scratch)
        {
            mpz_set(scratch.Value, other.Value);
            scratch.Scale = other.Scale;
            Add(scratch);
        }
        bool
        Same(const mpf_t other) const
        {
            mpf_t exact;
            mpf_init2(exact, static_cast<mp_bitcnt_t>(mpz_sizeinbase(Value, 2) + 64));
            mpf_set_z(exact, Value);
            if (Scale > 0)
                mpf_mul_2exp(exact, exact, static_cast<mp_bitcnt_t>(Scale));
            else
                mpf_div_2exp(exact, exact, static_cast<mp_bitcnt_t>(-Scale));
            const bool ok = mpf_cmp(exact, other) == 0;
            mpf_clear(exact);
            return ok;
        }
        template <class P>
        bool
        Same(const HpSharkFloat<P> &other) const
        {
            Number actual;
            actual.Read(other);
            mpz_neg(actual.Value, actual.Value);
            Number difference;
            mpz_set(difference.Value, Value);
            difference.Scale = Scale;
            difference.Add(actual);
            return mpz_sgn(difference.Value) == 0;
        }
        void
        Take(Number &next, unsigned bits)
        {
            next.Crop(bits);
            mpz_swap(Value, next.Value);
            Scale = next.Scale;
        }
    };
    Number m_X, m_Y, m_U, m_V;

public:
    template <class P>
    FusedReplay(const HpSharkFloat<P> &real,
                const HpSharkFloat<P> &imag,
                unsigned active,
                uint64_t steps)
    {
        constexpr unsigned stored = 32 * P::GlobalNumUint32;
        const unsigned bits = 32 * active;
        Number a, b, x, y, u, v, tmp, one;
        a.Read(real);
        b.Read(imag);
        a.Crop(bits);
        b.Crop(bits);
        mpz_set_ui(one.Value, 1);
        for (uint64_t i = 0; i < steps; ++i) {
            m_X.Crop(bits);
            m_Y.Crop(bits);
            if constexpr (P::EnableNewtonRaphson) {
                m_U.Crop(bits);
                m_V.Crop(bits);
                u.Product(m_X, m_U);
                tmp.Product(m_Y, m_V);
                mpz_neg(tmp.Value, tmp.Value);
                u.Add(tmp);
                ++u.Scale;
                u.Accumulate(one, tmp);
                v.Product(m_X, m_V);
                tmp.Product(m_Y, m_U);
                v.Add(tmp);
                ++v.Scale;
                m_U.Take(u, stored);
                m_V.Take(v, stored);
            }
            x.Product(m_X, m_X);
            tmp.Product(m_Y, m_Y);
            mpz_neg(tmp.Value, tmp.Value);
            x.Add(tmp);
            x.Accumulate(a, tmp);
            y.Product(m_X, m_Y);
            ++y.Scale;
            y.Accumulate(b, tmp);
            m_X.Take(x, stored);
            m_Y.Take(y, stored);
        }
    }
    template <class P>
    bool
    Matches(const HpSharkFloat<P> &x, const HpSharkFloat<P> &y) const
    {
        return m_X.Same(x) && m_Y.Same(y);
    }
    bool
    Matches(const mpf_t x, const mpf_t y, const mpf_t u, const mpf_t v) const
    {
        return m_X.Same(x) && m_Y.Same(y) && m_U.Same(u) && m_V.Same(v);
    }
};
