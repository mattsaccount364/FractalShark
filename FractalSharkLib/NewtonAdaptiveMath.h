#pragma once

#include "ReturnMapArithmetic.h"

// A jet is (F,F',F''), with true derivatives, not Taylor coefficients.
// The disks are deliberately independent. In particular an inexpensive
// curvature update must never feed a low-precision radius back into Z.
namespace FractalShark::ReturnMap {

struct JetRadii {
    RefOrbitErrorBound Z, D, Q;

    bool
    Finite() const
    {
        return Z.IsFinite() && D.IsFinite() && Q.IsFinite();
    }

    RefOrbitErrorBound
    Weight(int64_t scale) const
    {
        // r = 2^scale. All terms here are in units of Z.
        return Sum(Z,
                   Sum(RefOrbitErrorBound::ScaleByPowerOfTwo(D, scale),
                       RefOrbitErrorBound::ScaleByPowerOfTwo(Q, 2 * scale - 1)));
    }
    void
    ChargeDerivatives(RefOrbitErrorBound bound, int64_t scale)
    {
        D = Sum(D, RefOrbitErrorBound::ScaleByPowerOfTwo(bound, -scale));
        Q = Sum(Q, RefOrbitErrorBound::ScaleByPowerOfTwo(bound, 1 - 2 * scale));
    }
    void
    Charge(RefOrbitErrorBound bound, int64_t scale)
    {
        Z = Sum(Z, bound);
        ChargeDerivatives(bound, scale);
    }
};

struct JetDisk {
    Pair Center;
    RefOrbitErrorBound Error;

    explicit JetDisk(uint32_t bits) : Center(bits) {}
    RefOrbitErrorBound
    Upper() const
    {
        return Sum(Center.Norm(), Error);
    }

    void
    Set(unsigned long integer)
    {
        mpf_set_ui(Center.X, integer);
        mpf_set_ui(Center.Y, 0);
        Error = {};
    }
    void
    Assign(mpf_srcptr x, mpf_srcptr y, RefOrbitErrorBound radius)
    {
        // An mpf_set may discard a suffix when the requested grid shrinks.
        const auto clip = [](mpf_srcptr value, mpf_ptr target) {
            const auto kept = target->_mp_prec + 1;
            return std::abs(value->_mp_size) <= kept
                       ? RefOrbitErrorBound{}
                       : RefOrbitErrorBound::LimbPower(int64_t(value->_mp_exp) - kept);
        };
        Error = Sum(radius, Sum(clip(x, Center.X), clip(y, Center.Y)));
        mpf_set(Center.X, x);
        mpf_set(Center.Y, y);
    }
    void
    Assign(const JetDisk &other)
    {
        Assign(other.Center.X, other.Center.Y, other.Error);
    }
    void
    Swap(JetDisk &other)
    {
        Center.Swap(other.Center);
        std::swap(Error, other.Error);
    }
};

struct Jet {
    JetDisk Z, D, Q;
    explicit Jet(uint32_t bits) : Z(bits), D(bits), Q(bits) {}
    void
    Zero()
    {
        Z.Set(0);
        D.Set(0);
        Q.Set(0);
    }
    void
    Assign(const Jet &other)
    {
        Z.Assign(other.Z);
        D.Assign(other.D);
        Q.Assign(other.Q);
    }
    void
    Swap(Jet &other)
    {
        Z.Swap(other.Z);
        D.Swap(other.D);
        Q.Swap(other.Q);
    }
    JetRadii
    Errors() const
    {
        return {Z.Error, D.Error, Q.Error};
    }
    JetRadii
    Upper() const
    {
        return {Z.Upper(), D.Upper(), Q.Upper()};
    }
    JetRadii
    Norms() const
    {
        return {Z.Center.Norm(), D.Center.Norm(), Q.Center.Norm()};
    }
    void
    SetErrors(const JetRadii &radius)
    {
        Z.Error = radius.Z;
        D.Error = radius.D;
        Q.Error = radius.Q;
    }
    void
    Charge(RefOrbitErrorBound bound, int64_t scale)
    {
        auto e = Errors();
        e.Charge(bound, scale);
        SetErrors(e);
    }
};

// Reusable temporaries keep MPIR allocations out of the inner loops.
// As for Arithmetic, each operation requires a distinct destination.
class JetMath {
public:
    explicit JetMath(uint32_t bits)
        : m_Arithmetic(bits), m_Left(bits), m_Right(bits), m_Middle(bits), m_Sum(bits), m_Rem(bits),
          m_Check(bits), m_Scratch(bits)
    {
    }

    static void
    Add(JetDisk &out, const JetDisk &a, const JetDisk &b)
    {
        const auto round = Arithmetic::Add(out.Center, a.Center, b.Center);
        out.Error = Sum(round, Sum(a.Error, b.Error));
    }

    static void
    Difference(JetDisk &out, const JetDisk &a, const JetDisk &b)
    {
        const auto round = Arithmetic::Subtract(out.Center, a.Center, b.Center);
        out.Error = Sum(round, Sum(a.Error, b.Error));
    }

    void
    Multiply(JetDisk &out, const JetDisk &a, const JetDisk &b)
    {
        const auto round = m_Arithmetic.Multiply(out.Center, a.Center, b.Center);
        const auto inherited = Sum(Product(a.Upper(), b.Error), Product(b.Center.Norm(), a.Error));
        out.Error = Sum(round, inherited);
    }

    static void
    Add(Jet &out, const Jet &a, const Jet &b)
    {
        Add(out.Z, a.Z, b.Z);
        Add(out.D, a.D, b.D);
        Add(out.Q, a.Q, b.Q);
    }

    static void
    Difference(Jet &out, const Jet &a, const Jet &b)
    {
        Difference(out.Z, a.Z, b.Z);
        Difference(out.D, a.D, b.D);
        Difference(out.Q, a.Q, b.Q);
    }

    void
    Multiply(Jet &out, const Jet &a, const Jet &b)
    {
        Multiply(out.Z, a.Z, b.Z);
        Multiply(m_Left, a.D, b.Z);
        if (&a == &b) {
            Add(out.D, m_Left, m_Left);
            Multiply(m_Left, a.Q, b.Z);
            Multiply(m_Middle, a.D, a.D);
            Add(m_Sum, m_Left, m_Middle);
            Add(out.Q, m_Sum, m_Sum);
            return;
        }
        Multiply(m_Right, a.Z, b.D);
        Add(out.D, m_Left, m_Right);
        Multiply(m_Left, a.Q, b.Z);
        Multiply(m_Right, a.Z, b.Q);
        Multiply(m_Middle, a.D, b.D);
        Add(m_Rem, m_Middle, m_Middle);
        Add(m_Sum, m_Left, m_Right);
        Add(out.Q, m_Sum, m_Rem);
    }

    // If the denominator disk excludes zero, the error of the *stored*
    // candidate w is bounded by |a-bw| / lower(|b|). No accuracy assumption
    // about the MPIR division itself is needed.
    static bool
    Divisor(const JetDisk &b, int64_t &exponent)
    {
        const auto x = RefOrbitErrorBound::FromMpfLower(b.Center.X);
        const auto y = RefOrbitErrorBound::FromMpfLower(b.Center.Y);
        if (!x.IsFinite() || !y.IsFinite())
            return false;
        const auto lower = RefOrbitErrorBound::Less(x, y) ? y : x;
        if (lower.IsZero())
            return false;
        exponent = lower.BinaryExponent() - 1;
        return RefOrbitErrorBound::Less(b.Error, RefOrbitErrorBound::PowerOfTwo(exponent));
    }

    bool
    Divide(JetDisk &out, const JetDisk &a, const JetDisk &b)
    {
        int64_t shift{};
        if (!Divisor(b, shift))
            return false;
        const auto &n = a.Center;
        const auto &d = b.Center;
        auto u = m_Scratch.X;
        auto v = m_Scratch.Y;
        auto denominator = m_Check.Center.X;
        mpf_mul(u, d.X, d.X);
        mpf_mul(v, d.Y, d.Y);
        mpf_add(denominator, u, v);
        if (!mpf_sgn(denominator))
            return false;
        mpf_mul(u, n.X, d.X);
        mpf_mul(v, n.Y, d.Y);
        mpf_add(u, u, v);
        mpf_div(out.Center.X, u, denominator);
        mpf_mul(u, n.Y, d.X);
        mpf_mul(v, n.X, d.Y);
        mpf_sub(u, u, v);
        mpf_div(out.Center.Y, u, denominator);
        out.Error = {};
        Multiply(m_Check, b, out);
        Difference(m_Rem, a, m_Check);
        out.Error = RefOrbitErrorBound::ScaleByPowerOfTwo(m_Rem.Upper(), -shift);
        return out.Error.IsFinite();
    }

    // Solve b*w=a in increasing derivative order. Coincident constant
    // components give no inverse even when both slopes differ.
    bool
    Divide(Jet &out, const Jet &a, const Jet &b)
    {
        if (!Divide(out.Z, a.Z, b.Z))
            return false;
        Multiply(m_Left, b.D, out.Z);
        Difference(m_Sum, a.D, m_Left);
        if (!Divide(out.D, m_Sum, b.Z))
            return false;
        Multiply(m_Left, b.Q, out.Z);
        Multiply(m_Right, b.D, out.D);
        Add(m_Middle, m_Right, m_Right);
        Add(m_Sum, m_Left, m_Middle);
        Difference(m_Left, a.Q, m_Sum);
        return Divide(out.Q, m_Left, b.Z);
    }

private:
    Arithmetic m_Arithmetic;
    JetDisk m_Left, m_Right, m_Middle, m_Sum, m_Rem, m_Check;
    Pair m_Scratch;
};

} // namespace FractalShark::ReturnMap
