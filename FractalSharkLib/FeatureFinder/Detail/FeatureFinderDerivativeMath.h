#pragma once

#include "ReturnMap/ReturnMapArithmetic.h"

// A jet is (F,F',F''), with true derivatives, not Taylor coefficients.
// The disks are deliberately independent. In particular an inexpensive
// curvature update must never feed a low-precision radius back into Z.
namespace FractalShark {

struct FeatureFinderDerivativeBounds {
    ReturnMapErrorBound Z, D, Q;

    bool
    Finite() const
    {
        return Z.IsFinite() && D.IsFinite() && Q.IsFinite();
    }

    ReturnMapErrorBound
    Weight(int64_t scale) const
    {
        // r = 2^scale. All terms here are in units of Z.
        return ReturnMapErrorBound::Add(
            Z,
            ReturnMapErrorBound::Add(ReturnMapErrorBound::ScaleByPowerOfTwo(D, scale),
                                     ReturnMapErrorBound::ScaleByPowerOfTwo(Q, 2 * scale - 1)));
    }
    // Truncation modulo h and h^2 commutes with every jet operation
    // (including division by a jet with invertible constant). Consequently
    // the same disk majorant applies independently to each prefix. A noisy
    // HDR curvature must never consume the parameter value's error budget.
    // The three returned entries are all in value units, for r = 2^scale.
    FeatureFinderDerivativeBounds
    PrefixWeights(int64_t scale) const
    {
        return {Z,
                ReturnMapErrorBound::Add(Z, ReturnMapErrorBound::ScaleByPowerOfTwo(D, scale)),
                Weight(scale)};
    }

    void
    ChargePrefixes(const FeatureFinderDerivativeBounds &mass, int64_t scale)
    {
        Z = ReturnMapErrorBound::Add(Z, mass.Z);
        D = ReturnMapErrorBound::Add(D, ReturnMapErrorBound::ScaleByPowerOfTwo(mass.D, -scale));
        // Q is the true second derivative, so undo r^2/2, not just r^2.
        Q = ReturnMapErrorBound::Add(Q, ReturnMapErrorBound::ScaleByPowerOfTwo(mass.Q, 1 - 2 * scale));
    }

    void
    ChargeDerivatives(ReturnMapErrorBound bound, int64_t scale)
    {
        D = ReturnMapErrorBound::Add(D, ReturnMapErrorBound::ScaleByPowerOfTwo(bound, -scale));
        Q = ReturnMapErrorBound::Add(Q, ReturnMapErrorBound::ScaleByPowerOfTwo(bound, 1 - 2 * scale));
    }
    void
    Charge(ReturnMapErrorBound bound, int64_t scale)
    {
        Z = ReturnMapErrorBound::Add(Z, bound);
        ChargeDerivatives(bound, scale);
    }
};

struct FeatureFinderComplexDisk {
    ScopedMpirComplex Center;
    ReturnMapErrorBound Error;

    explicit FeatureFinderComplexDisk(uint32_t bits) : Center(bits) {}
    ReturnMapErrorBound
    Upper() const
    {
        return ReturnMapErrorBound::Add(ReturnMapMagnitude(Center), Error);
    }

    void
    Set(unsigned long integer)
    {
        mpf_set_ui(Center.Real(), integer);
        mpf_set_ui(Center.Imag(), 0);
        Error = {};
    }
    void
    Assign(mpf_srcptr x, mpf_srcptr y, ReturnMapErrorBound radius)
    {
        // An mpf_set may discard a suffix when the requested grid shrinks.
        const auto clipX = ReturnMapErrorBound::CopyError(x, Center.Real());
        const auto clipY = ReturnMapErrorBound::CopyError(y, Center.Imag());
        Error = ReturnMapErrorBound::Add(radius, ReturnMapErrorBound::Add(clipX, clipY));
        mpf_set(Center.Real(), x);
        mpf_set(Center.Imag(), y);
    }
    void
    Assign(const FeatureFinderComplexDisk &other)
    {
        Assign(other.Center.Real(), other.Center.Imag(), other.Error);
    }
    void
    Swap(FeatureFinderComplexDisk &other)
    {
        Center.Swap(other.Center);
        std::swap(Error, other.Error);
    }
};

struct FeatureFinderJet {
    FeatureFinderComplexDisk Z, D, Q;
    explicit FeatureFinderJet(uint32_t bits) : Z(bits), D(bits), Q(bits) {}
    void
    Zero()
    {
        Z.Set(0);
        D.Set(0);
        Q.Set(0);
    }
    void
    Assign(const FeatureFinderJet &other)
    {
        Z.Assign(other.Z);
        D.Assign(other.D);
        Q.Assign(other.Q);
    }
    void
    Swap(FeatureFinderJet &other)
    {
        Z.Swap(other.Z);
        D.Swap(other.D);
        Q.Swap(other.Q);
    }
    FeatureFinderDerivativeBounds
    Errors() const
    {
        return {Z.Error, D.Error, Q.Error};
    }
    FeatureFinderDerivativeBounds
    Upper() const
    {
        return {Z.Upper(), D.Upper(), Q.Upper()};
    }
    FeatureFinderDerivativeBounds
    Norms() const
    {
        return {
            ReturnMapMagnitude(Z.Center), ReturnMapMagnitude(D.Center), ReturnMapMagnitude(Q.Center)};
    }
    void
    SetErrors(const FeatureFinderDerivativeBounds &radius)
    {
        Z.Error = radius.Z;
        D.Error = radius.D;
        Q.Error = radius.Q;
    }
    void
    Charge(ReturnMapErrorBound bound, int64_t scale)
    {
        auto e = Errors();
        e.Charge(bound, scale);
        SetErrors(e);
    }
};

// Reusable temporaries keep MPIR allocations out of the inner loops.
// As for Arithmetic, each operation requires a distinct destination.
class FeatureFinderDerivativeMath {
public:
    explicit FeatureFinderDerivativeMath(uint32_t bits)
        : m_Arithmetic(bits), m_Left(bits), m_Right(bits), m_Middle(bits), m_Sum(bits), m_Rem(bits),
          m_Check(bits), m_Scratch(bits)
    {
    }

    static void
    Add(FeatureFinderComplexDisk &out,
        const FeatureFinderComplexDisk &a,
        const FeatureFinderComplexDisk &b)
    {
        const auto round = ReturnMapArithmetic::Add(out.Center, a.Center, b.Center);
        out.Error = ReturnMapErrorBound::Add(round, ReturnMapErrorBound::Add(a.Error, b.Error));
    }

    static void
    Difference(FeatureFinderComplexDisk &out,
               const FeatureFinderComplexDisk &a,
               const FeatureFinderComplexDisk &b)
    {
        const auto round = ReturnMapArithmetic::Subtract(out.Center, a.Center, b.Center);
        out.Error = ReturnMapErrorBound::Add(round, ReturnMapErrorBound::Add(a.Error, b.Error));
    }

    void
    Multiply(FeatureFinderComplexDisk &out,
             const FeatureFinderComplexDisk &a,
             const FeatureFinderComplexDisk &b)
    {
        const auto round = m_Arithmetic.Multiply(out.Center, a.Center, b.Center);
        const auto inherited = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Multiply(a.Upper(), b.Error),
            ReturnMapErrorBound::Multiply(ReturnMapMagnitude(b.Center), a.Error));
        out.Error = ReturnMapErrorBound::Add(round, inherited);
    }

    void
    MultiplyPolynomialCenter(ScopedMpirComplex &out,
                             const ScopedMpirComplex &a,
                             const ScopedMpirComplex &b)
    {
        m_Arithmetic.MultiplyPolynomialCenter(out, a, b);
    }

    static void
    Add(FeatureFinderJet &out, const FeatureFinderJet &a, const FeatureFinderJet &b)
    {
        Add(out.Z, a.Z, b.Z);
        Add(out.D, a.D, b.D);
        Add(out.Q, a.Q, b.Q);
    }

    static void
    Difference(FeatureFinderJet &out, const FeatureFinderJet &a, const FeatureFinderJet &b)
    {
        Difference(out.Z, a.Z, b.Z);
        Difference(out.D, a.D, b.D);
        Difference(out.Q, a.Q, b.Q);
    }

    void
    Multiply(FeatureFinderJet &out, const FeatureFinderJet &a, const FeatureFinderJet &b)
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
    Divisor(const FeatureFinderComplexDisk &b, int64_t &exponent)
    {
        const auto x = ReturnMapErrorBound::FromMpfLower(b.Center.Real());
        const auto y = ReturnMapErrorBound::FromMpfLower(b.Center.Imag());
        if (!x.IsFinite() || !y.IsFinite())
            return false;
        const auto lower = ReturnMapErrorBound::Less(x, y) ? y : x;
        if (lower.IsZero())
            return false;
        exponent = lower.BinaryExponent() - 1;
        return ReturnMapErrorBound::Less(b.Error, ReturnMapErrorBound::PowerOfTwo(exponent));
    }

    bool
    Divide(FeatureFinderComplexDisk &out,
           const FeatureFinderComplexDisk &a,
           const FeatureFinderComplexDisk &b)
    {
        int64_t shift{};
        if (!Divisor(b, shift))
            return false;
        const auto &n = a.Center;
        const auto &d = b.Center;
        auto u = m_Scratch.Real();
        auto v = m_Scratch.Imag();
        auto denominator = m_Check.Center.Real();
        mpf_mul(u, d.Real(), d.Real());
        mpf_mul(v, d.Imag(), d.Imag());
        mpf_add(denominator, u, v);
        if (!mpf_sgn(denominator))
            return false;
        mpf_mul(u, n.Real(), d.Real());
        mpf_mul(v, n.Imag(), d.Imag());
        mpf_add(u, u, v);
        mpf_div(out.Center.Real(), u, denominator);
        mpf_mul(u, n.Imag(), d.Real());
        mpf_mul(v, n.Real(), d.Imag());
        mpf_sub(u, u, v);
        mpf_div(out.Center.Imag(), u, denominator);
        out.Error = {};
        Multiply(m_Check, b, out);
        Difference(m_Rem, a, m_Check);
        out.Error = ReturnMapErrorBound::ScaleByPowerOfTwo(m_Rem.Upper(), -shift);
        return out.Error.IsFinite();
    }

    // Solve b*w=a in increasing derivative order. Coincident constant
    // components give no inverse even when both slopes differ.
    bool
    Divide(FeatureFinderJet &out, const FeatureFinderJet &a, const FeatureFinderJet &b)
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
    ReturnMapArithmetic m_Arithmetic;
    FeatureFinderComplexDisk m_Left, m_Right, m_Middle, m_Sum, m_Rem, m_Check;
    ScopedMpirComplex m_Scratch;
};

} // namespace FractalShark
