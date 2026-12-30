#pragma once

#include "HDRFloat.h"
#include <algorithm>
#include <math.h>

namespace FractalShark {

// A shared binary exponent keeps both components on the same grid. Render
// types retain the original 32-bit layout. Host precision estimates can use
// the wider range without losing the relative scale of the components.
template <class SubType, class TExp> class HDRFloatComplex {

private:
    SubType mantissaReal;
    SubType mantissaImag;
    TExp exp;

    using HDRFloat = FractalShark::HDRFloat<SubType, HDROrder::Left, TExp>;

public:
    using TemplateSubType = SubType;

    // Inspection of native words must not normalize the individual coordinates.
    template <class Visitor>
    decltype(auto)
    VisitStored(Visitor visitor) const
    {
        return visitor(mantissaReal, mantissaImag, exp);
    }

    friend class HDRFloatComplex<float>;
    friend class HDRFloatComplex<double>;
    friend class HDRFloatComplex<CudaDblflt<MattDblflt>>;
    friend class HDRFloatComplex<CudaDblflt<dblflt>>;

#ifndef __CUDACC__
    // Preserve both MPIR significands on a shared frexp grid, including
    // subnormals. This conversion is used for host precision estimates,
    // where the renderer's small-addend cutoff would discard useful bits.
    static HDRFloatComplex
    FromMpfAligned(mpf_srcptr real, mpf_srcptr imag)
    requires(std::is_same_v<SubType, double> && std::is_same_v<TExp, int64_t>)
    {
        const auto x = HDRFloat::FromMpfComponents(real);
        const auto y = HDRFloat::FromMpfComponents(imag);
        const auto exponent = !mpf_sgn(real)   ? y.getExp()
                              : !mpf_sgn(imag) ? x.getExp()
                                               : std::max(x.getExp(), y.getExp());
        const auto align = [exponent](const HDRFloat &value) {
            constexpr int limit =
                -std::numeric_limits<double>::min_exponent + std::numeric_limits<double>::digits;
            const auto distance =
                static_cast<uint64_t>(exponent) - static_cast<uint64_t>(value.getExp());
            return value.getMantissa() == 0 || distance > limit
                       ? 0.0
                       : std::ldexp(value.getMantissa(), -static_cast<int>(distance));
        };
        return HDRFloatComplex{exponent, align(x), align(y)};
    }

    template <bool IntegerOutput>
    CUDA_CRAP std::string
    ToString() const
    {
        constexpr bool isDblFlt = std::is_same_v<SubType, CudaDblflt<dblflt>> ||
                                  std::is_same_v<SubType, CudaDblflt<MattDblflt>>;

        if constexpr (!IntegerOutput) {
            if constexpr (!isDblFlt) {
                // Output the mantissa and exponent as doubles:
                return std::format("mantissaReal: {} mantissaImag: {} exp2: {}",
                                   static_cast<double>(this->mantissaReal),
                                   static_cast<double>(this->mantissaImag),
                                   this->exp);
            } else {
                return std::format("{} {} exp2: {}",
                                   this->mantissaReal.template ToString<IntegerOutput>(),
                                   this->mantissaImag.template ToString<IntegerOutput>(),
                                   this->exp);
            }
        } else {
            const uint64_t localExp = static_cast<uint64_t>(this->exp);

            if constexpr (!isDblFlt) {
                // Interpret the bits as integers and output the integers:
                const double localMantissaReal = static_cast<double>(this->mantissaReal);
                const double localMantissaImag = static_cast<double>(this->mantissaImag);
                return std::format("mantissaRealBits(base16): 0x{:x} mantissaImagBits(base16): 0x{:x} "
                                   "exp2(base16): 0x{:x}",
                                   *reinterpret_cast<const uint64_t *>(&localMantissaReal),
                                   *reinterpret_cast<const uint64_t *>(&localMantissaImag),
                                   localExp);
            } else {
                return std::format("{} {} exp2(base16): 0x{:x}",
                                   this->mantissaReal.template ToString<IntegerOutput>(),
                                   this->mantissaImag.template ToString<IntegerOutput>(),
                                   localExp);
            }
        }
    }

    template <bool IntegerOutput>
    CUDA_CRAP void
    FromIStream(std::istream &is)
    {
        constexpr bool isDblFlt = std::is_same_v<SubType, CudaDblflt<dblflt>> ||
                                  std::is_same_v<SubType, CudaDblflt<MattDblflt>>;

        if constexpr (!IntegerOutput) {
            if constexpr (!isDblFlt) {
                // Read the mantissa and exponent as doubles:
                double mantissaRealLocal;
                double mantissaImagLocal;
                int64_t expInt;
                std::string tempstr;
                is >> tempstr >> mantissaRealLocal >> tempstr >> mantissaImagLocal >> tempstr >> expInt;
                this->mantissaReal = static_cast<SubType>(mantissaRealLocal);
                this->mantissaImag = static_cast<SubType>(mantissaImagLocal);
                this->exp = static_cast<TExp>(expInt);
            } else {
                this->mantissaReal.template FromIStream<IntegerOutput>(is);
                this->mantissaImag.template FromIStream<IntegerOutput>(is);

                // Read exponent as integer
                int64_t expInt;
                std::string tempstr;
                is >> tempstr >> expInt;
                this->exp = static_cast<TExp>(expInt);
            }
        } else {
            if constexpr (!isDblFlt) {
                uint64_t mantissaRealLocal;
                uint64_t mantissaImagLocal;
                uint64_t expInt;
                std::string tempstr;
                is >> tempstr >> std::hex >> mantissaRealLocal >> tempstr >> std::hex >>
                    mantissaImagLocal >> tempstr >> std::hex >> expInt;
                this->mantissaReal =
                    static_cast<SubType>(*reinterpret_cast<double *>(&mantissaRealLocal));
                this->mantissaImag =
                    static_cast<SubType>(*reinterpret_cast<double *>(&mantissaImagLocal));
                this->exp = static_cast<TExp>(expInt);
            } else {
                this->mantissaReal.template FromIStream<IntegerOutput>(is);
                this->mantissaImag.template FromIStream<IntegerOutput>(is);

                // Read exponent as integer
                uint64_t expInt;
                std::string tempstr;
                is >> tempstr >> std::hex >> expInt;
                this->exp = static_cast<TExp>(expInt);
            }
        }
    }
#endif

    CUDA_CRAP constexpr HDRFloatComplex()
    {
        mantissaReal = SubType{};
        mantissaImag = SubType{};
        exp = HDRFloat::MIN_BIG_EXPONENT();
    }

    CUDA_CRAP constexpr HDRFloatComplex(SubType mantissaReal, SubType mantissaImag, TExp expIn)
    {
        this->mantissaReal = mantissaReal;
        this->mantissaImag = mantissaImag;
        this->exp = expIn < HDRFloat::MIN_BIG_EXPONENT() ? HDRFloat::MIN_BIG_EXPONENT() : expIn;
    }

    CUDA_CRAP constexpr HDRFloatComplex(TExp expIn, SubType mantissaReal, SubType mantissaImag)
    {
        this->mantissaReal = mantissaReal;
        this->mantissaImag = mantissaImag;
        this->exp = expIn;
    }

    template <class SubType2>
    CUDA_CRAP constexpr explicit HDRFloatComplex(const HDRFloatComplex<SubType2> &other)
    {
        this->mantissaReal = (SubType)other.mantissaReal;
        this->mantissaImag = (SubType)other.mantissaImag;
        this->exp = other.exp;
    }

    CUDA_CRAP constexpr HDRFloatComplex(const HDRFloatComplex &other, TExp exp)
    {
        this->mantissaReal = other.mantissaReal;
        this->mantissaImag = other.mantissaImag;
        this->exp = exp;
    }

    CUDA_CRAP constexpr HDRFloatComplex(const HDRFloat &re, const HDRFloat &im) { setMantexp(re, im); }

    CUDA_CRAP constexpr HDRFloatComplex(SubType re, SubType im)
    {
        setMantexp(HDRFloat(re), HDRFloat(im));
    }

private:
    void CUDA_CRAP
    setMantexp(const HDRFloat &realIn, const HDRFloat &imagIn)
    {

        exp = CudaHostMax(realIn.exp, imagIn.exp);
        mantissaReal = realIn.mantissa * HDRFloat::getMultiplier(realIn.exp - exp);
        mantissaImag = imagIn.mantissa * HDRFloat::getMultiplier(imagIn.exp - exp);
    }

public:
    // friends defined inside class body are inline and are hidden from non-ADL lookup
    friend CUDA_CRAP constexpr HDRFloatComplex
    operator+(HDRFloatComplex lhs,        // passing lhs by value helps optimize chained a+b+c
              const HDRFloatComplex &rhs) // otherwise, both parameters may be const references
    {
        lhs.plus_mutable(rhs); // reuse compound assignment
        return lhs;            // return the result by value (uses move constructor)
    }

    friend CUDA_CRAP constexpr HDRFloatComplex
    operator+(HDRFloatComplex lhs, // passing lhs by value helps optimize chained a+b+c
              const HDRFloat &rhs) // otherwise, both parameters may be const references
    {
        lhs.plus_mutable(rhs); // reuse compound assignment
        return lhs;            // return the result by value (uses move constructor)
    }

    CUDA_CRAP constexpr HDRFloatComplex &
    operator+=(const HDRFloatComplex &other)
    {
        plus_mutable(other);
        return *this;
    }

    CUDA_CRAP bool
    operator==(const HDRFloatComplex &other) const
    {
        if (exp == other.exp && mantissaReal == other.mantissaReal &&
            mantissaImag == other.mantissaImag) {

            return true;
        }

        return false;
    }

    CUDA_CRAP bool
    operator!=(const HDRFloatComplex &other) const
    {
        return !(*this == other);
    }

private:
    HDRFloatComplex CUDA_CRAP
    plus_mutable(HDRFloatComplex value)
    {

        TExp expDiff = exp - value.exp;

        if (expDiff >= HDRFloat::EXPONENT_DIFF_IGNORED) {
            return *this;
        } else if (expDiff >= 0) {
            SubType mul = HDRFloat::getMultiplier(-expDiff);
            mantissaReal = mantissaReal + value.mantissaReal * mul;
            mantissaImag = mantissaImag + value.mantissaImag * mul;
        }
        /*else if(expDiff == 0) {
            mantissaReal = mantissaReal + value.mantissaReal;
            mantissaImag = mantissaImag + value.mantissaImag;
        }*/
        else if (expDiff > HDRFloat::MINUS_EXPONENT_DIFF_IGNORED) {
            SubType mul = HDRFloat::getMultiplier(expDiff);
            exp = value.exp;
            mantissaReal = mantissaReal * mul + value.mantissaReal;
            mantissaImag = mantissaImag * mul + value.mantissaImag;
        } else {
            exp = value.exp;
            mantissaReal = value.mantissaReal;
            mantissaImag = value.mantissaImag;
        }
        return *this;
    }

    HDRFloatComplex CUDA_CRAP
    times(HDRFloatComplex factor) const
    {
        SubType tempMantissaReal =
            (mantissaReal * factor.mantissaReal) - (mantissaImag * factor.mantissaImag);

        SubType tempMantissaImag =
            (mantissaReal * factor.mantissaImag) + (mantissaImag * factor.mantissaReal);

        return HDRFloatComplex(tempMantissaReal, tempMantissaImag, exp + factor.exp);

        /*SubType absRe = Math.abs(tempMantissaReal);
        SubType absIm = Math.abs(tempMantissaImag);
        if (absRe > 1e50 || absIm > 1e50 || absRe < 1e-50 || absIm < 1e-50) {
            p.Reduce();
        }*/
    }

    HDRFloatComplex CUDA_CRAP
    times_mutable(HDRFloatComplex factor)
    {
        SubType tempMantissaReal =
            (mantissaReal * factor.mantissaReal) - (mantissaImag * factor.mantissaImag);

        SubType tempMantissaImag =
            (mantissaReal * factor.mantissaImag) + (mantissaImag * factor.mantissaReal);

        TExp localExp = this->exp + factor.exp;

        mantissaReal = tempMantissaReal;
        mantissaImag = tempMantissaImag;
        this->exp = localExp < HDRFloat::MIN_BIG_EXPONENT() ? HDRFloat::MIN_BIG_EXPONENT() : localExp;

        return *this;
    }

public:
    // friends defined inside class body are inline and are hidden from non-ADL lookup
    friend CUDA_CRAP constexpr HDRFloatComplex
    operator*(HDRFloatComplex lhs,        // passing lhs by value helps optimize chained a+b+c
              const HDRFloatComplex &rhs) // otherwise, both parameters may be const references
    {
        lhs.times_mutable(rhs); // reuse compound assignment
        return lhs;             // return the result by value (uses move constructor)
    }

    // friends defined inside class body are inline and are hidden from non-ADL lookup
    friend CUDA_CRAP constexpr HDRFloatComplex
    operator*(HDRFloatComplex lhs, // passing lhs by value helps optimize chained a+b+c
              const HDRFloat &rhs) // otherwise, both parameters may be const references
    {
        lhs.times_mutable(rhs); // reuse compound assignment
        return lhs;             // return the result by value (uses move constructor)
    }

    CUDA_CRAP constexpr HDRFloatComplex &
    operator*=(const HDRFloatComplex &other)
    {
        times_mutable(other);
        return *this;
    }

private:
    HDRFloatComplex CUDA_CRAP
    times(SubType factor) const
    {
        return times(HDRFloat(factor));
    }

    HDRFloatComplex CUDA_CRAP
    times_mutable(SubType factor)
    {
        return times_mutable(HDRFloat(factor));
    }

    HDRFloatComplex CUDA_CRAP
    times(HDRFloat factor) const
    {
        SubType tempMantissaReal = mantissaReal * factor.mantissa;

        SubType tempMantissaImag = mantissaImag * factor.mantissa;

        return HDRFloatComplex(tempMantissaReal, tempMantissaImag, exp + factor.exp);
    }

    HDRFloatComplex CUDA_CRAP
    times_mutable(HDRFloat factor)
    {
        SubType tempMantissaReal = mantissaReal * factor.mantissa;

        SubType tempMantissaImag = mantissaImag * factor.mantissa;

        TExp expLocal = this->exp + factor.exp;

        mantissaReal = tempMantissaReal;
        mantissaImag = tempMantissaImag;
        this->exp = expLocal < HDRFloat::MIN_BIG_EXPONENT() ? HDRFloat::MIN_BIG_EXPONENT() : expLocal;

        return *this;
    }

    HDRFloatComplex CUDA_CRAP
    plus_mutable(SubType real)
    {
        return plus_mutable(HDRFloat(real));
    }

    HDRFloatComplex CUDA_CRAP
    plus_mutable(HDRFloat real)
    {

        TExp expDiff = exp - real.exp;

        if (expDiff >= HDRFloat::EXPONENT_DIFF_IGNORED) {
            return *this;
        } else if (expDiff >= 0) {
            SubType mul = HDRFloat::getMultiplier(-expDiff);
            mantissaReal = mantissaReal + real.mantissa * mul;
        }
        /*else if(expDiff == 0) {
            mantissaReal = mantissaReal + real.mantissa;
        }*/
        else if (expDiff > HDRFloat::MINUS_EXPONENT_DIFF_IGNORED) {
            SubType mul = HDRFloat::getMultiplier(expDiff);
            exp = real.exp;
            mantissaReal = mantissaReal * mul + real.mantissa;
            mantissaImag = mantissaImag * mul;
        } else {
            exp = real.exp;
            mantissaReal = real.mantissa;
            mantissaImag = SubType{};
        }
        return *this;
    }

    HDRFloatComplex CUDA_CRAP
    sub_mutable(HDRFloatComplex value)
    {

        TExp expDiff = exp - value.exp;

        if (expDiff >= HDRFloat::EXPONENT_DIFF_IGNORED) {
            return *this;
        } else if (expDiff >= 0) {
            SubType mul = HDRFloat::getMultiplier(-expDiff);
            mantissaReal = mantissaReal - value.mantissaReal * mul;
            mantissaImag = mantissaImag - value.mantissaImag * mul;
        }
        /*else if(expDiff == 0) {
            mantissaReal = mantissaReal - value.mantissaReal;
            mantissaImag = mantissaImag - value.mantissaImag;
        }*/
        else if (expDiff > HDRFloat::MINUS_EXPONENT_DIFF_IGNORED) {
            SubType mul = HDRFloat::getMultiplier(expDiff);
            exp = value.exp;
            mantissaReal = mantissaReal * mul - value.mantissaReal;
            mantissaImag = mantissaImag * mul - value.mantissaImag;
        } else {
            exp = value.exp;
            mantissaReal = -value.mantissaReal;
            mantissaImag = -value.mantissaImag;
        }
        return *this;
    }

    HDRFloatComplex CUDA_CRAP
    sub_mutable(HDRFloat real)
    {

        TExp expDiff = exp - real.exp;

        if (expDiff >= HDRFloat::EXPONENT_DIFF_IGNORED) {
            return *this;
        } else if (expDiff >= 0) {
            SubType mul = HDRFloat::getMultiplier(-expDiff);
            mantissaReal = mantissaReal - real.mantissa * mul;
        }
        /*else if(expDiff == 0) {
            mantissaReal = mantissaReal - real.mantissa;
        }*/
        else if (expDiff > HDRFloat::MINUS_EXPONENT_DIFF_IGNORED) {
            SubType mul = HDRFloat::getMultiplier(expDiff);
            exp = real.exp;
            mantissaReal = mantissaReal * mul - real.mantissa;
            mantissaImag = mantissaImag * mul;
        } else {
            exp = real.exp;
            mantissaReal = -real.mantissa;
            mantissaImag = 0;
        }
        return *this;
    }

public:
    // friends defined inside class body are inline and are hidden from non-ADL lookup
    friend CUDA_CRAP constexpr HDRFloatComplex
    operator-(HDRFloatComplex lhs,        // passing lhs by value helps optimize chained a+b+c
              const HDRFloatComplex &rhs) // otherwise, both parameters may be const references
    {
        lhs.sub_mutable(rhs); // reuse compound assignment
        return lhs;           // return the result by value (uses move constructor)
    }

    CUDA_CRAP constexpr HDRFloatComplex &
    operator-=(const HDRFloatComplex &other)
    {
        sub_mutable(other);
        return *this;
    }

private:
    HDRFloatComplex CUDA_CRAP
    sub(SubType real) const
    {
        return sub(HDRFloat(real));
    }

    HDRFloatComplex CUDA_CRAP
    sub_mutable(SubType real)
    {
        return sub_mutable(HDRFloat(real));
    }

public:
    void CUDA_CRAP
    Reduce()
    {
        if (mantissaReal == SubType{} && mantissaImag == SubType{}) {
            return;
        }

        TExp f_expReal;
        TExp f_expImag;

        auto helper = [&](int32_t min_small) {
            TExp expDiff = CudaHostMax(f_expReal, f_expImag) + min_small;
            TExp expCombined = exp + expDiff;
            SubType mul = HDRFloat::getMultiplier(-expDiff);

            mantissaReal *= mul;
            mantissaImag *= mul;
            exp = expCombined;
        };

        static_assert(std::is_same_v<SubType, double> || std::is_same_v<SubType, float> ||
                          std::is_same_v<SubType, CudaDblflt<dblflt>>,
                      "!");

        if constexpr (std::is_same_v<SubType, double>) {
            uint64_t bitsReal = *reinterpret_cast<uint64_t *>(&mantissaReal);
            f_expReal = (TExp)((bitsReal & 0x7FF0'0000'0000'0000UL) >> 52UL);

            uint64_t bitsImag = *reinterpret_cast<uint64_t *>(&mantissaImag);
            f_expImag = (TExp)((bitsImag & 0x7FF0'0000'0000'0000UL) >> 52UL);
            helper(HDRFloat::MIN_SMALL_EXPONENT_DOUBLE());
        } else if constexpr (std::is_same_v<SubType, float>) {
            uint32_t bitsReal = *reinterpret_cast<uint32_t *>(&mantissaReal);
            f_expReal = (TExp)((bitsReal & 0x7F80'0000UL) >> 23UL);

            uint32_t bitsImag = *reinterpret_cast<uint32_t *>(&mantissaImag);
            f_expImag = (TExp)((bitsImag & 0x7F80'0000UL) >> 23UL);
            helper(HDRFloat::MIN_SMALL_EXPONENT_FLOAT());
        } else if constexpr (std::is_same_v<SubType, CudaDblflt<dblflt>>) {
            HDRFloat tempReal(mantissaReal);
            HDRFloat tempImag(mantissaImag);
            tempReal.Reduce();
            tempImag.Reduce();
            TExp tempExp = this->exp;
            setMantexp(tempReal, tempImag);
            this->exp += tempExp;

            // TExp f_expReal, f_expImag;
            // mantissaReal.Reduce(f_expReal);
            // mantissaImag.Reduce(f_expImag);

            // TExp expDiff = std::CudaHostMax(f_expReal, f_expImag) +
            // HDRFloat::MIN_SMALL_EXPONENT_FLOAT(); TExp expCombined = exp + expDiff; exp = expCombined;
        }
    }

private:
    HDRFloatComplex CUDA_CRAP
    square_mutable()
    {
        SubType temp = mantissaReal * mantissaImag;

        TExp newExp = this->exp << 1;
        mantissaReal = (mantissaReal + mantissaImag) * (mantissaReal - mantissaImag);
        mantissaImag = temp + temp;
        this->exp = newExp < HDRFloat::MIN_BIG_EXPONENT() ? HDRFloat::MIN_BIG_EXPONENT() : newExp;

        return *this;
    }

public:
    HDRFloat CUDA_CRAP
    norm_squared() const
    {
        return HDRFloat(exp << 1, mantissaReal * mantissaReal + mantissaImag * mantissaImag);
    }

    HDRFloat CUDA_CRAP
    norm() const
    {
        return HDRFloat(exp, sqrt(mantissaReal * mantissaReal + mantissaImag * mantissaImag));
    }

    HDRFloatComplex CUDA_CRAP
    reciprocal() const
    {
        SubType temp = 1.0f / (mantissaReal * mantissaReal + mantissaImag * mantissaImag);
        return HDRFloatComplex(mantissaReal * temp, -mantissaImag * temp, -exp);
    }

    HDRFloatComplex CUDA_CRAP
    reciprocal_mutable()
    {
        SubType temp = 1.0f / (mantissaReal * mantissaReal + mantissaImag * mantissaImag);
        mantissaReal = mantissaReal * temp;
        mantissaImag = -mantissaImag * temp;
        exp = -exp;
        return *this;
    }

private:
    HDRFloatComplex CUDA_CRAP
    divide_mutable(HDRFloatComplex factor)
    {

        SubType temp = 1.0 / (factor.mantissaReal * factor.mantissaReal +
                              factor.mantissaImag * factor.mantissaImag);

        SubType tempMantissaReal =
            (mantissaReal * factor.mantissaReal + mantissaImag * factor.mantissaImag) * temp;

        SubType tempMantissaImag =
            (mantissaImag * factor.mantissaReal - mantissaReal * factor.mantissaImag) * temp;

        TExp newExp = this->exp - factor.exp;
        mantissaReal = tempMantissaReal;
        mantissaImag = tempMantissaImag;
        this->exp = newExp < HDRFloat::MIN_BIG_EXPONENT() ? HDRFloat::MIN_BIG_EXPONENT() : newExp;

        return *this;
    }

    HDRFloatComplex CUDA_CRAP
    divide_mutable(HDRFloat real)
    {

        TExp newExp = this->exp - real.exp;
        SubType temp = 1.0 / real.mantissa;
        mantissaReal = mantissaReal * temp;
        mantissaImag = mantissaImag * temp;
        this->exp = newExp < HDRFloat::MIN_BIG_EXPONENT() ? HDRFloat::MIN_BIG_EXPONENT() : newExp;

        return *this;
    }

public:
    // friends defined inside class body are inline and are hidden from non-ADL lookup
    friend CUDA_CRAP constexpr HDRFloatComplex
    operator/(HDRFloatComplex lhs,        // passing lhs by value helps optimize chained a+b+c
              const HDRFloatComplex &rhs) // otherwise, both parameters may be const references
    {
        lhs.divide_mutable(rhs); // reuse compound assignment
        return lhs;              // return the result by value (uses move constructor)
    }

    // friends defined inside class body are inline and are hidden from non-ADL lookup
    friend CUDA_CRAP constexpr HDRFloatComplex
    operator/(HDRFloatComplex lhs, // passing lhs by value helps optimize chained a+b+c
              const SubType &rhs)  // otherwise, both parameters may be const references
    {
        lhs.divide_mutable(rhs); // reuse compound assignment
        return lhs;              // return the result by value (uses move constructor)
    }

    CUDA_CRAP constexpr HDRFloatComplex &
    operator/=(const HDRFloatComplex &other)
    {
        divide_mutable(other);
        return *this;
    }

private:
    HDRFloatComplex CUDA_CRAP
    divide_mutable(SubType real)
    {

        return divide_mutable(HDRFloat(real));
    }

public:
    HDRFloat CUDA_CRAP
    getRe() const
    {
        return HDRFloat(exp, mantissaReal);
    }

    HDRFloat CUDA_CRAP
    getIm() const
    {
        return HDRFloat(exp, mantissaImag);
    }

    // Transform recurrence identity needs the stored words. Building two
    // HDR scalars through getRe/getIm can renormalize a head-tail pair.
    template <class Equal>
    CUDA_CRAP bool
    SamePairWords(const HDRFloatComplex &other, Equal equal) const
    requires std::is_same_v<SubType, CudaDblflt<MattDblflt>>
    {
        return exp == other.exp && equal(mantissaReal.d.head, other.mantissaReal.d.head) &&
               equal(mantissaReal.d.tail, other.mantissaReal.d.tail) &&
               equal(mantissaImag.d.head, other.mantissaImag.d.head) &&
               equal(mantissaImag.d.tail, other.mantissaImag.d.tail);
    }

    TExp CUDA_CRAP
    getExp() const
    {
        return exp;
    }

private:
    void CUDA_CRAP
    setExp(TExp expVal)
    {
        this->exp = expVal;
    }
    void CUDA_CRAP
    addExp(TExp expVal)
    {
        this->exp += expVal;
    }

    void CUDA_CRAP
    subExp(TExp expVal)
    {
        this->exp -= expVal;
        this->exp = this->exp < HDRFloat::MIN_BIG_EXPONENT() ? HDRFloat::MIN_BIG_EXPONENT() : this->exp;
    }

public:
    void CUDA_CRAP
    toComplex(SubType &re, SubType &img) const
    {
        // return new Complex(mantissaReal * MantExp.toExp(exp), mantissaImag * MantExp.toExp(exp));
        auto d = HDRFloat::getMultiplier(exp);
        // return new Complex(MantExp.toDouble(mantissaReal, exp), MantExp.toDouble(mantissaImag, exp));
        re = mantissaReal * d;
        img = mantissaImag * d;
    }

    HDRFloat CUDA_CRAP
    chebychevNorm() const
    {
        return HDRFloat::maxBothPositiveReduced(HdrAbs(getRe()), HdrAbs(getIm()));
    }
};

} // namespace FractalShark

#include "FloatComplex.h"
