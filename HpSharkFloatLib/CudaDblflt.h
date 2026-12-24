#pragma once

#ifdef __CUDACC__
#include "dblflt.cuh"
#endif
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>

#include "HighPrecision.h"

namespace FractalShark {

struct MattDblflt;

#ifndef __CUDACC__
using dblflt = MattDblflt;
#endif

// This class implements a wrapper around the CUDA dbldbl type defined
// in dblflt.h.  It implements all the basic arithmetic operators.
// It also implements a few other functions that are useful for
// arithmetic.
#pragma pack(push, 4)
template <typename T = MattDblflt> class CudaDblflt {
public:
    T d;
    using TemplateSubType = CudaDblflt<T>;

    template <class To,
              class From,
              class Res = typename std::enable_if<
                  (sizeof(To) == sizeof(From)) && (alignof(To) == alignof(From)) &&
                      std::is_trivially_copyable<From>::value && std::is_trivially_copyable<To>::value,
                  To>::type>
    CUDA_CRAP const Res &
    bit_cast(const From &src) noexcept
    {
        return *reinterpret_cast<const To *>(&src);
    }

    // Normalize a tail together with its finite, normal binary32 head.
    // Replacing exponent bits would turn an exact zero into a nonzero
    // number and would miss the implicit leading bit at underflow.
    // The factor 2^-127 itself is subnormal, hence the special encoding.
    static CUDA_CRAP float
    ScaleTail(float tail, int32_t headExponent)
    {
#if defined(__CUDA_ARCH__)
        const uint32_t scale = headExponent == 127 ? 0x00400000u : (uint32_t(127 - headExponent) << 23);
        float result;
        // Preserve the binary32 scaling boundary even with fast math.
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(tail), "f"(__uint_as_float(scale)));
        return result;
#else
        return std::ldexp(tail, -headExponent);
#endif
    }

    // Constructs a CudaDblflt that zeros out the head and tail
    CUDA_CRAP
    constexpr CudaDblflt() : d{0.0f, 0.0f} {}

    CUDA_CRAP
    constexpr CudaDblflt(const CudaDblflt &other) : d{other.d.head, other.d.tail} {}

    CudaDblflt &operator=(const CudaDblflt &) = default;

#ifndef __CUDA_ARCH__
    // Constructs a CudaDblflt from a double
    CUDA_CRAP
    constexpr CudaDblflt &
    operator=(double other)
    {
        d = T{other};
        return *this;
    }

    CUDA_CRAP
    constexpr explicit CudaDblflt(double ind) : d{ind} {}
#endif

#ifndef __CUDACC__
    CUDA_CRAP
    constexpr explicit CudaDblflt(const HighPrecision &ind) { d = T{static_cast<double>(ind)}; }
#endif

    CUDA_CRAP
    constexpr explicit CudaDblflt(float d) : d{d} {}

    // Constructs a CudaDblflt from a pair of floats
    CUDA_CRAP
    constexpr explicit CudaDblflt(float head, float tail) : d{head, tail} {}

    // Returns the head of the double-float
    CUDA_CRAP
    constexpr float
    head() const
    {
        return d.head;
    }

    // Returns the tail of the double-float
    CUDA_CRAP
    constexpr float
    tail() const
    {
        return d.tail;
    }

#ifndef __CUDACC__
    template <bool IntegerOutput>
    CUDA_CRAP std::string
    ToString() const
    {
        std::stringstream ss;
        if constexpr (!IntegerOutput) {
            ss << std::setprecision(std::numeric_limits<double>::max_digits10);
            ss << "mantissaOne: " << static_cast<double>(this->d.head)
               << " mantissaTwo: " << static_cast<double>(this->d.tail);
        } else {
            // Interpret the bits as a double and return the string as hex
            auto float1 = static_cast<double>(this->d.head);
            auto float2 = static_cast<double>(this->d.tail);
            auto *float1Bits = reinterpret_cast<uint64_t *>(&float1);
            auto *float2Bits = reinterpret_cast<uint64_t *>(&float2);
            ss << "mantissaOneBits(base16): 0x" << std::hex << *float1Bits
               << " mantissaTwoBits(base16): 0x" << std::hex << *float2Bits;
        }
        return ss.str();
    }

    template <bool IntegerOutput>
    CUDA_CRAP void
    FromIStream(std::istream &is)
    {
        if constexpr (!IntegerOutput) {
            // Read the floats and ignore the strings.
            std::string tempstr;
            is >> tempstr >> d.head >> tempstr >> d.tail;

        } else {
            // Read the hex values and interpret them as floats.
            uint64_t head, tail;
            std::string tempstr;
            is >> tempstr >> std::hex >> head >> tempstr >> std::hex >> tail;
            d.head = static_cast<float>(*reinterpret_cast<double *>(&head));
            d.tail = static_cast<float>(*reinterpret_cast<double *>(&tail));
        }
    }
#endif

#ifndef __CUDACC__
    operator double() const { return (double)d.head + (double)d.tail; }
#endif

#ifdef __CUDACC__
    // template<typename std::enable_if<std::is_same<T, dbldbl>::value, dbldbl>::type * = 0>
    __host__ __device__ explicit
    operator double() const
    {
#ifdef __CUDA_ARCH__
        return dblflt_to_double(d);
#else
        return (double)d.head + (double)d.tail;
#endif
    }

    // Implements operator+ for CudaDblflt
    friend __device__ CudaDblflt
    operator+(CudaDblflt a, const CudaDblflt &b)
    {
        a.d = add_dblflt(a.d, b.d);
        return a;
    }

    // Implements operator- for CudaDblflt
    friend __device__ CudaDblflt
    operator-(CudaDblflt a, const CudaDblflt &b)
    {
        a.d = sub_dblflt(a.d, b.d);
        return a;
    }

    // Implements unary operator- for CudaDblflt
    friend __device__ CudaDblflt
    operator-(CudaDblflt other)
    {
        return CudaDblflt{-other.d.head, -other.d.tail};
    }

    // Implements operator* for CudaDblflt
    friend __device__ CudaDblflt
    operator*(CudaDblflt a, const CudaDblflt &b)
    {
        a.d = mul_dblflt(a.d, b.d);
        return a;
    }

    __device__ CudaDblflt &
    operator*=(const CudaDblflt &b)
    {
        this->d = mul_dblflt(this->d, b.d);
        return *this;
    }

    // Implements square() for CudaDblflt
    __device__ CudaDblflt
    square()
    {
        CudaDblflt tmp(*this);
        tmp.d = sqr_dblflt(d);
        return tmp;
    }

    //  Implements operator/ for CudaDblflt
    friend __device__ CudaDblflt
    operator/(CudaDblflt a, const CudaDblflt &b)
    {
        a.d = div_dblflt(a.d, b.d);
        return a;
    }

    // Implements operator< for CudaDblflt
    __device__ friend bool
    operator<(const CudaDblflt &a, const CudaDblflt &b)
    {
        return a.d.head < b.d.head || (a.d.head == b.d.head && a.d.tail < b.d.tail);
    }

    // Implements operator> for CudaDblflt
    __device__ friend bool
    operator>(const CudaDblflt &a, const CudaDblflt &b)
    {
        return !(a < b) && !(b == a);
    }

    // Implements operator<= for CudaDblflt
    __device__ friend bool
    operator<=(const CudaDblflt &a, const CudaDblflt &b)
    {
        // Scalar perturbation keeps bailout equality. A reversed comparison
        // would reject small norms and continue after an escape.
        return a < b || a == b;
    }

    // Implements operator>= for CudaDblflt
    __device__ friend bool
    operator>=(const CudaDblflt &a, const CudaDblflt &b)
    {
        return !(a < b);
    }

    // Implements operator== for CudaDblflt
    __device__ friend bool
    operator==(const CudaDblflt &a, const CudaDblflt &b)
    {
        return a.d.head == b.d.head && a.d.tail == b.d.tail;
    }

    // Implements operator!= for CudaDblflt
    __device__ friend bool
    operator!=(const CudaDblflt &a, const CudaDblflt &b)
    {
        return !(a == b);
    }

    __device__ CudaDblflt
    abs() const
    {
        if (*this < CudaDblflt(0.0f)) {
            return -(*this);
        }

        return *this;
    }

    static __device__ constexpr int32_t
    MIN_SMALL_EXPONENT_INT()
    {
        return -127;
    }

    __device__ void
    Reduce(int32_t &outExp)
    {
        const auto bits = bit_cast<uint32_t>(d.head);
        const auto field = int32_t((bits >> 23) & 255u);
        outExp = field;
        if (field == 0 || field == 255)
            return;
        const auto head = (bits & 0x807F'FFFFU) | 0x3F80'0000U;
        d.head = bit_cast<const float>(head);
        d.tail = ScaleTail(d.tail, field + MIN_SMALL_EXPONENT_INT());
    }
#endif
};

} // namespace FractalShark

#pragma pack(pop)
