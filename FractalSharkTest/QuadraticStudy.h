#pragma once
#include "LAstep.h"
#include <cstdint>

namespace FractalShark::QuadraticStudy {

// These fields are deliberately absent from the renderer's table ABI.
// A row starts after its exact nonlinear prepare, in coordinates (p,dc).
enum class Method { Linear, Full, Displacement, Mixed, Parameter, Transform, Selective };

template <class Complex> struct Terms {
    Complex U{}, V{}, W{};

    CUDA_CRAP Complex
    Apply(Method method, const Complex &linear, const Complex &p, const Complex &q) const
    {
        switch (method) {
            case Method::Displacement:
                return linear + U * p * p;
            case Method::Mixed:
                return linear + V * p * q;
            case Method::Parameter:
                return linear + W * q * q;
            case Method::Full:
            case Method::Selective:
                return linear + (U * p + V * q) * p + (W * q) * q;
            default:
                return linear;
        }
    }

    // Origin rows have p=d². Hoist V*q and W*q², leaving U*d⁴ as
    // the explicit reduction error. A zero scale cannot be decoded.
    CUDA_CRAP Complex
    Scale(const Complex &a, const Complex &q) const
    {
        return a + V * q;
    }
    CUDA_CRAP Complex
    Bias(const Complex &endpoint, const Complex &b, const Complex &q) const
    {
        return endpoint + (b + W * q) * q;
    }
};

template <class Complex> struct Jet {
    Complex A, B;
    Terms<Complex> Quadratic{};
    // All right hand sides use the old linear coefficients. Reductions
    // follow each recurrence to keep the HDR mantissas in range.
    CUDA_CRAP void
    Advance(const Complex &z, const Complex &one)
    {
        const auto twice = z + z;
        auto &t = Quadratic;
        t.U = twice * t.U + A * A;
        t.V = twice * t.V + A * B + A * B;
        t.W = twice * t.W + B * B;
        t.U.Reduce();
        t.V.Reduce();
        t.W.Reduce();
        A = twice * A;
        B = twice * B + one;
        A.Reduce();
        B.Reduce();
    }
};

// A table-wide choice before any pixels run. Conservative default for an
// unknown cost interval or a failed numerical/finite-state check.
struct Prediction {
    uint64_t BaselineLower;
    uint64_t CandidateUpper;
    uint64_t Setup;
    bool Certified;
    CUDA_CRAP bool
    Choose() const
    {
        return Certified && CandidateUpper < BaselineLower && Setup < BaselineLower - CandidateUpper;
    }
};
} // namespace FractalShark::QuadraticStudy
