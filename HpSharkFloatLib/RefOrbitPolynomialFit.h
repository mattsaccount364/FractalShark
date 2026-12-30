#pragma once

#include <cstdint>
#include <span>

namespace HpShark {

// One signed pair represents (Real + i Imag) * 2^(24 * k). Digits
// within a coefficient are little-endian and deliberately redundant.
// Only its most significant digit is centered. No component has a
// separate sign bit or a different exponent from its partner.
struct RefOrbitFitDigit {
    int32_t Real, Imag;
    static constexpr int Bits = 24;
    static constexpr int Radix = 1 << Bits;
    // Bound the worst signed column of 2HA + 2AC + B^2. Both
    // components involve at most ten real digit products per position.
    static constexpr int MaximumDigits = 240;
    static constexpr int Powers = 4;
};

struct RefOrbitFitGrid {
    int32_t Low;   // Exponent of the least significant digit in units of 24 bits.
    int32_t Count; // Zero denotes the exact zero polynomial coefficient.
};

struct RefOrbitFitRow {
    RefOrbitFitGrid Base;
    RefOrbitFitGrid Linear, Quadratic, Cubic, Quartic;
};

struct RefOrbitFitPiece {
    uint32_t First, Count;
};

// The host plans the input and result grids with outward magnitude
// bounds. Each piece starts from P(t) = t, advances through its own
// consecutive rows, and returns only the last four complex coefficients.
// One base and each returned coefficient occupy 'stride' digit pairs.
void FitRefOrbitPolynomials(int stride,
                            std::span<const RefOrbitFitPiece> pieces,
                            std::span<const RefOrbitFitRow> rows,
                            std::span<const RefOrbitFitDigit> bases,
                            std::span<RefOrbitFitDigit> coefficients);

} // namespace HpShark
