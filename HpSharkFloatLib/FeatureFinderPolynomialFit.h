#pragma once

#include "RefOrbitPolynomialFit.h"

namespace HpShark {

// Same signed redundant digit convention as the render fitter. A degree
// seven bivariate row has more products in a column, so use a smaller radix.
// Grid offsets count these digits, not MPIR limbs or 24-bit render digits.
struct FeatureFinderFitDigit {
    int32_t Real, Imag;
    static constexpr int Bits = 22;
    static constexpr int Radix = 1 << Bits;
    static constexpr int MaxBits = 12'288;
    static constexpr int MaximumDigits = (MaxBits + Bits - 1) / Bits;
    static constexpr int MaxDegree = 7;
    // A pure k-th power has k-1 nonlinear products plus the doubled
    // linear one, each with two real products per component. Folded
    // digits are bounded by three radix units. Spend the available
    // signed-column range, rounding down to a whole 32-limb tile.
    static constexpr int WideDegree = MaxDegree;
    static constexpr int WideProducts = 2 * (WideDegree + 1);
    static constexpr int ColumnRoom = (1 << (63 - 2 * Bits)) - 1;
    static constexpr int SafeDigits = ColumnRoom / (9 * WideProducts);
    static constexpr int TileBits = 32 * 32;
    static constexpr int WideBits = (SafeDigits * Bits / TileBits) * TileBits;
    static constexpr int WideDigits = (WideBits + Bits - 1) / Bits;
    static constexpr int MaxTerms = MaxDegree * (MaxDegree + 3) / 2;
};

// Joins are grouped into rounds. The two input slots must be
// disjoint from every other pair in the same round. Grid indices
// count rows of (degree+1) descriptors. Each join has 'degree'
// successive Horner stages and leaves its result in Left.
struct FeatureFinderFitJoin {
    uint32_t Left, Right;
    uint32_t LeftGrid, RightGrid, FirstStage;
};

// Packed in increasing total degree k, then increasing entrance power i.
// For an entrance-only model each diagonal contains just (k,k).
// Every row holds the scalar grid followed by one grid per total degree.
// All monomials on that diagonal use the same magnitude envelope. A piece
// starts at P=t, except the first critical piece which starts at P=t+b.
// Each subsequent row applies P <- 2 H P + P^2 + b.
// Returns true when the cooperative grid applied the requested joins.
// Otherwise each original piece is ready for independent host reduction.
bool FitFeatureFinderPolynomials(int stride,
                                 int degree,
                                 bool entranceOnly,
                                 bool critical,
                                 std::span<const RefOrbitFitPiece> pieces,
                                 std::span<const RefOrbitFitGrid> grids,
                                 std::span<const FeatureFinderFitDigit> bases,
                                 std::span<const FeatureFinderFitJoin> joins,
                                 std::span<const RefOrbitFitPiece> rounds,
                                 std::span<FeatureFinderFitDigit> coefficients);

} // namespace HpShark
