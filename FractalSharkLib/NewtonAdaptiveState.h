#pragma once

#include "FeatureFinder.h"
#include "NewtonAdaptive.h"
#include "NewtonAdaptiveMath.h"

#include <cmath>

namespace FractalShark::ReturnMap {

inline void
StoreCurvature(mpf_ptr value, const HDRFloat<double> &component)
{
    // MPIR cannot import a nonfinite mantissa. Keep such an endpoint
    // out of both the correction and the checkpoint.
    if (!std::isfinite(component.getMantissa()))
        throw FractalSharkSeriousException("Nonfinite adaptive Newton curvature");
    const auto exponent = int64_t(component.getExp());
    mpf_set_d(value, component.getMantissa());
    if (!mpf_sgn(value))
        return;
    if (exponent < 0)
        mpf_div_2exp(value, value, static_cast<mp_bitcnt_t>(-exponent));
    else
        mpf_mul_2exp(value, value, static_cast<mp_bitcnt_t>(exponent));
}

} // namespace FractalShark::ReturnMap

namespace FractalShark::Newton {

// Each change of parameter invalidates both inner states. The safe state
// precedes the most recent speculative change of width or return jump.
// At index zero neither the CPU nor CUDA may reload any of its components.
inline constexpr uint32_t MaxAdaptiveCorrections = 32;
inline constexpr uint32_t AdaptiveGuardBits = 128;

enum class AdaptivePass : uint64_t {
    Mapped,     // first attempt, possibly using maps of the previous parameter
    Rebuilt,    // fresh maps at this parameter
    Suffix,     // resume the safe endpoint, full width, no maps
    Ordinary,   // independent full-width correction after a failed bound
    Validation, // independent full-width scan including proper divisors
    Complete    // coordinate only, revalidate on every load
};

struct AdaptiveState {
    AdaptiveState(uint32_t bits, NRInnerLoopBackend choice)
        : Choice(choice), Full(ReturnMap::WholeLimbs(bits + AdaptiveGuardBits)), Width(Full),
          Point(Full), Safe(Full)
    {
        Data.coord_prec = bits;
        for (auto *v : {&Data.c_re,
                        &Data.c_im,
                        &Data.cand_re,
                        &Data.cand_im,
                        &Data.sqrRadius,
                        &Data.intrinsicRadius})
            v->precisionInBits(bits);
    }

    NRCheckpointData Data{};
    const NRInnerLoopBackend Choice;
    const uint32_t Full;
    uint32_t Width;
    uint32_t Goal{};
    AdaptivePass Pass{AdaptivePass::Mapped};
    ReturnMap::Jet Point;
    ReturnMap::Jet Safe;
    uint64_t SafeIndex{};
    uint64_t CheckedThrough{};
    bool HasSafe{};

    void
    Start(AdaptivePass pass)
    {
        Pass = pass;
        Data.innerIteration = 0;
        Point.Zero();
        Safe.Zero();
        HasSafe = false;
        SafeIndex = CheckedThrough = 0;
        Width = Full;
    }

    void
    Mark()
    {
        SafeIndex = Data.innerIteration;
        Safe.Assign(Point);
        HasSafe = true;
    }

    void
    Restore()
    {
        Pass = AdaptivePass::Suffix;
        Data.innerIteration = SafeIndex;
        Point.Assign(Safe);
        Width = Full;
        HasSafe = false;
        SafeIndex = 0;
        Safe.Zero();
    }
};

std::unique_ptr<AdaptiveState> LoadAdaptiveState(NRInnerLoopBackend choice);
void WriteAdaptiveState(const AdaptiveState &state, NRCheckpointSavePolicy policy);

} // namespace FractalShark::Newton
