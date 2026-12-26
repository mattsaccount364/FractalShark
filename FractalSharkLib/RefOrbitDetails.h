#pragma once

#include "HighPrecision.h"
#include "RefOrbitBackendPolicy.h"

#include <utility>

namespace FractalShark {

struct RefOrbitDetails {
    uint64_t InternalPeriodMaybeZero;
    uint64_t CompressedIters;
    uint64_t UncompressedIters;
    uint64_t CompressedIntermediateIters;
    int32_t CompressionErrorExp;
    int32_t IntermediateCompressionErrorExp;
    int64_t DeltaIntermediatePrecision;
    int64_t ExtraIntermediatePrecision;
    uint64_t OrbitMilliseconds;
    uint64_t LAMilliseconds;
    uint64_t LASize;
    std::string PerturbationAlg;
    HighPrecision ZoomFactor;
    // Independent of the current selection and the lifetime of the cache.
    FractalShark::RefOrbitBackend Generator{FractalShark::RefOrbitBackend::Auto};

    const char *
    GeneratorName() const
    {
        return FractalShark::RefOrbitBackendPolicy::GeneratorName(Generator);
    }
    size_t Generation{};
    bool Imported{};
    bool Cached{};
    uint64_t WorkingBits{};
    uint64_t ReplayAnchorBits{};
    uint32_t ActiveLimbs{};
    uint32_t StorageLimbs{};

    RefOrbitDetails()
        : InternalPeriodMaybeZero{}, CompressedIters{}, UncompressedIters{},
          CompressedIntermediateIters{}, CompressionErrorExp{}, IntermediateCompressionErrorExp{},
          DeltaIntermediatePrecision{}, ExtraIntermediatePrecision{}, OrbitMilliseconds{},
          LAMilliseconds{}, LASize{}, PerturbationAlg{}, ZoomFactor{}
    {
    }

    RefOrbitDetails(uint64_t InternalPeriodMaybeZero,
                    uint64_t CompressedIters,
                    uint64_t UncompressedIters,
                    uint64_t CompressedIntermediateIters,
                    int32_t CompressionErrorExp,
                    int32_t IntermediateCompressionErrorExp,
                    int64_t DeltaIntermediatePrecision,
                    int64_t ExtraIntermediatePrecision,
                    uint64_t OrbitMilliseconds,
                    uint64_t LAMilliseconds,
                    uint64_t LASize,
                    std::string PerturbationAlg,
                    HighPrecision ZoomFactor)
        : InternalPeriodMaybeZero{InternalPeriodMaybeZero}, CompressedIters{CompressedIters},
          UncompressedIters{UncompressedIters}, CompressedIntermediateIters{CompressedIntermediateIters},
          CompressionErrorExp{CompressionErrorExp},
          IntermediateCompressionErrorExp{IntermediateCompressionErrorExp},
          DeltaIntermediatePrecision{DeltaIntermediatePrecision},
          ExtraIntermediatePrecision{ExtraIntermediatePrecision}, OrbitMilliseconds{OrbitMilliseconds},
          LAMilliseconds{LAMilliseconds}, LASize{LASize}, PerturbationAlg{std::move(PerturbationAlg)},
          ZoomFactor{std::move(ZoomFactor)}
    {
    }
};

} // namespace FractalShark
