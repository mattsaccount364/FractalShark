#pragma once

#include "HighPrecision.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitPrecisionStats.h"
#include "RefOrbit/RefOrbitStorage.h"
#include "RefOrbit/RefOrbitUpload.h"

#include <optional>
#include <utility>
#include <vector>

namespace FractalShark {

struct RefOrbitDetails {
    uint64_t InternalPeriodMaybeZero;
    uint64_t CompressedIters;
    uint64_t UncompressedIters;
    // Used payload bytes, including the lossless block and span directories.
    // The allocator's reserve and temporary construction state are excluded.
    uint64_t OrbitBytes{};
    uint64_t RawOrbitBytes{};
    uint64_t SharedSpans{};
    RefOrbitStorageMode Storage{};
    // Planned device payload excludes the LA table. CUDA may retry with
    // packed blocks if the preferred direct dictionary does not fit.
    uint64_t PreferredUploadBytes{};
    bool DirectDictionary{};
    RefOrbitUpload Upload{};
    uint64_t CompressedIntermediateIters;
    int32_t CompressionErrorExp;
    int32_t IntermediateCompressionErrorExp;
    int64_t DeltaIntermediatePrecision;
    int64_t ExtraIntermediatePrecision;
    uint64_t OrbitMilliseconds;
    uint64_t LAMilliseconds;
    uint64_t LASize;
    bool LADeduplicated{};
    uint64_t LAPhysicalRows{}, LAIndexedPages{}, LAIndexBytes{}, LABytes{}, LADenseBytes{};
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
    // These belong to the rendered view. An orbit can be safe at its original
    // radius and force several independent reuse exceptions after navigation.
    bool Pinned{};
    std::vector<std::string> PinWarnings;
    // These describe the retained generation, even if the user changes
    // precision or switches backends before looking at the report.
    const char *PointFormat{};
    uint64_t RequestedBits{};
    std::optional<RefOrbitDynamicPrecisionStats> Dynamic;
    uint64_t WorkingBits{};
    uint64_t ReplayAnchorBits{};
    uint32_t ActiveLimbs{};
    uint32_t StorageLimbs{};
    std::optional<RefOrbitReturnMapStats> ReturnMap;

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
