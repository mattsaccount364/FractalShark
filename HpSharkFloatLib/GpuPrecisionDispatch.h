#pragma once

// Unified GPU precision dispatch for all SharkFloatParams families.
//
// Each family struct maps indices 1–12 to a concrete SharkFloatParams alias.
// DispatchByLimbCount selects the correct specialization at runtime based on
// a power-of-2 limb count.

#include "Exceptions.h"
#include "HpSharkFloat.h"

#include <cstdint>

namespace HpShark {

inline constexpr uint32_t MinSupportedLimbCount = 256;
inline constexpr uint32_t MaxSupportedLimbCount = 524288;

// Round a raw limb count up to the nearest supported power-of-2 in [256, 524288].
inline uint32_t
RoundToSupportedLimbCount(uint64_t rawLimbs)
{
    uint32_t p = MinSupportedLimbCount;
    while (p < rawLimbs && p < MaxSupportedLimbCount) {
        p <<= 1;
    }
    return p;
}

// Convert a precision in bits to a supported limb count.
inline uint32_t
BitsToSupportedLimbCount(uint64_t precBits)
{
    uint64_t rawLimbs = precBits / 32 + (precBits % 32 != 0);
    return RoundToSupportedLimbCount(rawLimbs);
}

inline bool
IsSupportedLimbCount(uint32_t limbCount)
{
    return limbCount >= MinSupportedLimbCount && limbCount <= MaxSupportedLimbCount &&
           std::has_single_bit(limbCount);
}

constexpr uint32_t
MinimumEffectiveLimbs(uint32_t storageLimbs)
{
    return storageLimbs / 2u + 1u;
}

// The GPU reference kernel consumes a precision window inside the selected storage bucket. Its
// setup requires that window to cover more than half of the bucket, while the
// input conversion cannot provide more limbs than the bucket stores.
inline uint32_t
GetReferenceEffectivePrecisionLimbs(uint64_t requestedLimbs, uint32_t storageLimbs)
{
    const uint64_t minimumLimbs = MinimumEffectiveLimbs(storageLimbs);
    const uint64_t atLeastMinimum = requestedLimbs < minimumLimbs ? minimumLimbs : requestedLimbs;
    const uint64_t atMostStorage = atLeastMinimum > storageLimbs ? storageLimbs : atLeastMinimum;
    return static_cast<uint32_t>(atMostStorage);
}

// Production reference orbit family: periodicity enabled, SubType=float.
struct SharkParamsBaseFamily {
    using P1 = SharkParams1;
    using P2 = SharkParams2;
    using P3 = SharkParams3;
    using P4 = SharkParams4;
    using P5 = SharkParams5;
    using P6 = SharkParams6;
    using P7 = SharkParams7;
    using P8 = SharkParams8;
    using P9 = SharkParams9;
    using P10 = SharkParams10;
    using P11 = SharkParams11;
    using P12 = SharkParams12;
};

// Nonperiodic kernels have a separate historical size table. These slots are for
// explicit instantiation only. They do not follow the production dispatch powers of two.
struct SharkParamsNPFamily {
    using P1 = SharkParamsNP1;
    using P2 = SharkParamsNP2;
    using P3 = SharkParamsNP3;
    using P4 = SharkParamsNP4;
    using P5 = SharkParamsNP5;
    using P6 = SharkParamsNP6;
    using P7 = SharkParamsNP7;
    using P8 = SharkParamsNP8;
    using P9 = SharkParamsNP9;
    using P10 = SharkParamsNP10;
    using P11 = SharkParamsNP11;
    using P12 = SharkParamsNP12;
};

// Production reference orbit family: periodicity enabled, SubType=double.
struct SharkParamsDblFamily {
    using P1 = SharkParamsDbl1;
    using P2 = SharkParamsDbl2;
    using P3 = SharkParamsDbl3;
    using P4 = SharkParamsDbl4;
    using P5 = SharkParamsDbl5;
    using P6 = SharkParamsDbl6;
    using P7 = SharkParamsDbl7;
    using P8 = SharkParamsDbl8;
    using P9 = SharkParamsDbl9;
    using P10 = SharkParamsDbl10;
    using P11 = SharkParamsDbl11;
    using P12 = SharkParamsDbl12;
};

// Production reference orbit family: periodicity enabled,
// SubType=FractalShark::CudaDblflt<FractalShark::dblflt>.
struct SharkParamsDbfFamily {
    using P1 = SharkParamsDbf1;
    using P2 = SharkParamsDbf2;
    using P3 = SharkParamsDbf3;
    using P4 = SharkParamsDbf4;
    using P5 = SharkParamsDbf5;
    using P6 = SharkParamsDbf6;
    using P7 = SharkParamsDbf7;
    using P8 = SharkParamsDbf8;
    using P9 = SharkParamsDbf9;
    using P10 = SharkParamsDbf10;
    using P11 = SharkParamsDbf11;
    using P12 = SharkParamsDbf12;
};

// Newton-Raphson family: NR derivative tracking, no periodicity.
struct SharkParamsFeatureFinderFamily {
    using P1 = SharkParamsFeatureFinder1;
    using P2 = SharkParamsFeatureFinder2;
    using P3 = SharkParamsFeatureFinder3;
    using P4 = SharkParamsFeatureFinder4;
    using P5 = SharkParamsFeatureFinder5;
    using P6 = SharkParamsFeatureFinder6;
    using P7 = SharkParamsFeatureFinder7;
    using P8 = SharkParamsFeatureFinder8;
    using P9 = SharkParamsFeatureFinder9;
    using P10 = SharkParamsFeatureFinder10;
    using P11 = SharkParamsFeatureFinder11;
    using P12 = SharkParamsFeatureFinder12;
};

// Dispatch a callback f.template operator()<ParamsType>() based on limb count.
// limbCount must be a power-of-2 in [MinSupportedLimbCount, MaxSupportedLimbCount]
// (use RoundToSupportedLimbCount first).
template <class Family, class F>
void
DispatchByLimbCount(uint32_t limbCount, F &&f)
{
    switch (limbCount) {
        case 256:
            f.template operator()<typename Family::P1>();
            break;
        case 512:
            f.template operator()<typename Family::P2>();
            break;
        case 1024:
            f.template operator()<typename Family::P3>();
            break;
        case 2048:
            f.template operator()<typename Family::P4>();
            break;
        case 4096:
            f.template operator()<typename Family::P5>();
            break;
        case 8192:
            f.template operator()<typename Family::P6>();
            break;
        case 16384:
            f.template operator()<typename Family::P7>();
            break;
        case 32768:
            f.template operator()<typename Family::P8>();
            break;
        case 65536:
            f.template operator()<typename Family::P9>();
            break;
        case 131072:
            f.template operator()<typename Family::P10>();
            break;
        case 262144:
            f.template operator()<typename Family::P11>();
            break;
        case 524288:
            f.template operator()<typename Family::P12>();
            break;
        default:
            throw FractalShark::FractalSharkSeriousException("Unsupported limb count for GPU dispatch");
    }
}

} // namespace HpShark
