#pragma once

// Newton owns its iteration plan and four-stream carry descriptors. The
// NTT consumes a single validated plan, shared by all resident blocks.
// A failed plan commits no state. Keep causes distinct so the host can report
// which resource prevented a complete orbit without copying a partial endpoint.
namespace HpShark {

enum class FeatureFinderPlanStatus : uint32_t { Ready, Coefficients, MissingPlan, Limbs, CarryTokens };

namespace NTT {
struct alignas(16) HpSharkFeatureFinderPackedCarryPrefixDescriptor {
    uint32_t AggregateTransform;
    uint32_t PrefixTransform;
    uint32_t State;
    uint32_t Padding;
};

enum class HpSharkFeatureFinderIterationKind : uint32_t {
    Zero = 0u,
    LinearOnly = 1u,
    Ntt = 2u,
};

constexpr uint32_t HpSharkFeatureFinderPlanRealProduct = 1u << 0;
constexpr uint32_t HpSharkFeatureFinderPlanImagProduct = 1u << 1;
constexpr uint32_t HpSharkFeatureFinderPlanDzdcP1 = 1u << 2;
constexpr uint32_t HpSharkFeatureFinderPlanDzdcP2 = 1u << 3;
constexpr uint32_t HpSharkFeatureFinderPlanDzdcP3 = 1u << 4;
constexpr uint32_t HpSharkFeatureFinderPlanDzdcProductMask =
    HpSharkFeatureFinderPlanDzdcP1 | HpSharkFeatureFinderPlanDzdcP2 | HpSharkFeatureFinderPlanDzdcP3;
constexpr uint32_t HpSharkFeatureFinderPlanRealLinear = 1u << 5;
constexpr uint32_t HpSharkFeatureFinderPlanImagLinear = 1u << 6;
constexpr uint32_t HpSharkFeatureFinderPlanDzdcOne = 1u << 7;

struct alignas(16) HpSharkFeatureFinderIterationPlan {
    uint32_t Kind;
    uint32_t PlanSlot;
    uint32_t ActiveN;
    uint32_t LimbCount;
    uint32_t Flags;

    uint32_t ZRealCoefficientShift;
    uint32_t ZImagCoefficientShift;
    uint32_t DzdcRealCoefficientShift;
    uint32_t DzdcImagCoefficientShift;
    uint32_t ZRealResidualBitShift;
    uint32_t ZImagResidualBitShift;
    uint32_t DzdcRealResidualBitShift;
    uint32_t DzdcImagResidualBitShift;

    uint32_t RealCoefficientCount;
    uint32_t ImagCoefficientCount;
    uint32_t DzdcRealCoefficientCount;
    uint32_t DzdcImagCoefficientCount;

    int32_t RealExponent;
    int32_t ImagExponent;
    int32_t DzdcRealExponent;
    int32_t DzdcImagExponent;

    uint64_t RealProductBitOffset;
    uint64_t ImagProductBitOffset;
    uint64_t DzdcRealProductBitOffset;
    uint64_t DzdcImagProductBitOffset;
    uint64_t RealLinearBitOffset;
    uint64_t ImagLinearBitOffset;
    uint64_t DzdcRealLinearBitOffset;
};

template <class SharkFloatParams> struct HpSharkFeatureFinderWorkspace {
    using CarryDescriptor = HpSharkFeatureFinderPackedCarryPrefixDescriptor;
    static constexpr uint32_t MaxFusedN = 32u * 1024u * 1024u;
    static constexpr uint32_t MaxFusedStages = 25;
    static constexpr uint32_t MinFusedN =
        HpShark::NTT::NextPow2U32(static_cast<uint32_t>(SharkFloatParams::ReferenceNTTPlan.L));
    static constexpr uint32_t MinFusedStages = HpShark::NTT::CeilLog2U32(MinFusedN);
    static constexpr uint32_t PlanCacheEntryCount = MaxFusedStages - MinFusedStages + 1u;
    static constexpr uint32_t MaxFusedLimbs = (MaxFusedN * 16u) / 32u + 4u;
    static constexpr uint32_t MaxCarryPrefixParts = (MaxFusedLimbs + 31u) / 32u;
    static constexpr uint32_t CarryPrefixControlCount = 4u;

    static_assert(MinFusedN >= 2u && (MinFusedN & (MinFusedN - 1u)) == 0u);
    static_assert(PlanCacheEntryCount <= 32u);

    uint64_t *ZReal;
    uint64_t *ZImag;
    uint64_t *DzdcReal;
    uint64_t *DzdcImag;
    uint64_t *RealOutput;
    uint64_t *ImagOutput;
    uint64_t *DzdcRealOutput;
    uint64_t *DzdcImagOutput;
    int64_t *RealLimbs;
    int64_t *ImagLimbs;
    int64_t *DzdcRealLimbs;
    int64_t *DzdcImagLimbs;
    uint32_t *MagnitudeDigits;
    uint32_t *Magnitude;
    uint64_t *StageOmegas;
    uint64_t *StageOmegasInverse;
    uint64_t *ForwardTwiddles;
    uint64_t *InverseTwiddles;
    HpSharkFeatureFinderPackedCarryPrefixDescriptor *CarryPrefixDescriptors;
    HpShark::NTT::Plan Plans[PlanCacheEntryCount];
    HpShark::NTT::RootTables PlanRoots[PlanCacheEntryCount];
    uint32_t ValidPlanMask;
    uint32_t GeneratedStages;
    uint32_t ActualPrecisionLimbs;
    uint32_t IgnoredPrecisionBits;
    uint32_t ActiveMinFusedN;
    uint32_t ActiveMaxFusedN;
    uint32_t ActiveMinFusedStages;
    uint32_t ActiveMaxFusedStages;
    uint32_t ActiveMaxFusedLimbs;
    uint32_t ActiveMaxCarryPrefixParts;
    uint32_t ActivePlanCacheEntryCount;
    HpSharkFeatureFinderIterationPlan Iteration;
};

} // namespace NTT

template <class SharkFloatParams> struct HpSharkFeatureFinderResults {
    // Immutable inputs precede the contiguous checkpoint span. Publishing
    // an endpoint transfers only z, its two derivatives and progress.
    alignas(16) HpSharkFloat<SharkFloatParams> CReal;
    alignas(16) HpSharkFloat<SharkFloatParams> CImag;
    alignas(16) HpSharkFloat<SharkFloatParams> One;
    alignas(16) HpSharkFloat<SharkFloatParams> ZReal;
    alignas(16) HpSharkFloat<SharkFloatParams> ZImag;
    alignas(16) HpSharkFloat<SharkFloatParams> DzdcReal;
    alignas(16) HpSharkFloat<SharkFloatParams> DzdcImag;
    alignas(16) FeatureFinderPlanStatus Status;
    alignas(16) typename SharkFloatParams::Float D2Real;
    alignas(16) typename SharkFloatParams::Float D2Imag;
    alignas(16) uint64_t OutputIterCount;
    alignas(16) uint64_t MaxRuntimeIters;
    // Bound cancellation latency independently of the renderer's sample capacity.
    static constexpr uint64_t ChunkIterations = 1024;

    alignas(16) HpShark::NTT::HpSharkFeatureFinderWorkspace<SharkFloatParams> *Workspace;

    // Host-side lifecycle state. Device code never dereferences these members.
    alignas(16) HpSharkFeatureFinderResults<SharkFloatParams> *DeviceResults;
    alignas(16) uint64_t *DeviceDebugStorage;
    alignas(16) uintptr_t Stream;
    alignas(16) void *KernelArgs[3];
};

} // namespace HpShark
