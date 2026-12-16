#pragma once

// GPU kernel communication structures for reference-orbit and Newton-Raphson kernels.
// Include HpSharkFloat.h rather than including this header directly.

enum class PeriodicityResult { Unknown, Continue, PeriodFound, Escaped };

#if !defined(__CUDA_ARCH__)
[[maybe_unused]] static std::string
PeriodicityStrResult(PeriodicityResult periodicityStatus)
{
    switch (periodicityStatus) {
        case PeriodicityResult::Continue:
            return "Continue";
        case PeriodicityResult::PeriodFound:
            return "PeriodFound";
        case PeriodicityResult::Escaped:
            return "Escaped";
        default:
            return "Unknown";
    }
}
#endif

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

struct alignas(16) HpSharkReferencePackedCarryPrefixDescriptor {
    uint32_t AggregateTransform;
    uint32_t PrefixTransform;
    uint32_t State;
    uint32_t Padding;
};

enum class HpSharkReferenceIterationKind : uint32_t {
    Zero = 0u,
    LinearOnly = 1u,
    Ntt = 2u,
};

constexpr uint32_t HpSharkReferencePlanRealProduct = 1u << 0;
constexpr uint32_t HpSharkReferencePlanImagProduct = 1u << 1;
constexpr uint32_t HpSharkReferencePlanRealLinear = 1u << 5;
constexpr uint32_t HpSharkReferencePlanImagLinear = 1u << 6;

struct alignas(16) HpSharkReferenceIterationPlan {
    uint32_t Kind;
    uint32_t PlanSlot;
    uint32_t ActiveN;
    uint32_t LimbCount;
    uint32_t Flags;

    uint32_t ZRealCoefficientShift;
    uint32_t ZImagCoefficientShift;
    uint32_t ZRealResidualBitShift;
    uint32_t ZImagResidualBitShift;

    uint32_t RealCoefficientCount;
    uint32_t ImagCoefficientCount;

    int32_t RealExponent;
    int32_t ImagExponent;

    uint64_t RealProductBitOffset;
    uint64_t ImagProductBitOffset;
    uint64_t RealLinearBitOffset;
    uint64_t ImagLinearBitOffset;
};

namespace HpShark {

// The precision dispatch already identifies the arithmetic type and the
// consumer family. Specialize only the selection table below to time a build.
// Schedule owns the fusion dependency and packing owns the mutually exclusive
// transform support proofs. No feature bits cross the host/device boundary.
enum class OrbitSchedule { Classic, Fused, Pipelined };
enum class OrbitPacking { B16, WideWhenSafe, CyclicRepair };
enum class OrbitLookback { Standard, EarlyPrefix };
enum class OrbitLayout { Standard, Retiled };
enum class OrbitCenter { Standard, Split };

struct ClassicOrbitPolicy {
    static constexpr auto Schedule = OrbitSchedule::Classic;
    static constexpr auto Packing = OrbitPacking::B16;
    static constexpr auto Lookback = OrbitLookback::Standard;
    static constexpr auto Layout = OrbitLayout::Standard;
    static constexpr auto Center = OrbitCenter::Standard;
};

struct FusedOrbitPolicy : ClassicOrbitPolicy {
    static constexpr auto Schedule = OrbitSchedule::Fused;
};
struct EarlyPrefixOrbitPolicy : FusedOrbitPolicy {
    static constexpr auto Lookback = OrbitLookback::EarlyPrefix;
};
struct PipelinedOrbitPolicy : EarlyPrefixOrbitPolicy {
    static constexpr auto Schedule = OrbitSchedule::Pipelined;
};
struct WideOrbitPolicy : ClassicOrbitPolicy {
    static constexpr auto Packing = OrbitPacking::WideWhenSafe;
};
struct RetiledWideOrbitPolicy : WideOrbitPolicy {
    static constexpr auto Layout = OrbitLayout::Retiled;
};
struct PipelinedWideOrbitPolicy : PipelinedOrbitPolicy {
    static constexpr auto Packing = OrbitPacking::WideWhenSafe;
    static constexpr auto Layout = OrbitLayout::Retiled;
};
struct CyclicOrbitPolicy : ClassicOrbitPolicy {
    static constexpr auto Packing = OrbitPacking::CyclicRepair;
};
template <class Base> struct SplitCenterOrbitPolicy : Base {
    static constexpr auto Center = OrbitCenter::Split;
};

// The two-way matrix keeps up to this many binary stages in one
// dimension. With only one dimension, the center pass has one row
// and a single block performs the entire transform. Keep the planner
// and the actual decomposition tied to the same hardware layout.
struct TwoWayMatrix {
    static constexpr uint32_t DimensionBits = 11u;
    static constexpr uint32_t SingleBlockLimit = 1u << DimensionBits;
};

// All periodic rendering families share one schedule, independent of their
// storage bucket and output mantissa. The planner checks the actual support
// before each transform. Derivative and nonperiodic diagnostics stay separate.
template <class P>
struct ReferenceOrbitPolicyFor
    : std::conditional_t<P::EnablePeriodicity, PipelinedWideOrbitPolicy, ClassicOrbitPolicy> {};

template <class P> struct OrbitExecution : ReferenceOrbitPolicyFor<P> {
    static_assert(ReferenceOrbitPolicyFor<P>::Center == OrbitCenter::Standard,
                  "Split center requires the four Newton products");
    static constexpr bool Fuse = ReferenceOrbitPolicyFor<P>::Schedule != OrbitSchedule::Classic;
    static constexpr bool Pipeline = ReferenceOrbitPolicyFor<P>::Schedule == OrbitSchedule::Pipelined;
    static constexpr bool Wide = ReferenceOrbitPolicyFor<P>::Packing == OrbitPacking::WideWhenSafe;
    // The render matrix can use signed 25-bit digits through length 32768.
    // Its two product streams have a smaller envelope than Newton's. The
    // leader checks the actual aligned extent before each matrix step.
    static constexpr uint32_t MinimumLength = 2u * P::GlobalNumUint32;
    static constexpr uint32_t MatrixThreshold = 1024u;
    // A shorter wide transform is only beneficial if the center still
    // spans blocks. The mandatory B16 path has no such restriction.
    static constexpr uint32_t WideThreshold = TwoWayMatrix::SingleBlockLimit;
    static constexpr uint32_t BalancedLengthLimit = 1u << 15u;
    static constexpr bool Balanced =
        Wide && MinimumLength > MatrixThreshold &&MinimumLength <= BalancedLengthLimit;
    static constexpr uint32_t DigitBits = Balanced                               ? 25u
                                          : MinimumLength <= BalancedLengthLimit ? 22u
                                          : MinimumLength <= (1u << 17u)         ? 21u
                                                                                 : 20u;
    // The remaining unsigned widths retain the conservative Packing.caps bound.
    static constexpr uint32_t DigitLengthLimit =
        Balanced ? BalancedLengthLimit : 1u << (19u - 2u * (DigitBits - 20u));
    static constexpr bool Cyclic = ReferenceOrbitPolicyFor<P>::Packing == OrbitPacking::CyclicRepair;
    static constexpr bool Shortcut = ReferenceOrbitPolicyFor<P>::Lookback == OrbitLookback::EarlyPrefix;
    static constexpr bool Retile = ReferenceOrbitPolicyFor<P>::Layout == OrbitLayout::Retiled;
    // The early publication protocol identifies matrix calls by their
    // summary storage. Reject configurations that would silently skip it.
    static_assert(!Shortcut || Fuse, "Early prefix publication requires fused matrix summaries");
};

// RenderPacking.centered bounds |x²-y²| and |2xy| by 2*m*D² per
// coefficient. Computing the maximum m by division avoids overflow.
// The terminal digit counts as one occupied column, even if it is zero.
template <class DigitPolicy> struct ReferenceDigitBounds {
    static constexpr uint32_t Bits = DigitPolicy::DigitBits;
    static_assert(Bits >= 20 && Bits <= (DigitPolicy::Balanced ? 25 : 24));
    static constexpr uint64_t Magnitude =
        DigitPolicy::Balanced ? (1ull << (Bits - 1u)) : (1ull << Bits) - 1u;
    static constexpr uint64_t MaxDigits = (SharkNTT::MagicPrime - 1u) / (4u * Magnitude * Magnitude);
    static constexpr bool AllFit = DigitPolicy::DigitLengthLimit / 2u <= MaxDigits;
};

} // namespace HpShark

// Scratch lives outside the spectral arenas. Inverse tiles still read those
// arenas when the leader initializes the next carry reductions.
struct HpSharkDigitSummary {
    uint32_t Low = UINT32_MAX;
    uint32_t High = 0;
    uint32_t HighNotOnes = 0;
};

struct HpSharkCarrySummaries {
    HpSharkDigitSummary Real, Imag, DzdcReal, DzdcImag;
};

// Keep the classic slot exactly one plan. Each additional field has a
// compile-time owner, so even a wide-only build needs no carry summaries.
struct HpSharkPlanSlot {
    HpSharkReferenceIterationPlan Plan;
};
static_assert(sizeof(HpSharkPlanSlot) == sizeof(HpSharkReferenceIterationPlan));
template <class Base> struct HpSharkWideSlot : Base {
    SharkNTT::Plan Wide;
};
template <class Base> struct HpSharkFusedSlot : Base {
    HpSharkCarrySummaries Carry;
};
template <class Base> struct HpSharkPipelineSlot : Base {
    PeriodicityResult Status = PeriodicityResult::Continue;
};

template <class P> struct HpSharkIterationStorage {
    using PackingSlot = std::conditional_t<HpShark::OrbitExecution<P>::Wide,
                                           HpSharkWideSlot<HpSharkPlanSlot>,
                                           HpSharkPlanSlot>;
    using CarrySlot =
        std::conditional_t<HpShark::OrbitExecution<P>::Fuse, HpSharkFusedSlot<PackingSlot>, PackingSlot>;
    using Slot = std::
        conditional_t<HpShark::OrbitExecution<P>::Pipeline, HpSharkPipelineSlot<CarrySlot>, CarrySlot>;
    struct Pair {
        Slot Even;
        Slot Odd;
    };
    // The leader prepares the opposite slot while peers normalize the suffix.
    // A nonpipelined schedule always publishes the same single slot.
    using Storage = std::conditional_t<HpShark::OrbitExecution<P>::Pipeline, Pair, Slot>;
};

template <class P> using HpSharkIterationSlot = typename HpSharkIterationStorage<P>::Slot;

template <class SharkFloatParams> struct HpSharkReferenceWorkspace {
    using CarryDescriptor = HpSharkReferencePackedCarryPrefixDescriptor;
    static constexpr uint32_t MaxFusedN = 32u * 1024u * 1024u;
    static constexpr uint32_t MaxFusedStages = 25;
    static constexpr uint32_t MinFusedN =
        SharkNTT::NextPow2U32(static_cast<uint32_t>(SharkFloatParams::ReferenceNTTPlan.L));
    static constexpr uint32_t MinFusedStages = SharkNTT::CeilLog2U32(MinFusedN);
    static constexpr uint32_t PlanCacheEntryCount = MaxFusedStages - MinFusedStages + 1u;
    static constexpr uint32_t MaxFusedLimbs = (MaxFusedN * 16u) / 32u + 4u;
    static constexpr uint32_t MaxCarryPrefixParts = (MaxFusedLimbs + 31u) / 32u;
    static constexpr uint32_t CarryPrefixControlCount = 4u;

    static_assert(MinFusedN >= 2u && (MinFusedN & (MinFusedN - 1u)) == 0u);
    static_assert(PlanCacheEntryCount <= 32u);

    uint64_t *ZReal;
    uint64_t *ZImag;
    uint64_t *RealOutput;
    uint64_t *ImagOutput;
    int64_t *RealLimbs;
    int64_t *ImagLimbs;
    uint32_t *MagnitudeDigits;
    uint32_t *Magnitude;
    uint64_t *StageOmegas;
    uint64_t *StageOmegasInverse;
    uint64_t *ForwardTwiddles;
    uint64_t *InverseTwiddles;
    HpSharkReferencePackedCarryPrefixDescriptor *CarryPrefixDescriptors;
    SharkNTT::Plan Plans[PlanCacheEntryCount];
    SharkNTT::RootTables PlanRoots[PlanCacheEntryCount];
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
    typename HpSharkIterationStorage<SharkFloatParams>::Storage Iterations;
};

template <class SharkFloatParams>
constexpr uint32_t
HpSharkReferenceOneShotRequiredStage()
{
    constexpr uint32_t ProductCoefficientCount =
        2u * static_cast<uint32_t>(SharkFloatParams::ReferenceNTTPlan.L) - 1u;
    constexpr uint32_t ProductRequiredStage =
        SharkNTT::CeilLog2U32(SharkNTT::NextPow2U32(ProductCoefficientCount));
    constexpr uint32_t AlignmentRequiredStage =
        HpSharkReferenceWorkspace<SharkFloatParams>::MinFusedStages + 2u;
    return ProductRequiredStage > AlignmentRequiredStage ? ProductRequiredStage : AlignmentRequiredStage;
}

template <class SharkFloatParams> struct HpSharkReferenceResults {
    alignas(16) typename SharkFloatParams::Float RadiusY;
    alignas(16) HpSharkFloat<SharkFloatParams> ZReal;
    alignas(16) HpSharkFloat<SharkFloatParams> ZImag;
    alignas(16) HpSharkFloat<SharkFloatParams> CReal;
    alignas(16) HpSharkFloat<SharkFloatParams> CImag;
    alignas(16) PeriodicityResult PeriodicityStatus;
    alignas(16) typename SharkFloatParams::Float DzdcX;
    alignas(16) typename SharkFloatParams::Float DzdcY;
    alignas(16) uint64_t OutputIterCount;
    alignas(16) uint64_t MaxRuntimeIters;

    static constexpr size_t MaxOutputIters = 1024;
    alignas(16) typename SharkFloatParams::ReferenceIterT OutputIters[MaxOutputIters];

    alignas(16) HpSharkReferenceWorkspace<SharkFloatParams> *Workspace;

    // Host-side lifecycle state. Device code never dereferences these members.
    alignas(16) HpSharkReferenceResults<SharkFloatParams> *DeviceResults;
    alignas(16) uint64_t *DeviceDebugStorage;
    alignas(16) uintptr_t Stream;
    alignas(16) void *KernelArgs[3];
    alignas(16) void *OwnedWorkspaceStorage;
    alignas(16) size_t OwnedWorkspaceStorageBytes;
};

#include "HpSharkNewtonResults.h"

#ifdef _MSC_VER
#pragma warning(pop)
#endif
