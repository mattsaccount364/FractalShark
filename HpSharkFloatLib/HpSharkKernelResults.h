#pragma once

// GPU kernel communication structures for reference-orbit and Newton-Raphson kernels.
// Include HpSharkFloat.h rather than including this header directly.

namespace HpShark {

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

namespace NTT {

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

// The two-way matrix keeps up to this many binary stages in one
// dimension. With only one dimension, the center pass has one row
// and a single block performs the entire transform. Keep the planner
// and the actual decomposition tied to the same hardware layout.
struct TwoWayMatrix {
    static constexpr uint32_t DimensionBits = 11u;
    static constexpr uint32_t SingleBlockLimit = 1u << DimensionBits;
};

// The render planner derives its packing bounds solely from operand capacity.
// Periodic renders try the shorter matrix only when its actual support fits.
template <class P> struct ReferencePacking {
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
        P::EnablePeriodicity && MinimumLength > MatrixThreshold &&MinimumLength <= BalancedLengthLimit;
    static constexpr uint32_t DigitBits = Balanced                               ? 25u
                                          : MinimumLength <= BalancedLengthLimit ? 22u
                                          : MinimumLength <= (1u << 17u)         ? 21u
                                                                                 : 20u;
    // The remaining unsigned widths retain the conservative Packing.caps bound.
    static constexpr uint32_t DigitLengthLimit =
        Balanced ? BalancedLengthLimit : 1u << (19u - 2u * (DigitBits - 20u));

    // RenderPacking.centered bounds each coefficient by 2*m*D², where D
    // bounds the digit magnitude. Division avoids overflowing the field.
    // Count the terminal digit as occupied even when its value is zero.
    static_assert(DigitBits >= 20 && DigitBits <= (Balanced ? 25 : 24));
    static constexpr uint64_t Magnitude =
        Balanced ? (1ull << (DigitBits - 1u)) : (1ull << DigitBits) - 1u;
    static constexpr uint64_t MaxDigits = (HpShark::NTT::MagicPrime - 1u) / (4u * Magnitude * Magnitude);
    static constexpr bool AllFit = DigitLengthLimit / 2u <= MaxDigits;
};

// Scratch lives outside the spectral arenas. Inverse tiles still read those
// arenas when the leader initializes the next carry reductions.
struct HpSharkDigitSummary {
    uint32_t Low = UINT32_MAX;
    uint32_t High = 0;
    uint32_t HighNotOnes = 0;
};

struct HpSharkCarrySummaries {
    HpSharkDigitSummary Real, Imag;
};

// Diagnostics use one plain plan. A periodic renderer also publishes the
// chosen matrix, its two carry reductions and the termination decision.
// The leader can prepare the other slot while peers normalize this one.
struct HpSharkPlanSlot {
    HpSharkReferenceIterationPlan Plan;
};

struct HpSharkRenderSlot {
    HpSharkReferenceIterationPlan Plan;
    HpShark::NTT::Plan Wide;
    HpSharkCarrySummaries Carry;
    PeriodicityResult Status = PeriodicityResult::Continue;
};

template <class P> struct HpSharkIterationStorage {
    using Slot = std::conditional_t<P::EnablePeriodicity, HpSharkRenderSlot, HpSharkPlanSlot>;
    struct Pair {
        Slot Even;
        Slot Odd;
    };
    using Storage = std::conditional_t<P::EnablePeriodicity, Pair, Slot>;
};

template <class P> using HpSharkIterationSlot = typename HpSharkIterationStorage<P>::Slot;

template <class SharkFloatParams> struct HpSharkReferenceWorkspace {
    using CarryDescriptor = HpSharkReferencePackedCarryPrefixDescriptor;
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
    typename HpSharkIterationStorage<SharkFloatParams>::Storage Iterations;
};

template <class SharkFloatParams>
constexpr uint32_t
HpSharkReferenceOneShotRequiredStage()
{
    constexpr uint32_t ProductCoefficientCount =
        2u * static_cast<uint32_t>(SharkFloatParams::ReferenceNTTPlan.L) - 1u;
    constexpr uint32_t ProductRequiredStage =
        HpShark::NTT::CeilLog2U32(HpShark::NTT::NextPow2U32(ProductCoefficientCount));
    constexpr uint32_t AlignmentRequiredStage =
        HpSharkReferenceWorkspace<SharkFloatParams>::MinFusedStages + 2u;
    return ProductRequiredStage > AlignmentRequiredStage ? ProductRequiredStage : AlignmentRequiredStage;
}

} // namespace NTT

// Non-owning view of one capture batch. Each row stores two exponent/sign
// tags (2 * frexp exponent + sign) followed by X and Y, each a normalized
// little-endian magnitude times 2^(exponent - 32*Words). Width is uniform
// within a session and never exceeds the active limbs. An all-zero row
// marks an unsupported step. Only ZeroTag denotes an exact device zero.
struct CaptureWindow {
    static constexpr int MinimumExponent = -(1 << 26);
    static constexpr uint32_t ZeroTag = 0x80000000u;
    // At |component| >= 32 and |c| <= 4 the renderer already has a
    // terminal sample. Retain that sample, but never square it. Squaring
    // two components below 32 and adding c yields components below 2^12.
    static constexpr int LastInputExponent = 5;
    static constexpr int MaximumExponent = 12;
    uint32_t *Data{};
    uint32_t Words{};
    // Hierarchical can request a single wide sample per batch. The prefix
    // holds its zero-based row, maximum component exponent, and the same
    // two-tag layout as a normal row. A zero width leaves the layout of
    // all other captures unchanged. Prefetch owns a separate host copy.
    uint32_t AnchorWords{};

    CUDA_CRAP_BOTH size_t
    PrefixWords() const
    {
        return AnchorWords ? 4 + 2 * AnchorWords : 0;
    }

    CUDA_CRAP_BOTH uint32_t *
    Row(size_t index) const
    {
        return Data + PrefixWords() + 2 * (Words + 1) * index;
    }

    size_t
    Bytes(size_t count) const
    {
        return (PrefixWords() + 2 * (Words + 1) * count) * sizeof(uint32_t);
    }
};

template <class SharkFloatParams> struct HpSharkReferenceResults {
    // The double and paired render paths both start with a binary64 projection.
    // Of 64 leading bits, 53 are retained. The low twelve include the parity bit.
    // Only an even midpoint can round differently when more digits are present.
    static constexpr bool PublishesBinary64 = !std::is_same_v<typename SharkFloatParams::SubType, float>;

    CUDA_CRAP static constexpr bool
    NeedsPublicationTail(uint32_t secondWord)
    {
        constexpr uint32_t discarded = 64 - 53;
        constexpr uint32_t parityAndTail = (1u << (discarded + 1)) - 1u;
        constexpr uint32_t half = 1u << (discarded - 1);
        return (secondWord & parityAndTail) == half;
    }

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

    alignas(16) HpShark::NTT::HpSharkReferenceWorkspace<SharkFloatParams> *Workspace;

    // Only the hybrid NTT specialization writes here. The host allocates
    // one batch lazily and owns it until the session shuts down.
    CaptureWindow DeviceCapture{};

    // Host-side lifecycle state. Device code never dereferences these members.
    alignas(16) HpSharkReferenceResults<SharkFloatParams> *DeviceResults;
    alignas(16) uint64_t *DeviceDebugStorage;
    alignas(16) uintptr_t Stream;
    alignas(16) void *KernelArgs[3];
    alignas(16) void *OwnedWorkspaceStorage;
    alignas(16) size_t OwnedWorkspaceStorageBytes;
};

} // namespace HpShark

#include "HpSharkFeatureFinderResults.h"

#ifdef _MSC_VER
#pragma warning(pop)
#endif
