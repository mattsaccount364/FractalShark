#include "ReferenceReferenceOrbit2.h"

#include "DbgHeap.h"
#include "DebugChecksumHost.h"
#include "HDRFloat.h"
#include "HpSharkFloat.h"
#include "KernelInvokeReferenceSetup.h"
#include "NTTConstexprGenerator.h"
#include "ReferenceNTT.h"

#include <algorithm>
#include <assert.h>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>

namespace HpShark::Tests {

namespace {

enum class ShiftDir { Left, Right };
enum class SpectrumId { ZReal, ZImag, DzdcReal, DzdcImag, CReal, CImag, One };
enum class TermKind { Product, Linear };

static bool
IsDebugTraceEnabled(HpShark::TestParams::VerboseMode verboseMode)
{
    return verboseMode == HpShark::TestParams::VerboseMode::Debug;
}

template <class SharkFloatParams, class ArrayType>
static void
StoreReferenceDebugState(DebugHostCombo<SharkFloatParams> &debugCombo,
                         DebugStatePurpose purpose,
                         const ArrayType *arrayToChecksum,
                         size_t arraySize)
{
    if constexpr (HpShark::DebugChecksums) {
        constexpr auto CallIndex = 0;
        constexpr auto RecursionDepth = 0;
        constexpr auto UseConvolutionHere = UseConvolution::No;
        auto &debugStates = debugCombo.States;
        assert(static_cast<size_t>(purpose) < debugStates.size());
        debugStates[static_cast<size_t>(purpose)].Reset(
            arrayToChecksum, arraySize, purpose, RecursionDepth, CallIndex, UseConvolutionHere);
    }
}

template <class SharkFloatParams>
static void
StoreReferenceDebugValue(DebugHostCombo<SharkFloatParams> &debugCombo,
                         DebugStatePurpose purpose,
                         const HpSharkFloat<SharkFloatParams> &value)
{
    if constexpr (HpShark::DebugChecksums) {
        constexpr auto callIndex = 0;
        constexpr auto recursionDepth = 0;
        constexpr auto useConvolution = UseConvolution::No;
        auto &debugStates = debugCombo.States;
        assert(static_cast<size_t>(purpose) < debugStates.size());
        debugStates[static_cast<size_t>(purpose)].Reset(
            value, purpose, recursionDepth, callIndex, useConvolution);
    }
}

template <class UInt>
static void
PrintHexValue(const char *label, UInt value, HpShark::TestParams::VerboseMode verboseMode)
{
    if (!IsDebugTraceEnabled(verboseMode))
        return;

    std::cout << "  " << label << "=0x" << std::hex << static_cast<uint64_t>(value) << std::dec;
}

static const char *
SpectrumIdName(SpectrumId id)
{
    switch (id) {
        case SpectrumId::ZReal:
            return "ZReal";
        case SpectrumId::ZImag:
            return "ZImag";
        case SpectrumId::DzdcReal:
            return "DzdcReal";
        case SpectrumId::DzdcImag:
            return "DzdcImag";
        case SpectrumId::CReal:
            return "CReal";
        case SpectrumId::CImag:
            return "CImag";
        case SpectrumId::One:
            return "One";
    }
    return "Unknown";
}

template <class SharkFloatParams>
static void
PrintHpValue(const char *label,
             const HpSharkFloat<SharkFloatParams> &value,
             HpShark::TestParams::VerboseMode verboseMode)
{
    if (!IsDebugTraceEnabled(verboseMode))
        return;

    std::cout << "  " << label << ": " << value.ToHexString() << '\n';
}

template <class Hdr>
static void
PrintHdrValue(const char *label, const Hdr &value, HpShark::TestParams::VerboseMode verboseMode)
{
    if (!IsDebugTraceEnabled(verboseMode))
        return;

    std::cout << "  " << label << ": " << value.template ToString<false>() << " ["
              << value.template ToString<true>() << "]\n";
}

template <class T>
static void
PrintArray(const char *label,
           const T *values,
           size_t count,
           HpShark::TestParams::VerboseMode verboseMode)
{
    if (!IsDebugTraceEnabled(verboseMode))
        return;

    std::cout << "  " << label << " (count=" << count << ")\n";
    for (size_t i = 0; i < count; ++i) {
        std::cout << "    [" << i << "]=0x" << std::hex << static_cast<uint64_t>(values[i]) << std::dec
                  << '\n';
    }
}

template <class SharkFloatParams> struct FusedTerm {
    bool IsZero;
    bool IsNegative;
    int32_t Exponent;
    TermKind Kind;
    SpectrumId A;
    SpectrumId B;
};

constexpr uint32_t MaxFusedN = 32u * 1024u * 1024u;
constexpr uint32_t MaxFusedStages = 25;
constexpr uint32_t MaxFusedLimbs = (MaxFusedN * 16u) / 32u + 4u;

template <class SharkFloatParams> struct FusedPlanCacheTraits {
    static constexpr uint32_t MinFusedN =
        HpShark::NTT::NextPow2U32(static_cast<uint32_t>(SharkFloatParams::ReferenceNTTPlan.L));
    static constexpr uint32_t MinFusedStages = HpShark::NTT::CeilLog2U32(MinFusedN);
    static constexpr uint32_t EntryCount = MaxFusedStages - MinFusedStages + 1u;

    static_assert(MinFusedN >= 2u && (MinFusedN & (MinFusedN - 1u)) == 0u);
    static_assert(EntryCount <= 32u);
};

struct FusedWorkspace {
    uint64_t *ZReal;
    uint64_t *ZImag;
    uint64_t *DzdcReal;
    uint64_t *DzdcImag;
    uint64_t *RealOutput;
    uint64_t *ImagOutput;
    uint64_t *DzdcRealOutput;
    uint64_t *DzdcImagOutput;
    uint64_t *Product;
    int64_t *RealLimbs;
    int64_t *ImagLimbs;
    int64_t *DzdcRealLimbs;
    int64_t *DzdcImagLimbs;
    uint32_t *MagnitudeDigits;
    uint32_t *Magnitude;
    HpShark::NTT::Plan *Plans;
    HpShark::NTT::RootTables *PlanRoots;
    uint32_t ActiveMinFusedN;
    uint32_t ActiveMaxFusedN;
    uint32_t ActiveMinFusedStages;
    uint32_t ActiveMaxFusedStages;
    uint32_t ActiveMaxFusedLimbs;
};

template <class SharkFloatParams> struct GlobalFusedWorkspaceStorage {
    using Cache = FusedPlanCacheTraits<SharkFloatParams>;

    std::unique_ptr<uint64_t[]> ZReal;
    std::unique_ptr<uint64_t[]> ZImag;
    std::unique_ptr<uint64_t[]> DzdcReal;
    std::unique_ptr<uint64_t[]> DzdcImag;
    std::unique_ptr<uint64_t[]> RealOutput;
    std::unique_ptr<uint64_t[]> ImagOutput;
    std::unique_ptr<uint64_t[]> DzdcRealOutput;
    std::unique_ptr<uint64_t[]> DzdcImagOutput;
    std::unique_ptr<uint64_t[]> Product;
    std::unique_ptr<int64_t[]> RealLimbs;
    std::unique_ptr<int64_t[]> ImagLimbs;
    std::unique_ptr<int64_t[]> DzdcRealLimbs;
    std::unique_ptr<int64_t[]> DzdcImagLimbs;
    std::unique_ptr<uint32_t[]> MagnitudeDigits;
    std::unique_ptr<uint32_t[]> Magnitude;
    std::unique_ptr<uint64_t[]> StageOmegas;
    std::unique_ptr<uint64_t[]> StageOmegasInverse;
    std::unique_ptr<uint64_t[]> ForwardTwiddles;
    std::unique_ptr<uint64_t[]> InverseTwiddles;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitZReal;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitZImag;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitNewZReal;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitNewZImag;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitDzdcReal;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitDzdcImag;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitNewDzdcReal;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitNewDzdcImag;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OrbitOne;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OutputZReal;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OutputZImag;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OutputDzdcReal;
    std::unique_ptr<HpSharkFloat<SharkFloatParams>> OutputDzdcImag;
    HpShark::NTT::Plan Plans[Cache::EntryCount]{};
    HpShark::NTT::RootTables PlanRoots[Cache::EntryCount]{};
    uint32_t ActiveMinFusedN = Cache::MinFusedN;
    uint32_t ActiveMaxFusedN = MaxFusedN;
    uint32_t ActiveMinFusedStages = Cache::MinFusedStages;
    uint32_t ActiveMaxFusedStages = MaxFusedStages;
    uint32_t ActiveMaxFusedLimbs = MaxFusedLimbs;
    uint32_t Capacity = 0;
    uint64_t LoadedPreparedTablesId = 0;
};

template <class SharkFloatParams>
static GlobalFusedWorkspaceStorage<SharkFloatParams> &
GetGlobalFusedWorkspaceStorage()
{
    static GlobalFusedWorkspaceStorage<SharkFloatParams> global;
    return global;
}

template <class SharkFloatParams>
static void
EnsureGlobalFusedWorkspace(uint32_t capacity, uint32_t limbCapacity)
{
    using Cache = FusedPlanCacheTraits<SharkFloatParams>;
    auto &global = GetGlobalFusedWorkspaceStorage<SharkFloatParams>();
    // Rebind the root pointers whenever a larger prepared transform needs new backing storage.
    if (global.Capacity >= capacity)
        return;
    global = GlobalFusedWorkspaceStorage<SharkFloatParams>{};
    {
        global.ZReal = std::make_unique<uint64_t[]>(capacity);
        global.ZImag = std::make_unique<uint64_t[]>(capacity);
        global.RealOutput = std::make_unique<uint64_t[]>(capacity);
        global.ImagOutput = std::make_unique<uint64_t[]>(capacity);
        if constexpr (SharkFloatParams::EnableFeatureFinder)
            global.DzdcRealOutput = std::make_unique<uint64_t[]>(capacity);
        if constexpr (SharkFloatParams::EnableFeatureFinder)
            global.DzdcImagOutput = std::make_unique<uint64_t[]>(capacity);
        global.Product = std::make_unique<uint64_t[]>(capacity);
        global.RealLimbs = std::make_unique<int64_t[]>(limbCapacity);
        global.ImagLimbs = std::make_unique<int64_t[]>(limbCapacity);
        if constexpr (SharkFloatParams::EnableFeatureFinder)
            global.DzdcRealLimbs = std::make_unique<int64_t[]>(limbCapacity);
        if constexpr (SharkFloatParams::EnableFeatureFinder)
            global.DzdcImagLimbs = std::make_unique<int64_t[]>(limbCapacity);
        global.MagnitudeDigits = std::make_unique<uint32_t[]>(limbCapacity);
        global.Magnitude = std::make_unique<uint32_t[]>(limbCapacity);
        global.StageOmegas = std::make_unique<uint64_t[]>(MaxFusedStages);
        global.StageOmegasInverse = std::make_unique<uint64_t[]>(MaxFusedStages);
        global.ForwardTwiddles = std::make_unique<uint64_t[]>(capacity);
        global.InverseTwiddles = std::make_unique<uint64_t[]>(capacity);
        for (uint32_t slot = 0; slot < Cache::EntryCount; ++slot) {
            const uint32_t stages = Cache::MinFusedStages + slot;
            const uint32_t n = 1u << stages;
            global.Plans[slot] = {SharkFloatParams::ReferenceNTTPlan.n32,
                                  SharkFloatParams::ReferenceNTTPlan.b,
                                  SharkFloatParams::ReferenceNTTPlan.L,
                                  static_cast<int>(n),
                                  static_cast<int>(stages),
                                  SharkFloatParams::ReferenceNTTPlan.ok};
            global.PlanRoots[slot] = {static_cast<int32_t>(stages),
                                      global.StageOmegas.get(),
                                      global.StageOmegasInverse.get(),
                                      static_cast<int32_t>(n),
                                      nullptr,
                                      0,
                                      0,
                                      global.ForwardTwiddles.get(),
                                      global.InverseTwiddles.get(),
                                      n - 1u};
        }
    }

    if (!global.OrbitZReal) {
        global.OrbitZReal = std::make_unique<HpSharkFloat<SharkFloatParams>>();
        global.OrbitZImag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
        global.OrbitNewZReal = std::make_unique<HpSharkFloat<SharkFloatParams>>();
        global.OrbitNewZImag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
        global.OutputZReal = std::make_unique<HpSharkFloat<SharkFloatParams>>();
        global.OutputZImag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    }

    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        if (!global.DzdcReal) {
            global.DzdcReal = std::make_unique<uint64_t[]>(capacity);
            global.DzdcImag = std::make_unique<uint64_t[]>(capacity);
        }
        if (!global.OrbitDzdcReal) {
            global.OrbitDzdcReal = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            global.OrbitDzdcImag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            global.OrbitNewDzdcReal = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            global.OrbitNewDzdcImag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            global.OrbitOne = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            global.OutputDzdcReal = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            global.OutputDzdcImag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
        }
    }
    global.Capacity = capacity;
}

template <class SharkFloatParams>
static FusedWorkspace
GetGlobalFusedWorkspace()
{
    auto &global = GetGlobalFusedWorkspaceStorage<SharkFloatParams>();
    return {global.ZReal.get(),
            global.ZImag.get(),
            global.DzdcReal.get(),
            global.DzdcImag.get(),
            global.RealOutput.get(),
            global.ImagOutput.get(),
            global.DzdcRealOutput.get(),
            global.DzdcImagOutput.get(),
            global.Product.get(),
            global.RealLimbs.get(),
            global.ImagLimbs.get(),
            global.DzdcRealLimbs.get(),
            global.DzdcImagLimbs.get(),
            global.MagnitudeDigits.get(),
            global.Magnitude.get(),
            global.Plans,
            global.PlanRoots,
            global.ActiveMinFusedN,
            global.ActiveMaxFusedN,
            global.ActiveMinFusedStages,
            global.ActiveMaxFusedStages,
            global.ActiveMaxFusedLimbs};
}

template <class SharkFloatParams>
static void
LoadPreparedTables(const HpShark::NTT::ReferencePreparedTables<SharkFloatParams> &preparedTables)
{
    using Cache = FusedPlanCacheTraits<SharkFloatParams>;
    auto &global = GetGlobalFusedWorkspaceStorage<SharkFloatParams>();
    if (global.LoadedPreparedTablesId == preparedTables.GetId())
        return;

    // The solvers have different descriptor layouts. Bind the copy to the
    // prepared table's pointee type, including the Newton spectra.
    typename HpShark::NTT::ReferencePreparedTables<SharkFloatParams>::Workspace deviceWorkspace{};
    HpShark::RefOrbitArithmetic::CheckCuda(cudaMemcpy(&deviceWorkspace,
                                                      preparedTables.GetDeviceDescriptor(),
                                                      sizeof(deviceWorkspace),
                                                      cudaMemcpyDeviceToHost),
                                           "cudaMemcpy(Reference prepared descriptor D2H)");
    if (deviceWorkspace.ActiveMaxFusedN == 0 || deviceWorkspace.ActiveMaxFusedLimbs == 0 ||
        deviceWorkspace.ActiveMinFusedStages < Cache::MinFusedStages ||
        deviceWorkspace.ActiveMaxFusedStages < deviceWorkspace.ActiveMinFusedStages ||
        deviceWorkspace.ActiveMaxFusedStages >= Cache::MinFusedStages + Cache::EntryCount ||
        deviceWorkspace.ActivePlanCacheEntryCount !=
            deviceWorkspace.ActiveMaxFusedStages - deviceWorkspace.ActiveMinFusedStages + 1u)
        throw FractalShark::FractalSharkSeriousException(
            "Invalid prepared table workspace for CPU reference");
    const uint32_t firstSlot = deviceWorkspace.ActiveMinFusedStages - Cache::MinFusedStages;
    const uint32_t activePlanMask = deviceWorkspace.ActivePlanCacheEntryCount == 32u
                                        ? ~0u
                                        : (1u << deviceWorkspace.ActivePlanCacheEntryCount) - 1u;
    const uint32_t fullPlanMask = activePlanMask << firstSlot;
    if (deviceWorkspace.ValidPlanMask != fullPlanMask)
        throw FractalShark::FractalSharkSeriousException("Reference prepared tables are incomplete");

    EnsureGlobalFusedWorkspace<SharkFloatParams>(deviceWorkspace.ActiveMaxFusedN,
                                                 deviceWorkspace.ActiveMaxFusedLimbs);
    // A failed copy must never leave a partially overwritten table marked valid.
    global.LoadedPreparedTablesId = 0;
    const auto copy = [](void *destination, const void *source, size_t bytes, const char *operation) {
        HpShark::RefOrbitArithmetic::CheckCuda(
            cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToHost), operation);
    };
    copy(global.StageOmegas.get(),
         deviceWorkspace.StageOmegas,
         deviceWorkspace.ActiveMaxFusedStages * sizeof(uint64_t),
         "cudaMemcpy(Reference stage omegas D2H)");
    copy(global.StageOmegasInverse.get(),
         deviceWorkspace.StageOmegasInverse,
         deviceWorkspace.ActiveMaxFusedStages * sizeof(uint64_t),
         "cudaMemcpy(Reference inverse stage omegas D2H)");
    copy(global.ForwardTwiddles.get(),
         deviceWorkspace.ForwardTwiddles,
         deviceWorkspace.ActiveMaxFusedN * sizeof(uint64_t),
         "cudaMemcpy(Reference forward twiddles D2H)");
    copy(global.InverseTwiddles.get(),
         deviceWorkspace.InverseTwiddles,
         deviceWorkspace.ActiveMaxFusedN * sizeof(uint64_t),
         "cudaMemcpy(Reference inverse twiddles D2H)");
    for (uint32_t index = 0; index < deviceWorkspace.ActivePlanCacheEntryCount; ++index) {
        const uint32_t slot = firstSlot + index;
        global.Plans[slot] = deviceWorkspace.Plans[slot];
        global.PlanRoots[slot].Ninv = deviceWorkspace.PlanRoots[slot].Ninv;
    }
    global.ActiveMinFusedN = deviceWorkspace.ActiveMinFusedN;
    global.ActiveMaxFusedN = deviceWorkspace.ActiveMaxFusedN;
    global.ActiveMinFusedStages = deviceWorkspace.ActiveMinFusedStages;
    global.ActiveMaxFusedStages = deviceWorkspace.ActiveMaxFusedStages;
    global.ActiveMaxFusedLimbs = deviceWorkspace.ActiveMaxFusedLimbs;
    global.LoadedPreparedTablesId = preparedTables.GetId();
}

template <class SharkFloatParams> struct FinalizationStream {
    const int64_t *Limbs;
    uint32_t LimbCount;
    int32_t CommonExp;
    HpSharkFloat<SharkFloatParams> *Out;
};

template <class SharkFloatParams>
static void
PrintTerm(const char *label,
          const FusedTerm<SharkFloatParams> &term,
          HpShark::TestParams::VerboseMode verboseMode)
{
    if (!IsDebugTraceEnabled(verboseMode))
        return;

    std::cout << "  " << label << ": zero=" << term.IsZero << " negative=" << term.IsNegative
              << " kind=" << (term.Kind == TermKind::Product ? "product" : "linear")
              << " A=" << SpectrumIdName(term.A) << " B=" << SpectrumIdName(term.B)
              << " exponent=" << term.Exponent << '\n';
}

static void
PrintPlan(const HpShark::NTT::Plan &plan, HpShark::TestParams::VerboseMode verboseMode)
{
    if (!IsDebugTraceEnabled(verboseMode))
        return;

    std::cout << "Reference fused Plan:";
    PrintHexValue("n32", plan.n32, verboseMode);
    PrintHexValue("b", plan.b, verboseMode);
    PrintHexValue("L", plan.L, verboseMode);
    PrintHexValue("N", plan.N, verboseMode);
    PrintHexValue("stages", plan.stages, verboseMode);
    PrintHexValue("ok", plan.ok, verboseMode);
    std::cout << '\n';
}

static uint32_t
ReverseBits32(uint32_t value, int bitCount)
{
    value = (value >> 16) | (value << 16);
    value = ((value & 0x00ff00ffu) << 8) | ((value & 0xff00ff00u) >> 8);
    value = ((value & 0x0f0f0f0fu) << 4) | ((value & 0xf0f0f0f0u) >> 4);
    value = ((value & 0x33333333u) << 2) | ((value & 0xccccccccu) >> 2);
    value = ((value & 0x55555555u) << 1) | ((value & 0xaaaaaaaau) >> 1);
    return value >> (32 - bitCount);
}

static uint64_t
CeilPowerOfTwo(uint64_t value)
{
    if (value <= 1)
        return 1;

    --value;
    value |= value >> 1;
    value |= value >> 2;
    value |= value >> 4;
    value |= value >> 8;
    value |= value >> 16;
    value |= value >> 32;
    return value + 1;
}

static uint32_t
CountTrailingZeros(uint32_t value)
{
    assert(value != 0);
    uint32_t count = 0;
    while ((value & 1u) == 0u) {
        value >>= 1;
        ++count;
    }
    return count;
}

static uint64_t
AddP(uint64_t a, uint64_t b)
{
    uint64_t s = a + b;
    if (s < a || s >= HpShark::NTT::MagicPrime)
        s -= HpShark::NTT::MagicPrime;
    return s;
}

static uint64_t
SubP(uint64_t a, uint64_t b)
{
    return (a >= b) ? (a - b) : (a + HpShark::NTT::MagicPrime - b);
}

template <ShiftDir D, class IntT>
static uint32_t
FunnelShift32(const IntT *data, int idx, int count, int bitOffset)
{
    const int wordOff = bitOffset / 32;
    const int b = bitOffset % 32;

    auto pick = [&](int i) -> uint32_t {
        return (i < 0 || i >= count) ? 0u : static_cast<uint32_t>(data[i]);
    };

    uint32_t low;
    uint32_t high;
    if constexpr (D == ShiftDir::Right) {
        low = pick(idx + wordOff);
        high = pick(idx + wordOff + 1);
    } else {
        low = pick(idx - wordOff);
        high = pick(idx - wordOff - 1);
    }

    if (b == 0)
        return low;
    if constexpr (D == ShiftDir::Right)
        return (low >> b) | (high << (32 - b));
    else
        return (low << b) | (high >> (32 - b));
}

template <ShiftDir D, class IntT>
static void
MultiWordShift(const IntT *in, int inCount, int shiftNeeded, uint32_t *out, int outCount)
{
    for (int i = 0; i < outCount; ++i) {
        out[i] = FunnelShift32<D>(in, i, inCount, shiftNeeded);
    }
}

static int32_t
CountLeadingZeros(uint32_t x)
{
    return static_cast<int32_t>(std::countl_zero(x));
}

template <class SharkFloatParams>
static bool
IsZero(const HpSharkFloat<SharkFloatParams> &value)
{
    for (int i = 0; i < SharkFloatParams::GlobalNumUint32; ++i) {
        if (value.Digits[i] != 0)
            return false;
    }
    return true;
}

template <class SharkFloatParams>
static void
SetZero(HpSharkFloat<SharkFloatParams> *out)
{
    for (int i = 0; i < SharkFloatParams::GlobalNumUint32; ++i)
        out->Digits[i] = 0;
    out->Exponent = -100'000'000;
    out->SetNegative(false);
}

template <class SharkFloatParams>
static FusedTerm<SharkFloatParams>
MakeProductTerm(const HpSharkFloat<SharkFloatParams> &a,
                SpectrumId aId,
                const HpSharkFloat<SharkFloatParams> &b,
                SpectrumId bId,
                bool negate,
                int32_t exponentOffset,
                uint32_t ignoredPrecisionBits)
{
    if (IsZero(a) || IsZero(b)) {
        return {true, false, 0, TermKind::Product, aId, bId};
    }

    const int64_t exponent = static_cast<int64_t>(a.Exponent) + static_cast<int64_t>(b.Exponent) +
                             static_cast<int64_t>(exponentOffset) +
                             2ll * static_cast<int64_t>(ignoredPrecisionBits);
    assert(exponent >= INT32_MIN && exponent <= INT32_MAX);

    return {false,
            static_cast<bool>(a.GetNegative() ^ b.GetNegative() ^ negate),
            static_cast<int32_t>(exponent),
            TermKind::Product,
            aId,
            bId};
}

template <class SharkFloatParams>
static FusedTerm<SharkFloatParams>
MakeLinearTerm(const HpSharkFloat<SharkFloatParams> &a,
               SpectrumId aId,
               bool negate,
               uint32_t ignoredPrecisionBits)
{
    if (IsZero(a)) {
        return {true, false, 0, TermKind::Linear, aId, aId};
    }

    const int64_t exponent =
        static_cast<int64_t>(a.Exponent) + static_cast<int64_t>(ignoredPrecisionBits);
    assert(exponent >= INT32_MIN && exponent <= INT32_MAX);
    return {false,
            static_cast<bool>(a.GetNegative() ^ negate),
            static_cast<int32_t>(exponent),
            TermKind::Linear,
            aId,
            aId};
}

template <class SharkFloatParams>
static bool
ResolveAlignedValueExponent(int32_t &commonExponent,
                            const HpSharkFloat<SharkFloatParams> &value0,
                            const HpSharkFloat<SharkFloatParams> &value1)
{
    const bool value0Zero = IsZero(value0);
    const bool value1Zero = IsZero(value1);
    if (value0Zero && value1Zero) {
        commonExponent = 0;
        return true;
    }
    if (value0Zero) {
        commonExponent = value1.Exponent;
        return false;
    }
    if (value1Zero) {
        commonExponent = value0.Exponent;
        return false;
    }
    commonExponent = std::min(value0.Exponent, value1.Exponent);
    return false;
}

template <class SharkFloatParams>
static FusedTerm<SharkFloatParams>
MakeAlignedProductTerm(bool isZero, int32_t exponent, SpectrumId aId, SpectrumId bId)
{
    return {isZero, false, isZero ? 0 : exponent, TermKind::Product, aId, bId};
}

static uint64_t
AlignedCoefficientShift(int32_t valueExponent, int32_t commonExponent, uint32_t bitsPerCoefficient)
{
    const int64_t shiftBits = static_cast<int64_t>(valueExponent) - commonExponent;
    return shiftBits <= 0 ? 0ull : static_cast<uint64_t>(shiftBits) / bitsPerCoefficient;
}

template <class SharkFloatParams>
static uint32_t
LinearLimbCount()
{
    return (SharkFloatParams::GlobalNumUint32 * 32u + 31u) / 32u + 2u;
}

template <class SharkFloatParams, class... Terms>
static bool
ResolveCommonExponent(int32_t &commonExpOut,
                      const FusedTerm<SharkFloatParams> &first,
                      const Terms &...terms)
{
    bool any = false;
    int32_t commonExp = 0;

    const auto resolveTerm = [&](const FusedTerm<SharkFloatParams> &term) {
        if (term.IsZero)
            return;
        commonExp = any ? std::min(commonExp, term.Exponent) : term.Exponent;
        any = true;
    };

    resolveTerm(first);
    (resolveTerm(terms), ...);

    commonExpOut = any ? commonExp : 0;
    return !any;
}

template <class SharkFloatParams>
static uint64_t
ReadBitsSimple(const HpSharkFloat<SharkFloatParams> &x, int64_t q, int b)
{
    const int B = SharkFloatParams::GlobalNumUint32 * 32;
    if (q >= B || q < 0)
        return 0;

    uint64_t v = 0;
    int need = b;
    int outPos = 0;
    int64_t bit = q;

    while (need > 0 && bit < B) {
        const int64_t w = bit / 32;
        const int off = static_cast<int>(bit % 32);
        const uint32_t limb = (w >= 0) ? x.Digits[static_cast<int>(w)] : 0u;
        const uint32_t chunk = off ? (limb >> off) : limb;
        const int take = std::min(32 - off, need);

        v |= static_cast<uint64_t>(chunk & ((take == 32) ? 0xffffffffu : ((1u << take) - 1u))) << outPos;

        outPos += take;
        need -= take;
        bit += take;
    }
    return (b == 64) ? v : (v & ((1ull << b) - 1ull));
}

template <class SharkFloatParams>
static uint64_t
ReadAlignedBits(const HpSharkFloat<SharkFloatParams> &value,
                uint32_t inputBitOffset,
                int64_t sourceBit,
                int bitCount)
{
    constexpr int TotalBits = SharkFloatParams::GlobalNumUint32 * 32;
    const int64_t lowerBit = static_cast<int64_t>(inputBitOffset);
    const int64_t upperBit = static_cast<int64_t>(TotalBits);
    const int64_t sourceEnd = sourceBit + static_cast<int64_t>(bitCount);
    if (sourceEnd <= lowerBit || sourceBit >= upperBit)
        return 0;

    const int64_t readStart = sourceBit < lowerBit ? lowerBit : sourceBit;
    const int64_t readEnd = sourceEnd > upperBit ? upperBit : sourceEnd;
    if (readStart >= readEnd)
        return 0;

    const int leadingZeroBits = static_cast<int>(readStart - sourceBit);
    const int availableBits = static_cast<int>(readEnd - readStart);
    const uint64_t valueBits = ReadBitsSimple(value, readStart, availableBits);
    return valueBits << leadingZeroBits;
}

template <class SharkFloatParams, bool inverse, bool forwardDIF = false>
static void
NTTRadix2(DebugHostCombo<SharkFloatParams> &debugCombo,
          uint64_t *a,
          uint32_t N,
          uint32_t stages,
          HpShark::NTT::RootTables &rootTables,
          HpShark::TestParams::VerboseMode verboseMode)
{
    if (IsDebugTraceEnabled(verboseMode)) {
        std::cout << "  " << (inverse ? "inverse" : "forward") << " NTT input\n";
        PrintArray("spectrum", a, N, verboseMode);
    }

    uint64_t *stageOmegas;
    uint64_t *stageTwiddles;

    if constexpr (inverse) {
        stageOmegas = rootTables.stage_omegas_inv;
        stageTwiddles = rootTables.stage_twiddles_inv;
    } else {
        stageOmegas = rootTables.stage_omegas;
        stageTwiddles = rootTables.stage_twiddles_fwd;
    }

    if constexpr (forwardDIF) {
        static_assert(!inverse);
        for (uint32_t s = stages; s >= 1; --s) {
            const uint32_t m = 1u << s;
            const uint32_t half = m >> 1;
            const uint64_t wM = stageOmegas[s - 1];
            const uint32_t numTwid = 1u << (s - 1);
            const uint32_t twBase = numTwid - 1u;

            for (uint32_t k = 0; k < N; k += m) {
                for (uint32_t j = 0; j < half; ++j) {
                    const uint32_t i0 = k + j;
                    const uint32_t i1 = i0 + half;
                    const uint64_t u = a[i0];
                    const uint64_t v = a[i1];
                    const uint64_t w = stageTwiddles[twBase + j];
                    const uint64_t sum = AddP(u, v);
                    const uint64_t difference = SubP(u, v);
                    const uint64_t product = HpShark::NTT::MontgomeryMul(debugCombo, difference, w);
                    a[i0] = sum;
                    a[i1] = product;
                    if (IsDebugTraceEnabled(verboseMode)) {
                        std::cout << "  forward DIF butterfly"
                                  << " stage=" << s << " k=" << k << " j=" << j << " i0=" << i0
                                  << " i1=" << i1;
                        PrintHexValue("omega", wM, verboseMode);
                        PrintHexValue("u", u, verboseMode);
                        PrintHexValue("v", v, verboseMode);
                        PrintHexValue("twiddle", w, verboseMode);
                        PrintHexValue("sum", sum, verboseMode);
                        PrintHexValue("difference", difference, verboseMode);
                        PrintHexValue("product", product, verboseMode);
                        std::cout << '\n';
                    }
                }
            }
            if (IsDebugTraceEnabled(verboseMode)) {
                std::cout << "  forward DIF stage " << s << " output\n";
                PrintArray("spectrum", a, N, verboseMode);
            }
            if (s == 1)
                break;
        }
        return;
    }

    for (uint32_t s = 1; s <= stages; ++s) {
        const uint32_t m = 1u << s;
        const uint32_t half = m >> 1;
        const uint64_t wM = stageOmegas[s - 1];
        const uint32_t numTwid = 1u << (s - 1);
        const uint32_t twBase = numTwid - 1u;

        for (uint32_t k = 0; k < N; k += m) {
            for (uint32_t j = 0; j < half; ++j) {
                const uint32_t i0 = k + j;
                const uint32_t i1 = i0 + half;
                const uint64_t u = a[i0];
                const uint64_t v = a[i1];
                const uint64_t w = stageTwiddles[twBase + j];
                const uint64_t t = HpShark::NTT::MontgomeryMul(debugCombo, v, w);
                a[i0] = AddP(u, t);
                a[i1] = SubP(u, t);
                if (IsDebugTraceEnabled(verboseMode)) {
                    std::cout << "  " << (inverse ? "inverse" : "forward") << " butterfly"
                              << " stage=" << s << " k=" << k << " j=" << j << " i0=" << i0
                              << " i1=" << i1;
                    PrintHexValue("omega", wM, verboseMode);
                    PrintHexValue("u", u, verboseMode);
                    PrintHexValue("v", v, verboseMode);
                    PrintHexValue("twiddle", w, verboseMode);
                    PrintHexValue("product", t, verboseMode);
                    PrintHexValue("out0", a[i0], verboseMode);
                    PrintHexValue("out1", a[i1], verboseMode);
                    std::cout << '\n';
                }
            }
        }
        if (IsDebugTraceEnabled(verboseMode)) {
            std::cout << "  " << (inverse ? "inverse" : "forward") << " NTT stage " << s << " output\n";
            PrintArray("spectrum", a, N, verboseMode);
        }
    }
}

template <class SharkFloatParams>
static void
PackForward(DebugHostCombo<SharkFloatParams> &debugCombo,
            const HpSharkFloat<SharkFloatParams> &x,
            const HpShark::NTT::Plan &plan,
            HpShark::NTT::RootTables &roots,
            uint64_t *out,
            uint32_t capacity,
            uint32_t inputBitOffset,
            DebugStatePurpose packedPurpose,
            DebugStatePurpose forwardPurpose,
            HpShark::TestParams::VerboseMode verboseMode)
{
    const uint64_t zeroMont = HpShark::NTT::ToMontgomery(debugCombo, 0);
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    assert(activeN <= capacity);
    assert(zeroMont == 0);
    PrintHpValue("pack input", x, verboseMode);
    PrintHexValue("pack zeroMont", zeroMont, verboseMode);
    if (IsDebugTraceEnabled(verboseMode))
        std::cout << '\n';

    for (uint32_t i = 0; i < activeN; ++i) {
        const uint64_t coeff =
            i < static_cast<uint32_t>(plan.L)
                ? ReadBitsSimple(
                      x, static_cast<int64_t>(inputBitOffset) + static_cast<int64_t>(i) * plan.b, plan.b)
                : 0;
        const uint64_t coeffMont =
            HpShark::NTT::ToMontgomery(debugCombo, coeff % HpShark::NTT::MagicPrime);
        out[i] = coeffMont;
        if (i < static_cast<uint32_t>(plan.L) && IsDebugTraceEnabled(verboseMode)) {
            std::cout << "  pack coefficient index=" << i;
            PrintHexValue("coefficient", coeff, verboseMode);
            PrintHexValue("coefficientMont", coeffMont, verboseMode);
            PrintHexValue("packed", out[i], verboseMode);
            std::cout << '\n';
        }
    }

    PrintArray("naturally packed spectrum", out, activeN, verboseMode);
    StoreReferenceDebugState(debugCombo, packedPurpose, out, activeN);
    NTTRadix2<SharkFloatParams, false, true>(debugCombo,
                                             out,
                                             static_cast<uint32_t>(plan.N),
                                             static_cast<uint32_t>(plan.stages),
                                             roots,
                                             verboseMode);
    StoreReferenceDebugState(debugCombo, forwardPurpose, out, activeN);
}

template <class SharkFloatParams>
static void
PackAlignedForward(DebugHostCombo<SharkFloatParams> &debugCombo,
                   const HpSharkFloat<SharkFloatParams> &value,
                   const HpShark::NTT::Plan &plan,
                   HpShark::NTT::RootTables &roots,
                   uint64_t *out,
                   uint32_t capacity,
                   uint32_t inputBitOffset,
                   uint32_t coefficientShift,
                   uint32_t residualBitShift,
                   bool negative,
                   DebugStatePurpose packedPurpose,
                   DebugStatePurpose forwardPurpose,
                   HpShark::TestParams::VerboseMode verboseMode)
{
    const uint64_t zeroMont = HpShark::NTT::ToMontgomery(debugCombo, 0);
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    assert(activeN <= capacity);
    assert(zeroMont == 0);
    const uint32_t inputCoefficientCount =
        static_cast<uint32_t>(plan.L) + (residualBitShift != 0u ? 1u : 0u);

    for (uint32_t i = 0; i < activeN; ++i) {
        uint64_t packed = 0;
        const bool hasCoefficient =
            i >= coefficientShift && i - coefficientShift < inputCoefficientCount;
        if (hasCoefficient) {
            const uint32_t inputIndex = i - coefficientShift;
            const int64_t sourceBit = static_cast<int64_t>(inputBitOffset) +
                                      static_cast<int64_t>(inputIndex) * static_cast<int64_t>(plan.b) -
                                      static_cast<int64_t>(residualBitShift);
            const uint64_t coefficient =
                ReadAlignedBits(value, inputBitOffset, sourceBit, static_cast<int>(plan.b));
            const uint64_t coefficientMont =
                HpShark::NTT::ToMontgomery(debugCombo, coefficient % HpShark::NTT::MagicPrime);
            packed = coefficientMont;
            if (negative && coefficient != 0)
                packed = SubP(zeroMont, packed);
            if (IsDebugTraceEnabled(verboseMode)) {
                std::cout << "  aligned pack coefficient index=" << i;
                PrintHexValue("coefficient", coefficient, verboseMode);
                PrintHexValue("coefficientMont", coefficientMont, verboseMode);
                PrintHexValue("packed", packed, verboseMode);
                std::cout << '\n';
            }
        }
        out[i] = packed;
    }

    PrintArray("aligned naturally packed spectrum", out, activeN, verboseMode);
    StoreReferenceDebugState(debugCombo, packedPurpose, out, activeN);
    NTTRadix2<SharkFloatParams, false, true>(debugCombo,
                                             out,
                                             static_cast<uint32_t>(plan.N),
                                             static_cast<uint32_t>(plan.stages),
                                             roots,
                                             verboseMode);
    StoreReferenceDebugState(debugCombo, forwardPurpose, out, activeN);
}

template <class SharkFloatParams>
static void
WriteShiftedSpectrum(DebugHostCombo<SharkFloatParams> &debugCombo,
                     const HpShark::NTT::Plan &plan,
                     const HpShark::NTT::RootTables &roots,
                     const uint64_t *source,
                     uint64_t shiftBits,
                     bool negative,
                     uint64_t *dest,
                     uint32_t capacity)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    assert(activeN <= capacity);

    const uint64_t chunkShift = shiftBits / static_cast<uint64_t>(plan.b);
    const uint32_t bitShift = static_cast<uint32_t>(shiftBits % static_cast<uint64_t>(plan.b));
    const uint64_t bitScale = HpShark::NTT::ToMontgomery(debugCombo, 1ull << bitShift);
    const uint64_t zeroMont = HpShark::NTT::ToMontgomery(debugCombo, 0);
    for (uint32_t i = 0; i < activeN; ++i) {
        const uint64_t phaseIndex = ((chunkShift % activeN) * static_cast<uint64_t>(i)) % activeN;
        const uint64_t chunkScale = (chunkShift == 0) ? HpShark::NTT::ToMontgomery<SharkFloatParams>(1)
                                                      : roots.omega_pows[phaseIndex];
        const uint64_t scale = HpShark::NTT::MontgomeryMul(debugCombo, chunkScale, bitScale);
        const uint64_t shifted = HpShark::NTT::MontgomeryMul(debugCombo, source[i], scale);
        const uint32_t reverseIndex = ReverseBits32(i, static_cast<int>(plan.stages));
        dest[reverseIndex] = negative ? SubP(zeroMont, shifted) : shifted;
    }
}

template <class SharkFloatParams>
static void
AddShiftedSpectrum(DebugHostCombo<SharkFloatParams> &debugCombo,
                   const HpShark::NTT::Plan &plan,
                   const HpShark::NTT::RootTables &roots,
                   const uint64_t *source,
                   uint64_t shiftBits,
                   bool negative,
                   uint64_t *dest,
                   uint32_t capacity,
                   HpShark::TestParams::VerboseMode verboseMode)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    assert(activeN <= capacity);

    const uint64_t chunkShift = shiftBits / static_cast<uint64_t>(plan.b);
    const uint32_t bitShift = static_cast<uint32_t>(shiftBits % static_cast<uint64_t>(plan.b));
    const uint64_t bitScale = HpShark::NTT::ToMontgomery(debugCombo, 1ull << bitShift);
    if (IsDebugTraceEnabled(verboseMode)) {
        std::cout << "  AddShiftedSpectrum shiftBits=" << shiftBits << " negative=" << negative;
        PrintHexValue("chunkShift", chunkShift, verboseMode);
        PrintHexValue("bitShift", bitShift, verboseMode);
        PrintHexValue("bitScale", bitScale, verboseMode);
        std::cout << '\n';
    }

    for (uint32_t i = 0; i < activeN; ++i) {
        const uint64_t phaseIndex = ((chunkShift % activeN) * static_cast<uint64_t>(i)) % activeN;
        const uint64_t chunkScale = (chunkShift == 0) ? HpShark::NTT::ToMontgomery<SharkFloatParams>(1)
                                                      : roots.omega_pows[phaseIndex];
        const uint64_t scale = HpShark::NTT::MontgomeryMul(debugCombo, chunkScale, bitScale);
        const uint64_t shifted = HpShark::NTT::MontgomeryMul(debugCombo, source[i], scale);
        const uint32_t reverseIndex = ReverseBits32(i, static_cast<int>(plan.stages));

        if (negative)
            dest[reverseIndex] = SubP(dest[reverseIndex], shifted);
        else
            dest[reverseIndex] = AddP(dest[reverseIndex], shifted);
        if (IsDebugTraceEnabled(verboseMode)) {
            std::cout << "  shifted spectrum index=" << i;
            PrintHexValue("source", source[i], verboseMode);
            PrintHexValue("phaseIndex", phaseIndex, verboseMode);
            PrintHexValue("chunkScale", chunkScale, verboseMode);
            PrintHexValue("scale", scale, verboseMode);
            PrintHexValue("shifted", shifted, verboseMode);
            PrintHexValue("dest", dest[reverseIndex], verboseMode);
            std::cout << '\n';
        }
    }
}

static uint64_t *
GetSpectrum(FusedWorkspace &workspace, SpectrumId id)
{
    switch (id) {
        case SpectrumId::ZReal:
            return workspace.ZReal;
        case SpectrumId::ZImag:
            return workspace.ZImag;
        case SpectrumId::CReal:
        case SpectrumId::CImag:
        case SpectrumId::One:
            assert(false);
            return workspace.ZReal;
        case SpectrumId::DzdcReal:
            return workspace.DzdcReal;
        case SpectrumId::DzdcImag:
            return workspace.DzdcImag;
    }

    assert(false);
    return workspace.ZReal;
}

template <class SharkFloatParams, class... Terms>
static void
AccumulateOutputSpectrum(DebugHostCombo<SharkFloatParams> &debugCombo,
                         const HpShark::NTT::Plan &plan,
                         const HpShark::NTT::RootTables &roots,
                         FusedWorkspace &workspace,
                         int32_t commonExp,
                         uint64_t *dest,
                         DebugStatePurpose checksumPurpose,
                         HpShark::TestParams::VerboseMode verboseMode,
                         const FusedTerm<SharkFloatParams> &first,
                         const Terms &...terms)
{
    const uint64_t zeroMont = HpShark::NTT::ToMontgomery(debugCombo, 0);
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    assert(activeN <= MaxFusedN);
    assert(zeroMont == 0);
    if (IsDebugTraceEnabled(verboseMode)) {
        std::cout << "  AccumulateOutputSpectrum commonExp=" << commonExp << '\n';
        PrintHexValue("zeroMont", zeroMont, verboseMode);
        std::cout << '\n';
    }

    bool hasDestinationValue = false;
    const auto accumulateTerm = [&](const FusedTerm<SharkFloatParams> &term) {
        PrintTerm("accumulate term", term, verboseMode);
        if (term.IsZero) {
            if (IsDebugTraceEnabled(verboseMode))
                std::cout << "  term skipped because it is zero\n";
            return;
        }

        assert(term.Exponent >= commonExp);
        const auto shiftBits =
            static_cast<uint64_t>(static_cast<int64_t>(term.Exponent) - static_cast<int64_t>(commonExp));
        if (IsDebugTraceEnabled(verboseMode)) {
            std::cout << "  term alignment";
            PrintHexValue("shiftBits", shiftBits, verboseMode);
            std::cout << '\n';
        }

        if (term.Kind == TermKind::Product) {
            const uint64_t *a = GetSpectrum(workspace, term.A);
            const uint64_t *b = GetSpectrum(workspace, term.B);
            for (uint32_t i = 0; i < activeN; ++i) {
                workspace.Product[i] = HpShark::NTT::MontgomeryMul(debugCombo, a[i], b[i]);
                if (IsDebugTraceEnabled(verboseMode)) {
                    std::cout << "  product spectrum index=" << i;
                    PrintHexValue("a", a[i], verboseMode);
                    PrintHexValue("b", b[i], verboseMode);
                    PrintHexValue("product", workspace.Product[i], verboseMode);
                    std::cout << '\n';
                }
            }
            PrintArray("product spectrum", workspace.Product, activeN, verboseMode);
            if (hasDestinationValue) {
                AddShiftedSpectrum<SharkFloatParams>(debugCombo,
                                                     plan,
                                                     roots,
                                                     workspace.Product,
                                                     shiftBits,
                                                     term.IsNegative,
                                                     dest,
                                                     MaxFusedN,
                                                     verboseMode);
            } else {
                WriteShiftedSpectrum<SharkFloatParams>(debugCombo,
                                                       plan,
                                                       roots,
                                                       workspace.Product,
                                                       shiftBits,
                                                       term.IsNegative,
                                                       dest,
                                                       MaxFusedN);
            }
        } else {
            const uint64_t *source = GetSpectrum(workspace, term.A);
            if (hasDestinationValue) {
                AddShiftedSpectrum<SharkFloatParams>(debugCombo,
                                                     plan,
                                                     roots,
                                                     source,
                                                     shiftBits,
                                                     term.IsNegative,
                                                     dest,
                                                     MaxFusedN,
                                                     verboseMode);
            } else {
                WriteShiftedSpectrum<SharkFloatParams>(
                    debugCombo, plan, roots, source, shiftBits, term.IsNegative, dest, MaxFusedN);
            }
        }
        hasDestinationValue = true;
        PrintArray("accumulated spectrum", dest, activeN, verboseMode);
    };

    accumulateTerm(first);
    (accumulateTerm(terms), ...);
    assert(hasDestinationValue);
    StoreReferenceDebugState(debugCombo, checksumPurpose, dest, activeN);
}

template <class SharkFloatParams>
static void
UnpackResiduesToSignedLimbs(const uint64_t *normalResidues,
                            const HpShark::NTT::Plan &plan,
                            uint32_t coefficientCount,
                            int64_t *limbs,
                            uint32_t limbCount,
                            HpShark::TestParams::VerboseMode verboseMode)
{
    assert(coefficientCount <= static_cast<uint32_t>(plan.N));
    PrintArray("normal residues", normalResidues, coefficientCount, verboseMode);

    const uint64_t half = (HpShark::NTT::MagicPrime - 1ull) >> 1;
    for (uint32_t j = 0; j < limbCount; ++j) {
        const uint64_t firstBit = j >= 3 ? static_cast<uint64_t>(j - 3) * 32ull : 0ull;
        const uint64_t lastBit = (static_cast<uint64_t>(j) + 1ull) * 32ull - 1ull;
        const uint64_t firstCoefficient = firstBit / static_cast<uint64_t>(plan.b);
        const uint64_t lastCoefficient = lastBit / static_cast<uint64_t>(plan.b);
        int64_t total = 0;

        for (uint64_t i = firstCoefficient; i <= lastCoefficient && i < coefficientCount; ++i) {
            const uint64_t residue = normalResidues[i];
            if (residue == 0)
                continue;

            const bool negative = residue > half;
            const uint64_t magnitude = negative ? HpShark::NTT::MagicPrime - residue : residue;
            const uint64_t shiftedBits = i * static_cast<uint64_t>(plan.b);
            const uint32_t q = static_cast<uint32_t>(shiftedBits >> 5);
            if (q > j || j - q > 3)
                continue;

            const int r = static_cast<int>(shiftedBits & 31);
            const uint64_t lo = r == 0 ? magnitude : magnitude << r;
            const uint64_t hi = r == 0 ? 0ull : magnitude >> (64 - r);
            uint32_t contribution = 0;
            switch (j - q) {
                case 0:
                    contribution = static_cast<uint32_t>(lo);
                    break;
                case 1:
                    contribution = static_cast<uint32_t>(lo >> 32);
                    break;
                case 2:
                    contribution = static_cast<uint32_t>(hi);
                    break;
                case 3:
                    contribution = static_cast<uint32_t>(hi >> 32);
                    break;
            }
            total += negative ? -static_cast<int64_t>(contribution) : static_cast<int64_t>(contribution);
        }
        limbs[j] = total;
    }
    PrintArray("signed limbs", limbs, limbCount, verboseMode);
}

template <class SharkFloatParams>
static int64_t
SignedLinearLimbContribution(const HpSharkFloat<SharkFloatParams> *value,
                             uint32_t inputBitOffset,
                             uint64_t outputBitOffset,
                             uint32_t limbIndex)
{
    if (value == nullptr)
        return 0;

    const uint64_t limbBit = static_cast<uint64_t>(limbIndex) * 32ull;
    if (limbBit + 32ull <= outputBitOffset)
        return 0;

    uint32_t contribution = 0u;
    if (limbBit < outputBitOffset) {
        const uint32_t gap = static_cast<uint32_t>(outputBitOffset - limbBit);
        if (gap < 32u) {
            const uint32_t bitCount = 32u - gap;
            const uint64_t source =
                ReadBitsSimple(*value, static_cast<int64_t>(inputBitOffset), static_cast<int>(bitCount));
            contribution = static_cast<uint32_t>(source << gap);
        }
    } else {
        const uint64_t sourceBit = limbBit - outputBitOffset;
        const uint64_t source =
            ReadBitsSimple(*value, static_cast<int64_t>(inputBitOffset + sourceBit), 32);
        contribution = static_cast<uint32_t>(source);
    }

    const int64_t signedContribution = static_cast<int64_t>(contribution);
    return value->GetNegative() ? -signedContribution : signedContribution;
}

template <class SharkFloatParams>
static void
UnpackAlignedResiduesToSignedLimbs(DebugHostCombo<SharkFloatParams> &debugCombo,
                                   const uint64_t *normalResidues,
                                   const HpShark::NTT::Plan &plan,
                                   const HpShark::NTT::RootTables &roots,
                                   uint32_t coefficientCount,
                                   uint64_t productBitOffset,
                                   const HpSharkFloat<SharkFloatParams> *linearValue,
                                   uint32_t linearInputBitOffset,
                                   uint64_t linearBitOffset,
                                   int64_t *limbs,
                                   uint32_t limbCount,
                                   HpShark::TestParams::VerboseMode verboseMode)
{
    assert(coefficientCount <= static_cast<uint32_t>(plan.N));
    const uint64_t halfPrime = (HpShark::NTT::MagicPrime - 1ull) >> 1;
    for (uint32_t j = 0; j < limbCount; ++j) {
        const uint64_t firstBit = j >= 3 ? static_cast<uint64_t>(j - 3) * 32ull : 0ull;
        const uint64_t lastBit = (static_cast<uint64_t>(j) + 1ull) * 32ull - 1ull;
        const uint64_t firstCoefficient =
            firstBit > productBitOffset ? (firstBit - productBitOffset) / plan.b : 0ull;
        const uint64_t lastCoefficient =
            lastBit >= productBitOffset ? (lastBit - productBitOffset) / plan.b : 0ull;
        int64_t total = 0;

        if (firstBit >= productBitOffset || productBitOffset <= lastBit) {
            for (uint64_t i = firstCoefficient; i <= lastCoefficient && i < coefficientCount; ++i) {
                const uint64_t residue =
                    HpShark::NTT::MontgomeryMul(debugCombo, normalResidues[i], roots.Ninv);
                if (residue == 0)
                    continue;

                const bool negative = residue > halfPrime;
                const uint64_t magnitude = negative ? HpShark::NTT::MagicPrime - residue : residue;
                const uint64_t shiftedBits = productBitOffset + i * static_cast<uint64_t>(plan.b);
                const uint32_t q = static_cast<uint32_t>(shiftedBits >> 5);
                if (q > j || j - q > 3)
                    continue;

                const uint32_t bitShift = static_cast<uint32_t>(shiftedBits & 31ull);
                const uint64_t low = bitShift == 0 ? magnitude : magnitude << bitShift;
                const uint64_t high = bitShift == 0 ? 0ull : magnitude >> (64u - bitShift);
                uint32_t contribution = 0u;
                switch (j - q) {
                    case 0:
                        contribution = static_cast<uint32_t>(low);
                        break;
                    case 1:
                        contribution = static_cast<uint32_t>(low >> 32);
                        break;
                    case 2:
                        contribution = static_cast<uint32_t>(high);
                        break;
                    case 3:
                        contribution = static_cast<uint32_t>(high >> 32);
                        break;
                }
                total +=
                    negative ? -static_cast<int64_t>(contribution) : static_cast<int64_t>(contribution);
            }
        }
        total += SignedLinearLimbContribution(linearValue, linearInputBitOffset, linearBitOffset, j);
        limbs[j] = total;
    }
    PrintArray("aligned signed limbs", limbs, limbCount, verboseMode);
}

template <class SharkFloatParams>
static void
GatherLinearToSignedLimbs(const HpSharkFloat<SharkFloatParams> *linearValue,
                          uint32_t linearInputBitOffset,
                          int64_t *limbs,
                          uint32_t limbCount)
{
    for (uint32_t j = 0; j < limbCount; ++j)
        limbs[j] = SignedLinearLimbContribution(linearValue, linearInputBitOffset, 0, j);
}

template <class SharkFloatParams>
static void
InverseSpectrumToSignedLimbs(DebugHostCombo<SharkFloatParams> &debugCombo,
                             const HpShark::NTT::Plan &plan,
                             HpShark::NTT::RootTables &roots,
                             uint64_t *spectrum,
                             uint32_t coefficientCount,
                             int64_t *limbs,
                             uint32_t limbCount,
                             DebugStatePurpose residuesPurpose,
                             DebugStatePurpose limbsPurpose,
                             HpShark::TestParams::VerboseMode verboseMode)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    assert(activeN <= MaxFusedN);
    PrintArray("inverse input bit-reversed spectrum", spectrum, activeN, verboseMode);
    NTTRadix2<SharkFloatParams, true>(debugCombo,
                                      spectrum,
                                      static_cast<uint32_t>(plan.N),
                                      static_cast<uint32_t>(plan.stages),
                                      roots,
                                      verboseMode);

    for (uint32_t i = 0; i < activeN; ++i) {
        spectrum[i] = HpShark::NTT::MontgomeryMul(debugCombo, spectrum[i], roots.Ninv);
        if (IsDebugTraceEnabled(verboseMode)) {
            std::cout << "  inverse normalize index=" << i;
            PrintHexValue("normalResidue", spectrum[i], verboseMode);
            std::cout << '\n';
        }
    }

    PrintArray("inverse normal residues", spectrum, activeN, verboseMode);
    StoreReferenceDebugState(debugCombo, residuesPurpose, spectrum, activeN);

    UnpackResiduesToSignedLimbs<SharkFloatParams>(
        spectrum, plan, coefficientCount, limbs, limbCount, verboseMode);
    StoreReferenceDebugState(
        debugCombo, limbsPurpose, reinterpret_cast<const uint64_t *>(limbs), limbCount);
}

template <class SharkFloatParams>
static void
InverseAlignedSpectrumToSignedLimbs(DebugHostCombo<SharkFloatParams> &debugCombo,
                                    const HpShark::NTT::Plan &plan,
                                    HpShark::NTT::RootTables &roots,
                                    uint64_t *spectrum,
                                    uint32_t coefficientCount,
                                    uint64_t productBitOffset,
                                    const HpSharkFloat<SharkFloatParams> *linearValue,
                                    uint32_t linearInputBitOffset,
                                    uint64_t linearBitOffset,
                                    int64_t *limbs,
                                    uint32_t limbCount,
                                    DebugStatePurpose residuesPurpose,
                                    DebugStatePurpose limbsPurpose,
                                    HpShark::TestParams::VerboseMode verboseMode)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    assert(activeN <= MaxFusedN);
    NTTRadix2<SharkFloatParams, true>(
        debugCombo, spectrum, activeN, static_cast<uint32_t>(plan.stages), roots, verboseMode);

    if (residuesPurpose != DebugStatePurpose::Invalid)
        StoreReferenceDebugState(debugCombo, residuesPurpose, spectrum, activeN);
    UnpackAlignedResiduesToSignedLimbs(debugCombo,
                                       spectrum,
                                       plan,
                                       roots,
                                       coefficientCount,
                                       productBitOffset,
                                       linearValue,
                                       linearInputBitOffset,
                                       linearBitOffset,
                                       limbs,
                                       limbCount,
                                       verboseMode);
    StoreReferenceDebugState(
        debugCombo, limbsPurpose, reinterpret_cast<const uint64_t *>(limbs), limbCount);
}

template <class SharkFloatParams>
static void
PropagateSignedLimbsToMagnitude(const int64_t *limbs,
                                uint32_t limbCount,
                                uint32_t *digits,
                                uint32_t *magnitude,
                                uint32_t magnitudeCapacity,
                                uint32_t &digitLength,
                                uint32_t &magnitudeLength,
                                bool &negative,
                                HpShark::TestParams::VerboseMode verboseMode)
{
    constexpr int64_t Base = 1ll << 32;
    assert(magnitudeCapacity >= limbCount + 2);
    digitLength = 0;

    const auto appendDigit = [&](uint32_t digit) {
        assert(digitLength < magnitudeCapacity);
        digits[digitLength++] = digit;
    };

    const auto appendMagnitude = [&](uint32_t digit) {
        assert(magnitudeLength < magnitudeCapacity);
        magnitude[magnitudeLength++] = digit;
    };

    magnitudeLength = 0;
    PrintArray("propagate input limbs", limbs, limbCount, verboseMode);

    int64_t carry = 0;
    for (uint32_t i = 0; i < limbCount; ++i) {
        const int64_t limb = limbs[i];
        const int64_t sum = limb + carry;
        const auto low = static_cast<uint32_t>(static_cast<uint64_t>(sum) & 0xffffffffull);
        appendDigit(low);
        carry = (sum - static_cast<int64_t>(low)) / Base;
        if (IsDebugTraceEnabled(verboseMode)) {
            std::cout << "  carry propagation index=" << i;
            PrintHexValue("limb", limb, verboseMode);
            PrintHexValue("sum", sum, verboseMode);
            PrintHexValue("low", low, verboseMode);
            PrintHexValue("carry", carry, verboseMode);
            std::cout << '\n';
        }
    }

    while (carry != 0 && carry != -1) {
        const int64_t sum = carry;
        const auto low = static_cast<uint32_t>(static_cast<uint64_t>(sum) & 0xffffffffull);
        appendDigit(low);
        carry = (sum - static_cast<int64_t>(low)) / Base;
        if (IsDebugTraceEnabled(verboseMode)) {
            std::cout << "  carry extension";
            PrintHexValue("sum", sum, verboseMode);
            PrintHexValue("low", low, verboseMode);
            PrintHexValue("carry", carry, verboseMode);
            std::cout << '\n';
        }
    }

    negative = (carry < 0);
    if (!negative) {
        uint32_t nonzeroDigitLength = digitLength;
        while (nonzeroDigitLength > 0 && digits[nonzeroDigitLength - 1] == 0)
            --nonzeroDigitLength;
        for (uint32_t i = 0; i < nonzeroDigitLength; ++i) {
            appendMagnitude(digits[i]);
        }
        PrintArray("propagated magnitude", magnitude, magnitudeLength, verboseMode);
        return;
    }

    uint64_t addOne = 1;
    for (uint32_t i = 0; i < digitLength; ++i) {
        const uint64_t sum = static_cast<uint64_t>(static_cast<uint32_t>(~digits[i])) + addOne;
        appendMagnitude(static_cast<uint32_t>(sum & 0xffffffffu));
        addOne = sum >> 32;
    }
    if (addOne)
        appendMagnitude(static_cast<uint32_t>(addOne));

    while (magnitudeLength > 0 && magnitude[magnitudeLength - 1] == 0)
        --magnitudeLength;

    if (magnitudeLength == 0)
        negative = false;
    PrintArray("propagated magnitude", magnitude, magnitudeLength, verboseMode);
}

template <class SharkFloatParams>
static void
NormalizeMagnitudeToHpFloat(const uint32_t *magnitude,
                            uint32_t magnitudeLength,
                            int32_t commonExp,
                            bool negative,
                            HpSharkFloat<SharkFloatParams> *out,
                            HpShark::TestParams::VerboseMode verboseMode)
{
    constexpr int actualDigits = SharkFloatParams::GlobalNumUint32;

    PrintArray("normalize magnitude", magnitude, magnitudeLength, verboseMode);
    if (magnitudeLength == 0) {
        if (IsDebugTraceEnabled(verboseMode))
            std::cout << "  normalize zero magnitude\n";
        SetZero(out);
        PrintHpValue("normalized output", *out, verboseMode);
        return;
    }

    const int msd = static_cast<int>(magnitudeLength) - 1;
    const int clz = CountLeadingZeros(magnitude[msd]);
    const int currentBit = msd * 32 + (31 - clz);
    const int desiredBit = (actualDigits - 1) * 32 + 31;
    const int shiftNeeded = currentBit - desiredBit;
    if (IsDebugTraceEnabled(verboseMode)) {
        std::cout << "  normalization msd=" << msd << " clz=" << clz << " currentBit=" << currentBit
                  << " desiredBit=" << desiredBit << " shiftNeeded=" << shiftNeeded
                  << " commonExp=" << commonExp << " negative=" << negative << '\n';
    }

    if (shiftNeeded > 0) {
        MultiWordShift<ShiftDir::Right>(
            magnitude, static_cast<int>(magnitudeLength), shiftNeeded, out->Digits, actualDigits);
        out->Exponent = commonExp + shiftNeeded;
    } else if (shiftNeeded < 0) {
        const int leftShift = -shiftNeeded;
        MultiWordShift<ShiftDir::Left>(
            magnitude, static_cast<int>(magnitudeLength), leftShift, out->Digits, actualDigits);
        out->Exponent = commonExp - leftShift;
    } else {
        MultiWordShift<ShiftDir::Left>(
            magnitude, static_cast<int>(magnitudeLength), 0, out->Digits, actualDigits);
        out->Exponent = commonExp;
    }

    out->SetNegative(negative);
    PrintHpValue("normalized output", *out, verboseMode);
}

template <class SharkFloatParams>
static void
FinalizeSignedStream(const FinalizationStream<SharkFloatParams> &stream,
                     uint32_t *digits,
                     uint32_t *magnitude,
                     uint32_t magnitudeCapacity,
                     DebugHostCombo<SharkFloatParams> &debugCombo,
                     DebugStatePurpose digitsPurpose,
                     DebugStatePurpose magnitudePurpose,
                     HpShark::TestParams::VerboseMode verboseMode)
{
    if (IsDebugTraceEnabled(verboseMode))
        std::cout << "  FinalizeSignedStream commonExp=" << stream.CommonExp << '\n';
    PrintArray("finalization limbs", stream.Limbs, stream.LimbCount, verboseMode);
    uint32_t digitLength = 0;
    uint32_t magnitudeLength = 0;
    bool negative = false;
    PropagateSignedLimbsToMagnitude<SharkFloatParams>(stream.Limbs,
                                                      stream.LimbCount,
                                                      digits,
                                                      magnitude,
                                                      magnitudeCapacity,
                                                      digitLength,
                                                      magnitudeLength,
                                                      negative,
                                                      verboseMode);
    StoreReferenceDebugState(debugCombo, digitsPurpose, digits, digitLength);
    StoreReferenceDebugState(debugCombo, magnitudePurpose, magnitude, magnitudeLength);
    NormalizeMagnitudeToHpFloat<SharkFloatParams>(
        magnitude, magnitudeLength, stream.CommonExp, negative, stream.Out, verboseMode);
}

template <class SharkFloatParams>
static void
PrepareNormalSpectra(DebugHostCombo<SharkFloatParams> &debugHostCombo,
                     const HpShark::NTT::Plan &plan,
                     HpShark::NTT::RootTables &roots,
                     const HpSharkFloat<SharkFloatParams> &zReal,
                     const HpSharkFloat<SharkFloatParams> &zImag,
                     uint32_t inputBitOffset,
                     FusedWorkspace &workspace,
                     HpShark::TestParams::VerboseMode verboseMode)
{
    PackForward(debugHostCombo,
                zReal,
                plan,
                roots,
                workspace.ZReal,
                MaxFusedN,
                inputBitOffset,
                DebugStatePurpose::Z0XX,
                DebugStatePurpose::Z2XX,
                verboseMode);
    PackForward(debugHostCombo,
                zImag,
                plan,
                roots,
                workspace.ZImag,
                MaxFusedN,
                inputBitOffset,
                DebugStatePurpose::Z0YY,
                DebugStatePurpose::Z2YY,
                verboseMode);
}

template <class SharkFloatParams>
static void
PrepareDerivativeSpectra(DebugHostCombo<SharkFloatParams> &debugHostCombo,
                         const HpShark::NTT::Plan &plan,
                         HpShark::NTT::RootTables &roots,
                         const HpSharkFloat<SharkFloatParams> &dzdcReal,
                         const HpSharkFloat<SharkFloatParams> &dzdcImag,
                         uint32_t inputBitOffset,
                         FusedWorkspace &workspace,
                         HpShark::TestParams::VerboseMode verboseMode)
{
    PackForward(debugHostCombo,
                dzdcReal,
                plan,
                roots,
                workspace.DzdcReal,
                MaxFusedN,
                inputBitOffset,
                DebugStatePurpose::Z0W1,
                DebugStatePurpose::Z2W1,
                verboseMode);
    PackForward(debugHostCombo,
                dzdcImag,
                plan,
                roots,
                workspace.DzdcImag,
                MaxFusedN,
                inputBitOffset,
                DebugStatePurpose::Z0W2,
                DebugStatePurpose::Z2W2,
                verboseMode);
}

template <class SharkFloatParams, class... Terms>
static uint64_t
RequiredCoefficientsForStream(int32_t commonExp,
                              const HpShark::NTT::Plan &plan,
                              const FusedTerm<SharkFloatParams> &first,
                              const Terms &...terms)
{
    assert(plan.b > 0 && plan.L > 0);
    uint64_t requiredCoefficients = 0;
    const auto includeTerm = [&](const FusedTerm<SharkFloatParams> &term) {
        if (term.IsZero)
            return;
        const int64_t signedShift = static_cast<int64_t>(term.Exponent) - commonExp;
        assert(signedShift >= 0);
        // The active aligned path below derives support from each packed operand's last coefficient,
        // including the possible high digit introduced by a residual bit shift.
        const uint64_t coefficientShift =
            static_cast<uint64_t>(signedShift) / static_cast<uint64_t>(plan.b);
        const uint64_t inputCoefficients = static_cast<uint64_t>(plan.L);
        const uint64_t termCoefficients =
            term.Kind == TermKind::Product ? 2ull * inputCoefficients - 1ull : inputCoefficients;
        requiredCoefficients = std::max(requiredCoefficients, coefficientShift + termCoefficients);
    };
    includeTerm(first);
    (includeTerm(terms), ...);
    return requiredCoefficients;
}

template <class SharkFloatParams>
static void
FusedReferenceOrbitStep(const HpSharkFloat<SharkFloatParams> &zReal,
                        const HpSharkFloat<SharkFloatParams> &zImag,
                        const HpSharkFloat<SharkFloatParams> *dzdcReal,
                        const HpSharkFloat<SharkFloatParams> *dzdcImag,
                        const HpSharkFloat<SharkFloatParams> &cReal,
                        const HpSharkFloat<SharkFloatParams> &cImag,
                        const HpSharkFloat<SharkFloatParams> *one,
                        HpSharkFloat<SharkFloatParams> *outReal,
                        HpSharkFloat<SharkFloatParams> *outImag,
                        HpSharkFloat<SharkFloatParams> *outDzdcReal,
                        HpSharkFloat<SharkFloatParams> *outDzdcImag,
                        uint64_t iteration,
                        uint32_t &previousActiveN,
                        uint32_t actualPrecisionLimbs,
                        FusedWorkspace &workspace,
                        DebugHostCombo<SharkFloatParams> &debugHostCombo,
                        HpShark::TestParams::VerboseMode verboseMode)
{
    constexpr uint32_t storagePrecisionLimbs = SharkFloatParams::GlobalNumUint32;
    assert(actualPrecisionLimbs > storagePrecisionLimbs / 2u);
    assert(actualPrecisionLimbs <= storagePrecisionLimbs);
    const uint32_t ignoredPrecisionBits = (storagePrecisionLimbs - actualPrecisionLimbs) * 32u;
    const HpShark::NTT::Plan basePlan = HpShark::NTT::BuildPlan(static_cast<int>(actualPrecisionLimbs));
    assert(basePlan.ok);
    assert(basePlan.b > 0);
    const uint32_t bitsPerCoefficient = static_cast<uint32_t>(basePlan.b);

    int32_t stateCommonExponent = 0;
    const bool stateBothZero = ResolveAlignedValueExponent(stateCommonExponent, zReal, zImag);
    const bool stateRealZero = IsZero(zReal);
    const bool stateImagZero = IsZero(zImag);
    const int64_t stateProductExponent64 = static_cast<int64_t>(stateCommonExponent) * 2ll +
                                           2ll * static_cast<int64_t>(ignoredPrecisionBits);
    assert(stateProductExponent64 >= INT32_MIN && stateProductExponent64 <= INT32_MAX);
    const int32_t stateProductExponent = static_cast<int32_t>(stateProductExponent64);
    const FusedTerm<SharkFloatParams> realProductTerm = MakeAlignedProductTerm<SharkFloatParams>(
        stateBothZero, stateProductExponent, SpectrumId::ZReal, SpectrumId::ZImag);
    const FusedTerm<SharkFloatParams> imagProductTerm = MakeAlignedProductTerm<SharkFloatParams>(
        stateRealZero || stateImagZero, stateProductExponent, SpectrumId::ZReal, SpectrumId::ZImag);
    const FusedTerm<SharkFloatParams> realConstantTerm =
        MakeLinearTerm(cReal, SpectrumId::CReal, false, ignoredPrecisionBits);
    const FusedTerm<SharkFloatParams> imagConstantTerm =
        MakeLinearTerm(cImag, SpectrumId::CImag, false, ignoredPrecisionBits);

    int32_t realExponent = 0;
    int32_t imagExponent = 0;
    ResolveCommonExponent(realExponent, realProductTerm, realConstantTerm);
    ResolveCommonExponent(imagExponent, imagProductTerm, imagConstantTerm);

    int32_t derivativeCommonExponent = 0;
    int32_t derivativeProductExponent = 0;
    int32_t dzdcRealExponent = 0;
    int32_t dzdcImagExponent = 0;
    bool derivativeBothZero = true;
    bool derivativeRealZero = true;
    bool derivativeImagZero = true;
    FusedTerm<SharkFloatParams> dzdcP1Term =
        MakeAlignedProductTerm<SharkFloatParams>(true, 0, SpectrumId::ZReal, SpectrumId::DzdcReal);
    FusedTerm<SharkFloatParams> dzdcP2Term =
        MakeAlignedProductTerm<SharkFloatParams>(true, 0, SpectrumId::ZImag, SpectrumId::DzdcImag);
    FusedTerm<SharkFloatParams> dzdcP3Term =
        MakeAlignedProductTerm<SharkFloatParams>(true, 0, SpectrumId::ZReal, SpectrumId::DzdcReal);
    FusedTerm<SharkFloatParams> dzdcOneTerm{};
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        assert(dzdcReal != nullptr);
        assert(dzdcImag != nullptr);
        assert(one != nullptr);
        derivativeBothZero = ResolveAlignedValueExponent(derivativeCommonExponent, *dzdcReal, *dzdcImag);
        derivativeRealZero = IsZero(*dzdcReal);
        derivativeImagZero = IsZero(*dzdcImag);
        const int64_t derivativeProductExponent64 = static_cast<int64_t>(stateCommonExponent) +
                                                    static_cast<int64_t>(derivativeCommonExponent) +
                                                    2ll * static_cast<int64_t>(ignoredPrecisionBits);
        assert(derivativeProductExponent64 >= INT32_MIN && derivativeProductExponent64 <= INT32_MAX);
        derivativeProductExponent = static_cast<int32_t>(derivativeProductExponent64);
        dzdcP1Term = MakeAlignedProductTerm<SharkFloatParams>(stateRealZero || derivativeRealZero,
                                                              derivativeProductExponent,
                                                              SpectrumId::ZReal,
                                                              SpectrumId::DzdcReal);
        dzdcP2Term = MakeAlignedProductTerm<SharkFloatParams>(stateImagZero || derivativeImagZero,
                                                              derivativeProductExponent,
                                                              SpectrumId::ZImag,
                                                              SpectrumId::DzdcImag);
        dzdcP3Term = MakeAlignedProductTerm<SharkFloatParams>(stateBothZero || derivativeBothZero,
                                                              derivativeProductExponent,
                                                              SpectrumId::ZReal,
                                                              SpectrumId::DzdcReal);
        dzdcOneTerm = MakeLinearTerm(*one, SpectrumId::One, false, ignoredPrecisionBits);
        ResolveCommonExponent(dzdcRealExponent, dzdcP1Term, dzdcP2Term, dzdcP3Term, dzdcOneTerm);
        ResolveCommonExponent(dzdcImagExponent, dzdcP1Term, dzdcP2Term, dzdcP3Term);
    }

    const uint64_t stateRealShiftBits =
        stateRealZero ? 0ull : static_cast<uint64_t>(zReal.Exponent - stateCommonExponent);
    const uint64_t stateImagShiftBits =
        stateImagZero ? 0ull : static_cast<uint64_t>(zImag.Exponent - stateCommonExponent);
    const uint64_t stateRealCoefficientShift =
        AlignedCoefficientShift(zReal.Exponent, stateCommonExponent, bitsPerCoefficient);
    const uint64_t stateImagCoefficientShift =
        AlignedCoefficientShift(zImag.Exponent, stateCommonExponent, bitsPerCoefficient);
    const uint64_t stateRealResidualBitShift = stateRealShiftBits % bitsPerCoefficient;
    const uint64_t stateImagResidualBitShift = stateImagShiftBits % bitsPerCoefficient;
    const uint64_t stateRealInputCoefficients =
        static_cast<uint64_t>(basePlan.L) + (stateRealResidualBitShift != 0ull ? 1ull : 0ull);
    const uint64_t stateImagInputCoefficients =
        static_cast<uint64_t>(basePlan.L) + (stateImagResidualBitShift != 0ull ? 1ull : 0ull);
    const uint64_t stateRealLastCoefficient =
        stateRealCoefficientShift + stateRealInputCoefficients - 1ull;
    const uint64_t stateImagLastCoefficient =
        stateImagCoefficientShift + stateImagInputCoefficients - 1ull;
    const uint64_t stateMaxLastCoefficient =
        std::max(stateRealLastCoefficient, stateImagLastCoefficient);
    const uint64_t realRequiredCoefficients =
        stateBothZero ? 0ull : 2ull * stateMaxLastCoefficient + 1ull;
    const uint64_t imagRequiredCoefficients =
        (stateRealZero || stateImagZero) ? 0ull
                                         : stateRealLastCoefficient + stateImagLastCoefficient + 1ull;
    uint64_t requiredCoefficients = std::max(realRequiredCoefficients, imagRequiredCoefficients);

    uint64_t derivativeRealShiftBits = 0;
    uint64_t derivativeImagShiftBits = 0;
    uint64_t derivativeRealCoefficientShift = 0;
    uint64_t derivativeImagCoefficientShift = 0;
    uint64_t derivativeRealResidualBitShift = 0;
    uint64_t derivativeImagResidualBitShift = 0;
    uint64_t derivativeRealInputCoefficients = 0;
    uint64_t derivativeImagInputCoefficients = 0;
    uint64_t derivativeRealLastCoefficient = 0;
    uint64_t derivativeImagLastCoefficient = 0;
    uint64_t derivativeMaxLastCoefficient = 0;
    uint64_t derivativeP1RequiredCoefficients = 0;
    uint64_t derivativeP2RequiredCoefficients = 0;
    uint64_t derivativeP3RequiredCoefficients = 0;
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        derivativeRealShiftBits =
            derivativeRealZero ? 0ull
                               : static_cast<uint64_t>(dzdcReal->Exponent - derivativeCommonExponent);
        derivativeImagShiftBits =
            derivativeImagZero ? 0ull
                               : static_cast<uint64_t>(dzdcImag->Exponent - derivativeCommonExponent);
        derivativeRealCoefficientShift =
            AlignedCoefficientShift(dzdcReal->Exponent, derivativeCommonExponent, bitsPerCoefficient);
        derivativeImagCoefficientShift =
            AlignedCoefficientShift(dzdcImag->Exponent, derivativeCommonExponent, bitsPerCoefficient);
        derivativeRealResidualBitShift = derivativeRealShiftBits % bitsPerCoefficient;
        derivativeImagResidualBitShift = derivativeImagShiftBits % bitsPerCoefficient;
        derivativeRealInputCoefficients =
            static_cast<uint64_t>(basePlan.L) + (derivativeRealResidualBitShift != 0ull ? 1ull : 0ull);
        derivativeImagInputCoefficients =
            static_cast<uint64_t>(basePlan.L) + (derivativeImagResidualBitShift != 0ull ? 1ull : 0ull);
        derivativeRealLastCoefficient =
            derivativeRealCoefficientShift + derivativeRealInputCoefficients - 1ull;
        derivativeImagLastCoefficient =
            derivativeImagCoefficientShift + derivativeImagInputCoefficients - 1ull;
        derivativeMaxLastCoefficient =
            std::max(derivativeRealLastCoefficient, derivativeImagLastCoefficient);
        derivativeP1RequiredCoefficients =
            dzdcP1Term.IsZero ? 0ull : stateRealLastCoefficient + derivativeRealLastCoefficient + 1ull;
        derivativeP2RequiredCoefficients =
            dzdcP2Term.IsZero ? 0ull : stateImagLastCoefficient + derivativeImagLastCoefficient + 1ull;
        derivativeP3RequiredCoefficients =
            dzdcP3Term.IsZero ? 0ull : stateMaxLastCoefficient + derivativeMaxLastCoefficient + 1ull;
        requiredCoefficients = std::max(requiredCoefficients, derivativeP1RequiredCoefficients);
        requiredCoefficients = std::max(requiredCoefficients, derivativeP2RequiredCoefficients);
        requiredCoefficients = std::max(requiredCoefficients, derivativeP3RequiredCoefficients);
    }

    const bool hasLinearTerm = !realConstantTerm.IsZero || !imagConstantTerm.IsZero ||
                               (SharkFloatParams::EnableFeatureFinder && !dzdcOneTerm.IsZero);
    if (requiredCoefficients == 0) {
        if (!hasLinearTerm) {
            SetZero(outReal);
            SetZero(outImag);
            if constexpr (SharkFloatParams::EnableFeatureFinder) {
                SetZero(outDzdcReal);
                SetZero(outDzdcImag);
            }
        } else {
            const uint32_t limbCount = LinearLimbCount<SharkFloatParams>();
            GatherLinearToSignedLimbs(realConstantTerm.IsZero ? nullptr : &cReal,
                                      ignoredPrecisionBits,
                                      workspace.RealLimbs,
                                      limbCount);
            GatherLinearToSignedLimbs(imagConstantTerm.IsZero ? nullptr : &cImag,
                                      ignoredPrecisionBits,
                                      workspace.ImagLimbs,
                                      limbCount);
            if constexpr (SharkFloatParams::EnableFeatureFinder) {
                GatherLinearToSignedLimbs(dzdcOneTerm.IsZero ? nullptr : one,
                                          ignoredPrecisionBits,
                                          workspace.DzdcRealLimbs,
                                          limbCount);
                GatherLinearToSignedLimbs<SharkFloatParams>(
                    nullptr, ignoredPrecisionBits, workspace.DzdcImagLimbs, limbCount);
            }
            FinalizeSignedStream({workspace.RealLimbs, limbCount, realExponent, outReal},
                                 workspace.MagnitudeDigits,
                                 workspace.Magnitude,
                                 workspace.ActiveMaxFusedLimbs,
                                 debugHostCombo,
                                 DebugStatePurpose::SignedCarry1,
                                 DebugStatePurpose::FinalAdd1,
                                 verboseMode);
            FinalizeSignedStream({workspace.ImagLimbs, limbCount, imagExponent, outImag},
                                 workspace.MagnitudeDigits,
                                 workspace.Magnitude,
                                 workspace.ActiveMaxFusedLimbs,
                                 debugHostCombo,
                                 DebugStatePurpose::SignedCarry2,
                                 DebugStatePurpose::FinalAdd2,
                                 verboseMode);
            if constexpr (SharkFloatParams::EnableFeatureFinder) {
                FinalizeSignedStream({workspace.DzdcRealLimbs, limbCount, dzdcRealExponent, outDzdcReal},
                                     workspace.MagnitudeDigits,
                                     workspace.Magnitude,
                                     workspace.ActiveMaxFusedLimbs,
                                     debugHostCombo,
                                     DebugStatePurpose::SignedCarryDzdc1,
                                     DebugStatePurpose::FinalAddDzdc1,
                                     verboseMode);
                FinalizeSignedStream({workspace.DzdcImagLimbs, limbCount, dzdcImagExponent, outDzdcImag},
                                     workspace.MagnitudeDigits,
                                     workspace.Magnitude,
                                     workspace.ActiveMaxFusedLimbs,
                                     debugHostCombo,
                                     DebugStatePurpose::SignedCarryDzdc2,
                                     DebugStatePurpose::FinalAddDzdc2,
                                     verboseMode);
            }
        }
        StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_Add1, *outReal);
        StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_Add2, *outImag);
        if constexpr (SharkFloatParams::EnableFeatureFinder) {
            StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_AddDzdc1, *outDzdcReal);
            StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_AddDzdc2, *outDzdcImag);
        }
        return;
    }

    const uint64_t requiredN = CeilPowerOfTwo(requiredCoefficients);
    if (requiredN > workspace.ActiveMaxFusedN) {
        std::cerr << "Reference fused workspace exceeded: requestedCoefficients=" << requiredCoefficients
                  << " requiredN=" << requiredN << " capacity=" << workspace.ActiveMaxFusedN << '\n';
        throw FractalShark::FractalSharkSeriousException(
            "Reference transform exceeds prepared workspace");
    }
    using Cache = FusedPlanCacheTraits<SharkFloatParams>;
    const uint32_t activeN = requiredN < workspace.ActiveMinFusedN ? workspace.ActiveMinFusedN
                                                                   : static_cast<uint32_t>(requiredN);
    assert(activeN >= workspace.ActiveMinFusedN);
    assert(requiredCoefficients <= activeN);
    assert(activeN <= workspace.ActiveMaxFusedN);
    assert(activeN >= 2u);
    assert((HpShark::NTT::PHI % activeN) == 0ull);
    const uint32_t planSlot = CountTrailingZeros(activeN) - Cache::MinFusedStages;
    assert(planSlot < Cache::EntryCount);
    if (activeN != previousActiveN) {
        if (IsDebugTraceEnabled(verboseMode))
            std::cout << "Reference plan changed: iteration=" << iteration
                      << " previousN=" << previousActiveN << " activeN=" << activeN
                      << " planSlot=" << planSlot << '\n';
        previousActiveN = activeN;
    }

    HpShark::NTT::Plan plan = workspace.Plans[planSlot];
    plan.n32 = basePlan.n32;
    plan.L = basePlan.L;
    HpShark::NTT::RootTables &roots = workspace.PlanRoots[planSlot];
    const uint64_t realProductBitOffset =
        realProductTerm.IsZero ? 0ull : static_cast<uint64_t>(realProductTerm.Exponent - realExponent);
    const uint64_t imagProductBitOffset =
        imagProductTerm.IsZero ? 0ull : static_cast<uint64_t>(imagProductTerm.Exponent - imagExponent);
    const uint64_t derivativeProductBitOffset =
        (dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero)
            ? 0ull
            : static_cast<uint64_t>(derivativeProductExponent - dzdcRealExponent);
    const uint64_t realLinearBitOffset =
        realConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(realConstantTerm.Exponent - realExponent);
    const uint64_t imagLinearBitOffset =
        imagConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(imagConstantTerm.Exponent - imagExponent);
    const uint64_t derivativeLinearBitOffset =
        dzdcOneTerm.IsZero ? 0ull : static_cast<uint64_t>(dzdcOneTerm.Exponent - dzdcRealExponent);
    const uint64_t linearBits =
        static_cast<uint64_t>(storagePrecisionLimbs) * 32ull - ignoredPrecisionBits;

    uint64_t outputBits = realProductBitOffset + realRequiredCoefficients * bitsPerCoefficient;
    outputBits =
        std::max(outputBits, realLinearBitOffset + (realConstantTerm.IsZero ? uint64_t{0} : linearBits));
    outputBits =
        std::max(outputBits, imagProductBitOffset + imagRequiredCoefficients * bitsPerCoefficient);
    outputBits =
        std::max(outputBits, imagLinearBitOffset + (imagConstantTerm.IsZero ? uint64_t{0} : linearBits));
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        const uint64_t derivativeRequiredCoefficients =
            std::max(derivativeP1RequiredCoefficients,
                     std::max(derivativeP2RequiredCoefficients, derivativeP3RequiredCoefficients));
        outputBits =
            std::max(outputBits,
                     derivativeProductBitOffset + derivativeRequiredCoefficients * bitsPerCoefficient);
        outputBits = std::max(
            outputBits, derivativeLinearBitOffset + (dzdcOneTerm.IsZero ? uint64_t{0} : linearBits));
    }
    const uint64_t limbCount64 = (outputBits + 31ull) / 32ull + 2ull;
    if (limbCount64 > workspace.ActiveMaxFusedLimbs)
        throw FractalShark::FractalSharkSeriousException("Reference limb capacity exceeded");
    const uint32_t limbCount = static_cast<uint32_t>(limbCount64);

    const uint32_t zRealResidualBitShift = static_cast<uint32_t>(stateRealResidualBitShift);
    const uint32_t zImagResidualBitShift = static_cast<uint32_t>(stateImagResidualBitShift);
    PackAlignedForward(debugHostCombo,
                       zReal,
                       plan,
                       roots,
                       workspace.ZReal,
                       MaxFusedN,
                       ignoredPrecisionBits,
                       static_cast<uint32_t>(stateRealCoefficientShift),
                       zRealResidualBitShift,
                       zReal.GetNegative(),
                       DebugStatePurpose::Z0XX,
                       DebugStatePurpose::Z2XX,
                       verboseMode);
    PackAlignedForward(debugHostCombo,
                       zImag,
                       plan,
                       roots,
                       workspace.ZImag,
                       MaxFusedN,
                       ignoredPrecisionBits,
                       static_cast<uint32_t>(stateImagCoefficientShift),
                       zImagResidualBitShift,
                       zImag.GetNegative(),
                       DebugStatePurpose::Z0YY,
                       DebugStatePurpose::Z2YY,
                       verboseMode);
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        const uint32_t dzdcRealResidualBitShift = static_cast<uint32_t>(derivativeRealResidualBitShift);
        const uint32_t dzdcImagResidualBitShift = static_cast<uint32_t>(derivativeImagResidualBitShift);
        PackAlignedForward(debugHostCombo,
                           *dzdcReal,
                           plan,
                           roots,
                           workspace.DzdcReal,
                           MaxFusedN,
                           ignoredPrecisionBits,
                           static_cast<uint32_t>(derivativeRealCoefficientShift),
                           dzdcRealResidualBitShift,
                           dzdcReal->GetNegative(),
                           DebugStatePurpose::Z0W1,
                           DebugStatePurpose::Z2W1,
                           verboseMode);
        PackAlignedForward(debugHostCombo,
                           *dzdcImag,
                           plan,
                           roots,
                           workspace.DzdcImag,
                           MaxFusedN,
                           ignoredPrecisionBits,
                           static_cast<uint32_t>(derivativeImagCoefficientShift),
                           dzdcImagResidualBitShift,
                           dzdcImag->GetNegative(),
                           DebugStatePurpose::Z0W2,
                           DebugStatePurpose::Z2W2,
                           verboseMode);
    }

    const uint64_t zeroMont = HpShark::NTT::ToMontgomery(debugHostCombo, 0);
    for (uint32_t i = 0; i < activeN; ++i) {
        uint64_t real = zeroMont;
        uint64_t imag = zeroMont;
        if (!realProductTerm.IsZero) {
            const uint64_t sum = AddP(workspace.ZReal[i], workspace.ZImag[i]);
            const uint64_t difference = SubP(workspace.ZReal[i], workspace.ZImag[i]);
            real = HpShark::NTT::MontgomeryMul(debugHostCombo, sum, difference);
        }
        if (!imagProductTerm.IsZero) {
            const uint64_t product =
                HpShark::NTT::MontgomeryMul(debugHostCombo, workspace.ZReal[i], workspace.ZImag[i]);
            imag = AddP(product, product);
        }
        workspace.RealOutput[i] = real;
        workspace.ImagOutput[i] = imag;

        if constexpr (SharkFloatParams::EnableFeatureFinder) {
            uint64_t derivativeReal = zeroMont;
            uint64_t derivativeImag = zeroMont;
            if (!dzdcP1Term.IsZero || !dzdcP2Term.IsZero || !dzdcP3Term.IsZero) {
                const uint64_t p1 = HpShark::NTT::MontgomeryMul(
                    debugHostCombo, workspace.ZReal[i], workspace.DzdcReal[i]);
                const uint64_t p2 = HpShark::NTT::MontgomeryMul(
                    debugHostCombo, workspace.ZImag[i], workspace.DzdcImag[i]);
                const uint64_t stateSum = AddP(workspace.ZReal[i], workspace.ZImag[i]);
                const uint64_t derivativeSum = AddP(workspace.DzdcReal[i], workspace.DzdcImag[i]);
                const uint64_t p3 = HpShark::NTT::MontgomeryMul(debugHostCombo, stateSum, derivativeSum);
                const uint64_t realDifference = SubP(p1, p2);
                const uint64_t imagDifference = SubP(SubP(p3, p1), p2);
                derivativeReal = AddP(realDifference, realDifference);
                derivativeImag = AddP(imagDifference, imagDifference);
            }
            workspace.DzdcRealOutput[i] = derivativeReal;
            workspace.DzdcImagOutput[i] = derivativeImag;
        }
    }
    StoreReferenceDebugState(debugHostCombo, DebugStatePurpose::Z2_Perm1, workspace.RealOutput, activeN);
    StoreReferenceDebugState(debugHostCombo, DebugStatePurpose::Z2_Perm2, workspace.ImagOutput, activeN);
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        StoreReferenceDebugState(
            debugHostCombo, DebugStatePurpose::Z2_PermW0, workspace.DzdcRealOutput, activeN);
        StoreReferenceDebugState(
            debugHostCombo, DebugStatePurpose::Z2_PermW1, workspace.DzdcImagOutput, activeN);
    }

    const uint32_t realCoefficientCount = realProductTerm.IsZero ? 0u : activeN;
    const uint32_t imagCoefficientCount = imagProductTerm.IsZero ? 0u : activeN;
    InverseAlignedSpectrumToSignedLimbs(debugHostCombo,
                                        plan,
                                        roots,
                                        workspace.RealOutput,
                                        realCoefficientCount,
                                        realProductBitOffset,
                                        realConstantTerm.IsZero ? nullptr : &cReal,
                                        ignoredPrecisionBits,
                                        realLinearBitOffset,
                                        workspace.RealLimbs,
                                        limbCount,
                                        DebugStatePurpose::Invalid,
                                        DebugStatePurpose::UnpackXX,
                                        verboseMode);
    InverseAlignedSpectrumToSignedLimbs(debugHostCombo,
                                        plan,
                                        roots,
                                        workspace.ImagOutput,
                                        imagCoefficientCount,
                                        imagProductBitOffset,
                                        imagConstantTerm.IsZero ? nullptr : &cImag,
                                        ignoredPrecisionBits,
                                        imagLinearBitOffset,
                                        workspace.ImagLimbs,
                                        limbCount,
                                        DebugStatePurpose::Invalid,
                                        DebugStatePurpose::UnpackYY,
                                        verboseMode);
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        const uint32_t derivativeCoefficientCount =
            dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero ? 0u : activeN;
        InverseAlignedSpectrumToSignedLimbs(debugHostCombo,
                                            plan,
                                            roots,
                                            workspace.DzdcRealOutput,
                                            derivativeCoefficientCount,
                                            derivativeProductBitOffset,
                                            dzdcOneTerm.IsZero ? nullptr : one,
                                            ignoredPrecisionBits,
                                            derivativeLinearBitOffset,
                                            workspace.DzdcRealLimbs,
                                            limbCount,
                                            DebugStatePurpose::Invalid,
                                            DebugStatePurpose::UnpackW0,
                                            verboseMode);
        InverseAlignedSpectrumToSignedLimbs<SharkFloatParams>(debugHostCombo,
                                                              plan,
                                                              roots,
                                                              workspace.DzdcImagOutput,
                                                              derivativeCoefficientCount,
                                                              derivativeProductBitOffset,
                                                              nullptr,
                                                              ignoredPrecisionBits,
                                                              0,
                                                              workspace.DzdcImagLimbs,
                                                              limbCount,
                                                              DebugStatePurpose::Invalid,
                                                              DebugStatePurpose::UnpackW1,
                                                              verboseMode);
    }

    FinalizeSignedStream({workspace.RealLimbs, limbCount, realExponent, outReal},
                         workspace.MagnitudeDigits,
                         workspace.Magnitude,
                         workspace.ActiveMaxFusedLimbs,
                         debugHostCombo,
                         DebugStatePurpose::SignedCarry1,
                         DebugStatePurpose::FinalAdd1,
                         verboseMode);
    FinalizeSignedStream({workspace.ImagLimbs, limbCount, imagExponent, outImag},
                         workspace.MagnitudeDigits,
                         workspace.Magnitude,
                         workspace.ActiveMaxFusedLimbs,
                         debugHostCombo,
                         DebugStatePurpose::SignedCarry2,
                         DebugStatePurpose::FinalAdd2,
                         verboseMode);
    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_Add1, *outReal);
    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_Add2, *outImag);
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        FinalizeSignedStream({workspace.DzdcRealLimbs, limbCount, dzdcRealExponent, outDzdcReal},
                             workspace.MagnitudeDigits,
                             workspace.Magnitude,
                             workspace.ActiveMaxFusedLimbs,
                             debugHostCombo,
                             DebugStatePurpose::SignedCarryDzdc1,
                             DebugStatePurpose::FinalAddDzdc1,
                             verboseMode);
        FinalizeSignedStream({workspace.DzdcImagLimbs, limbCount, dzdcImagExponent, outDzdcImag},
                             workspace.MagnitudeDigits,
                             workspace.Magnitude,
                             workspace.ActiveMaxFusedLimbs,
                             debugHostCombo,
                             DebugStatePurpose::SignedCarryDzdc2,
                             DebugStatePurpose::FinalAddDzdc2,
                             verboseMode);
        StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_AddDzdc1, *outDzdcReal);
        StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::Result_AddDzdc2, *outDzdcImag);
    }
}

} // namespace

template <class SharkFloatParams>
static void EvaluateOrbitAndDerivative2Impl(const HpSharkFloat<SharkFloatParams> *cReal,
                                            const HpSharkFloat<SharkFloatParams> *cImag,
                                            uint64_t period,
                                            HpSharkFloat<SharkFloatParams> *outZReal,
                                            HpSharkFloat<SharkFloatParams> *outZImag,
                                            HpSharkFloat<SharkFloatParams> *outDzdcReal,
                                            HpSharkFloat<SharkFloatParams> *outDzdcImag,
                                            typename SharkFloatParams::Float *outD2Real,
                                            typename SharkFloatParams::Float *outD2Imag,
                                            uint32_t actualPrecisionLimbs,
                                            FusedWorkspace &workspace,
                                            DebugHostCombo<SharkFloatParams> &debugHostCombo,
                                            HpShark::TestParams::VerboseMode verboseMode);

template <class SharkFloatParams>
std::unique_ptr<ReferenceOrbitResult<SharkFloatParams>>
ReferenceOrbit2Helper(const HpSharkFloat<SharkFloatParams> *cReal,
                      const HpSharkFloat<SharkFloatParams> *cImag,
                      const typename SharkFloatParams::Float &radiusY,
                      uint64_t maxIters,
                      uint32_t actualPrecisionLimbs,
                      DebugHostCombo<SharkFloatParams> &debugHostCombo,
                      HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *preparedTables,
                      HpShark::TestParams::VerboseMode verboseMode)
{
    if (IsDebugTraceEnabled(verboseMode)) {
        std::cout << "ReferenceOrbit2Helper begin maxIters=" << maxIters
                  << " EnableNewtonRaphson=" << SharkFloatParams::EnableFeatureFinder
                  << " EnablePeriodicity=" << SharkFloatParams::EnablePeriodicity << '\n';
    }
    PrintHpValue("input cReal", *cReal, verboseMode);
    PrintHpValue("input cImag", *cImag, verboseMode);
    PrintHdrValue("radiusY", radiusY, verboseMode);
    auto result = std::make_unique<ReferenceOrbitResult<SharkFloatParams>>();
    result->IterationsExecuted = 0;
    result->PeriodResult = HpShark::PeriodicityResult::Unknown;

    EraseAllDebugStates(debugHostCombo);

    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::ReferenceEntryZReal, *cReal);
    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::ReferenceEntryZImag, *cImag);
    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::ReferenceEntryCReal, *cReal);
    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::ReferenceEntryCImag, *cImag);

    std::unique_ptr<HpShark::NTT::ReferencePreparedTables<SharkFloatParams>> localPreparedTables;
    if (preparedTables == nullptr) {
        localPreparedTables = HpShark::NTT::PrepareHpSharkReferenceTables<SharkFloatParams>(
            HpShark::LaunchParams{0, 0}, *cReal, *cImag, actualPrecisionLimbs);
        preparedTables = localPreparedTables.get();
    }
    LoadPreparedTables(*preparedTables);
    FusedWorkspace workspace = GetGlobalFusedWorkspace<SharkFloatParams>();
    auto &global = GetGlobalFusedWorkspaceStorage<SharkFloatParams>();

    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        HpSharkFloat<SharkFloatParams> *outZReal = global.OutputZReal.get();
        HpSharkFloat<SharkFloatParams> *outZImag = global.OutputZImag.get();
        HpSharkFloat<SharkFloatParams> *outDzdcReal = global.OutputDzdcReal.get();
        HpSharkFloat<SharkFloatParams> *outDzdcImag = global.OutputDzdcImag.get();
        typename SharkFloatParams::Float outD2Real{};
        typename SharkFloatParams::Float outD2Imag{};

        EvaluateOrbitAndDerivative2Impl<SharkFloatParams>(cReal,
                                                          cImag,
                                                          maxIters + 1,
                                                          outZReal,
                                                          outZImag,
                                                          outDzdcReal,
                                                          outDzdcImag,
                                                          &outD2Real,
                                                          &outD2Imag,
                                                          actualPrecisionLimbs,
                                                          workspace,
                                                          debugHostCombo,
                                                          verboseMode);

        result->FinalZReal = *outZReal;
        result->FinalZImag = *outZImag;
        result->IterationsExecuted = maxIters;
        result->PeriodResult = HpShark::PeriodicityResult::Continue;
        PrintHpValue("ReferenceOrbit2 NR final zReal", result->FinalZReal, verboseMode);
        PrintHpValue("ReferenceOrbit2 NR final zImag", result->FinalZImag, verboseMode);
        PrintHpValue("ReferenceOrbit2 NR final dzdcReal", *outDzdcReal, verboseMode);
        PrintHpValue("ReferenceOrbit2 NR final dzdcImag", *outDzdcImag, verboseMode);
        PrintHdrValue("ReferenceOrbit2 NR final d2Real", outD2Real, verboseMode);
        PrintHdrValue("ReferenceOrbit2 NR final d2Imag", outD2Imag, verboseMode);
        StoreReferenceDebugValue(
            debugHostCombo, DebugStatePurpose::ReferenceExitZReal, result->FinalZReal);
        StoreReferenceDebugValue(
            debugHostCombo, DebugStatePurpose::ReferenceExitZImag, result->FinalZImag);
        return result;
    }

    HpSharkFloat<SharkFloatParams> *zReal = global.OrbitZReal.get();
    HpSharkFloat<SharkFloatParams> *zImag = global.OrbitZImag.get();
    HpSharkFloat<SharkFloatParams> *newZReal = global.OrbitNewZReal.get();
    HpSharkFloat<SharkFloatParams> *newZImag = global.OrbitNewZImag.get();
    *zReal = *cReal;
    *zImag = *cImag;

    typename SharkFloatParams::Float dzdcX{1};
    typename SharkFloatParams::Float dzdcY{0};

    const typename SharkFloatParams::Float highTwo{2.0f};
    const typename SharkFloatParams::Float highOne{1.0f};
    const typename SharkFloatParams::Float twoFiftySix{256.0f};

    const typename SharkFloatParams::Float cxCast =
        cReal->template ToHDRFloat<typename SharkFloatParams::SubType>(0);
    const typename SharkFloatParams::Float cyCast =
        cImag->template ToHDRFloat<typename SharkFloatParams::SubType>(0);

    uint32_t previousActiveN = 0;
    for (uint64_t i = 0; i < maxIters; ++i) {
        if (IsDebugTraceEnabled(verboseMode))
            std::cout << "ReferenceOrbit2 iteration " << i << " begin\n";
        PrintHpValue("iteration zReal", *zReal, verboseMode);
        PrintHpValue("iteration zImag", *zImag, verboseMode);
        if constexpr (SharkFloatParams::EnablePeriodicity) {
            typename SharkFloatParams::Float doubleZx =
                zReal->template ToHDRFloat<typename SharkFloatParams::SubType>(0);
            typename SharkFloatParams::Float doubleZy =
                zImag->template ToHDRFloat<typename SharkFloatParams::SubType>(0);

            result->Orbit.push_back({doubleZx, doubleZy});

            HdrReduce(dzdcX);
            auto dzdcXAbs = HdrAbs(dzdcX);

            HdrReduce(dzdcY);
            auto dzdcYAbs = HdrAbs(dzdcY);

            HdrReduce(doubleZx);
            auto zxAbs = HdrAbs(doubleZx);

            HdrReduce(doubleZy);
            auto zyAbs = HdrAbs(doubleZy);

            typename SharkFloatParams::Float n2 = HdrMaxPositiveReduced(zxAbs, zyAbs);

            typename SharkFloatParams::Float r0 = HdrMaxPositiveReduced(dzdcXAbs, dzdcYAbs);
            auto n3 = radiusY * r0 * highTwo;
            HdrReduce(n3);

            PrintHdrValue("periodicity doubleZx", doubleZx, verboseMode);
            PrintHdrValue("periodicity doubleZy", doubleZy, verboseMode);
            PrintHdrValue("periodicity dzdcX", dzdcX, verboseMode);
            PrintHdrValue("periodicity dzdcY", dzdcY, verboseMode);
            PrintHdrValue("periodicity n2", n2, verboseMode);
            PrintHdrValue("periodicity r0", r0, verboseMode);
            PrintHdrValue("periodicity n3", n3, verboseMode);

            if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
                if (IsDebugTraceEnabled(verboseMode))
                    std::cout << "ReferenceOrbit2 periodicity: period found\n";
                result->IterationsExecuted = i + 1;
                result->PeriodResult = HpShark::PeriodicityResult::PeriodFound;
                result->FinalZReal = *zReal;
                result->FinalZImag = *zImag;
                StoreReferenceDebugValue(
                    debugHostCombo, DebugStatePurpose::ReferenceExitZReal, result->FinalZReal);
                StoreReferenceDebugValue(
                    debugHostCombo, DebugStatePurpose::ReferenceExitZImag, result->FinalZImag);
                return result;
            } else {
                auto dzdcXOrig = dzdcX;
                dzdcX = highTwo * (doubleZx * dzdcX - doubleZy * dzdcY) + highOne;
                dzdcY = highTwo * (doubleZx * dzdcY + doubleZy * dzdcXOrig);
                PrintHdrValue("periodicity updated dzdcX", dzdcX, verboseMode);
                PrintHdrValue("periodicity updated dzdcY", dzdcY, verboseMode);
            }

            typename SharkFloatParams::Float tempZX = doubleZx + cxCast;
            typename SharkFloatParams::Float tempZY = doubleZy + cyCast;
            typename SharkFloatParams::Float znSize = tempZX * tempZX + tempZY * tempZY;
            HdrReduce(znSize);
            PrintHdrValue("escape tempZX", tempZX, verboseMode);
            PrintHdrValue("escape tempZY", tempZY, verboseMode);
            PrintHdrValue("escape znSize", znSize, verboseMode);

            if (HdrCompareToBothPositiveReducedGT(znSize, twoFiftySix)) {
                if (IsDebugTraceEnabled(verboseMode))
                    std::cout << "ReferenceOrbit2 periodicity: escaped\n";
                result->IterationsExecuted = i + 1;
                result->PeriodResult = HpShark::PeriodicityResult::Escaped;
                result->FinalZReal = *zReal;
                result->FinalZImag = *zImag;
                StoreReferenceDebugValue(
                    debugHostCombo, DebugStatePurpose::ReferenceExitZReal, result->FinalZReal);
                StoreReferenceDebugValue(
                    debugHostCombo, DebugStatePurpose::ReferenceExitZImag, result->FinalZImag);
                return result;
            }
        } else {
            typename SharkFloatParams::Float doubleZx =
                zReal->template ToHDRFloat<typename SharkFloatParams::SubType>(0);
            typename SharkFloatParams::Float doubleZy =
                zImag->template ToHDRFloat<typename SharkFloatParams::SubType>(0);
            result->Orbit.push_back({doubleZx, doubleZy});
        }

        FusedReferenceOrbitStep<SharkFloatParams>(*zReal,
                                                  *zImag,
                                                  nullptr,
                                                  nullptr,
                                                  *cReal,
                                                  *cImag,
                                                  nullptr,
                                                  newZReal,
                                                  newZImag,
                                                  nullptr,
                                                  nullptr,
                                                  i,
                                                  previousActiveN,
                                                  actualPrecisionLimbs,
                                                  workspace,
                                                  debugHostCombo,
                                                  verboseMode);

        *zReal = *newZReal;
        *zImag = *newZImag;
        PrintHpValue("iteration next zReal", *zReal, verboseMode);
        PrintHpValue("iteration next zImag", *zImag, verboseMode);

        result->IterationsExecuted = i + 1;
        result->PeriodResult = HpShark::PeriodicityResult::Continue;
    }

    result->FinalZReal = *zReal;
    result->FinalZImag = *zImag;
    PrintHpValue("ReferenceOrbit2 final zReal", result->FinalZReal, verboseMode);
    PrintHpValue("ReferenceOrbit2 final zImag", result->FinalZImag, verboseMode);
    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::ReferenceExitZReal, result->FinalZReal);
    StoreReferenceDebugValue(debugHostCombo, DebugStatePurpose::ReferenceExitZImag, result->FinalZImag);
    return result;
}

template <class SharkFloatParams>
static void
EvaluateOrbitAndDerivative2Impl(const HpSharkFloat<SharkFloatParams> *cReal,
                                const HpSharkFloat<SharkFloatParams> *cImag,
                                uint64_t period,
                                HpSharkFloat<SharkFloatParams> *outZReal,
                                HpSharkFloat<SharkFloatParams> *outZImag,
                                HpSharkFloat<SharkFloatParams> *outDzdcReal,
                                HpSharkFloat<SharkFloatParams> *outDzdcImag,
                                typename SharkFloatParams::Float *outD2Real,
                                typename SharkFloatParams::Float *outD2Imag,
                                uint32_t actualPrecisionLimbs,
                                FusedWorkspace &workspace,
                                DebugHostCombo<SharkFloatParams> &debugHostCombo,
                                HpShark::TestParams::VerboseMode verboseMode)
{
    if (IsDebugTraceEnabled(verboseMode))
        std::cout << "EvaluateOrbitAndDerivative2 begin period=" << period << '\n';
    PrintHpValue("derivative input cReal", *cReal, verboseMode);
    PrintHpValue("derivative input cImag", *cImag, verboseMode);
    if constexpr (HpShark::DebugChecksums) {
        debugHostCombo.States.resize(static_cast<int>(DebugStatePurpose::NumPurposes));
    }

    auto &global = GetGlobalFusedWorkspaceStorage<SharkFloatParams>();
    HpSharkFloat<SharkFloatParams> *zReal = global.OrbitZReal.get();
    HpSharkFloat<SharkFloatParams> *zImag = global.OrbitZImag.get();
    HpSharkFloat<SharkFloatParams> *newZReal = global.OrbitNewZReal.get();
    HpSharkFloat<SharkFloatParams> *newZImag = global.OrbitNewZImag.get();
    HpSharkFloat<SharkFloatParams> *dzdcReal = global.OrbitDzdcReal.get();
    HpSharkFloat<SharkFloatParams> *dzdcImag = global.OrbitDzdcImag.get();
    HpSharkFloat<SharkFloatParams> *newDzdcReal = global.OrbitNewDzdcReal.get();
    HpSharkFloat<SharkFloatParams> *newDzdcImag = global.OrbitNewDzdcImag.get();
    HpSharkFloat<SharkFloatParams> *one = global.OrbitOne.get();
    SetZero(zReal);
    SetZero(zImag);
    typename SharkFloatParams::Float localD2Real{};
    typename SharkFloatParams::Float localD2Imag{};

    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        SetZero(dzdcReal);
        SetZero(dzdcImag);
        one->template FromHDRFloat<typename SharkFloatParams::SubType>(
            FractalShark::HDRFloat<typename SharkFloatParams::SubType>{
                typename SharkFloatParams::SubType(1.0)});
        PrintHpValue("derivative one", *one, verboseMode);
    }

    uint32_t previousActiveN = 0;
    for (uint64_t i = 0; i < period; ++i) {
        if (IsDebugTraceEnabled(verboseMode))
            std::cout << "EvaluateOrbitAndDerivative2 iteration " << i << " begin\n";
        PrintHpValue("derivative zReal", *zReal, verboseMode);
        PrintHpValue("derivative zImag", *zImag, verboseMode);
        if constexpr (SharkFloatParams::EnableFeatureFinder) {
            typename SharkFloatParams::Float zr =
                zReal->template ToHDRFloat<typename SharkFloatParams::SubType>(0);
            typename SharkFloatParams::Float zi =
                zImag->template ToHDRFloat<typename SharkFloatParams::SubType>(0);
            typename SharkFloatParams::Float dzr =
                dzdcReal->template ToHDRFloat<typename SharkFloatParams::SubType>(0);
            typename SharkFloatParams::Float dzi =
                dzdcImag->template ToHDRFloat<typename SharkFloatParams::SubType>(0);

            typename SharkFloatParams::Float dz2r = dzr * dzr - dzi * dzi;
            HdrReduce(dz2r);
            typename SharkFloatParams::Float dz2i = typename SharkFloatParams::Float{2.0f} * (dzr * dzi);
            HdrReduce(dz2i);

            typename SharkFloatParams::Float zd2r = zr * localD2Real - zi * localD2Imag;
            HdrReduce(zd2r);
            typename SharkFloatParams::Float zd2i = zr * localD2Imag + zi * localD2Real;
            HdrReduce(zd2i);

            typename SharkFloatParams::Float sumr = dz2r + zd2r;
            HdrReduce(sumr);
            typename SharkFloatParams::Float sumi = dz2i + zd2i;
            HdrReduce(sumi);
            localD2Real = typename SharkFloatParams::Float{2.0f} * sumr;
            localD2Imag = typename SharkFloatParams::Float{2.0f} * sumi;

            PrintHpValue("derivative dzdcReal", *dzdcReal, verboseMode);
            PrintHpValue("derivative dzdcImag", *dzdcImag, verboseMode);
            PrintHdrValue("d2 zr", zr, verboseMode);
            PrintHdrValue("d2 zi", zi, verboseMode);
            PrintHdrValue("d2 dzr", dzr, verboseMode);
            PrintHdrValue("d2 dzi", dzi, verboseMode);
            PrintHdrValue("d2 dz2r", dz2r, verboseMode);
            PrintHdrValue("d2 dz2i", dz2i, verboseMode);
            PrintHdrValue("d2 zd2r", zd2r, verboseMode);
            PrintHdrValue("d2 zd2i", zd2i, verboseMode);
            PrintHdrValue("d2 sumr", sumr, verboseMode);
            PrintHdrValue("d2 sumi", sumi, verboseMode);
            PrintHdrValue("d2 localD2Real", localD2Real, verboseMode);
            PrintHdrValue("d2 localD2Imag", localD2Imag, verboseMode);
        }

        FusedReferenceOrbitStep<SharkFloatParams>(*zReal,
                                                  *zImag,
                                                  dzdcReal,
                                                  dzdcImag,
                                                  *cReal,
                                                  *cImag,
                                                  one,
                                                  newZReal,
                                                  newZImag,
                                                  newDzdcReal,
                                                  newDzdcImag,
                                                  i,
                                                  previousActiveN,
                                                  actualPrecisionLimbs,
                                                  workspace,
                                                  debugHostCombo,
                                                  verboseMode);

        *zReal = *newZReal;
        *zImag = *newZImag;
        if constexpr (SharkFloatParams::EnableFeatureFinder) {
            *dzdcReal = *newDzdcReal;
            *dzdcImag = *newDzdcImag;
            PrintHpValue("derivative next dzdcReal", *dzdcReal, verboseMode);
            PrintHpValue("derivative next dzdcImag", *dzdcImag, verboseMode);
        }
        PrintHpValue("derivative next zReal", *zReal, verboseMode);
        PrintHpValue("derivative next zImag", *zImag, verboseMode);
    }

    *outZReal = *zReal;
    *outZImag = *zImag;
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        *outDzdcReal = *dzdcReal;
        *outDzdcImag = *dzdcImag;
        *outD2Real = localD2Real;
        *outD2Imag = localD2Imag;
        PrintHpValue("derivative final zReal", *outZReal, verboseMode);
        PrintHpValue("derivative final zImag", *outZImag, verboseMode);
        PrintHpValue("derivative final dzdcReal", *outDzdcReal, verboseMode);
        PrintHpValue("derivative final dzdcImag", *outDzdcImag, verboseMode);
        PrintHdrValue("derivative final d2Real", *outD2Real, verboseMode);
        PrintHdrValue("derivative final d2Imag", *outD2Imag, verboseMode);
    } else {
        SetZero(outDzdcReal);
        SetZero(outDzdcImag);
        *outD2Real = {};
        *outD2Imag = {};
    }
}

template <class SharkFloatParams>
void
EvaluateOrbitAndDerivative2(const HpSharkFloat<SharkFloatParams> *cReal,
                            const HpSharkFloat<SharkFloatParams> *cImag,
                            uint64_t period,
                            HpSharkFloat<SharkFloatParams> *outZReal,
                            HpSharkFloat<SharkFloatParams> *outZImag,
                            HpSharkFloat<SharkFloatParams> *outDzdcReal,
                            HpSharkFloat<SharkFloatParams> *outDzdcImag,
                            typename SharkFloatParams::Float *outD2Real,
                            typename SharkFloatParams::Float *outD2Imag,
                            uint32_t actualPrecisionLimbs,
                            DebugHostCombo<SharkFloatParams> &debugHostCombo,
                            HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *preparedTables,
                            HpShark::TestParams::VerboseMode verboseMode)
{
    std::unique_ptr<HpShark::NTT::ReferencePreparedTables<SharkFloatParams>> localPreparedTables;
    if (preparedTables == nullptr) {
        localPreparedTables = HpShark::NTT::PrepareHpSharkReferenceTables<SharkFloatParams>(
            HpShark::LaunchParams{0, 0}, *cReal, *cImag, actualPrecisionLimbs);
        preparedTables = localPreparedTables.get();
    }
    LoadPreparedTables(*preparedTables);
    FusedWorkspace workspace = GetGlobalFusedWorkspace<SharkFloatParams>();
    EvaluateOrbitAndDerivative2Impl<SharkFloatParams>(cReal,
                                                      cImag,
                                                      period,
                                                      outZReal,
                                                      outZImag,
                                                      outDzdcReal,
                                                      outDzdcImag,
                                                      outD2Real,
                                                      outD2Imag,
                                                      actualPrecisionLimbs,
                                                      workspace,
                                                      debugHostCombo,
                                                      verboseMode);
}

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template std::unique_ptr<ReferenceOrbitResult<SharkFloatParams>>                                    \
    ReferenceOrbit2Helper<SharkFloatParams>(const HpSharkFloat<SharkFloatParams> *,                     \
                                            const HpSharkFloat<SharkFloatParams> *,                     \
                                            const typename SharkFloatParams::Float &,                   \
                                            uint64_t,                                                   \
                                            uint32_t,                                                   \
                                            DebugHostCombo<SharkFloatParams> &,                         \
                                            HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *,  \
                                            HpShark::TestParams::VerboseMode);

ExplicitInstantiateAll();
ExplicitlyInstantiate(SharkParamsFeatureFinder1);

ExplicitlyInstantiate(SharkParams1);
ExplicitlyInstantiate(SharkParams2);
ExplicitlyInstantiate(SharkParams3);
ExplicitlyInstantiate(SharkParams4);
ExplicitlyInstantiate(SharkParams5);
ExplicitlyInstantiate(SharkParams6);
ExplicitlyInstantiate(SharkParams8);
ExplicitlyInstantiate(SharkParams10);
ExplicitlyInstantiate(SharkParams11);
ExplicitlyInstantiate(SharkParams12);

#define ExplicitlyInstantiateDerivative(SharkFloatParams)                                               \
    template void EvaluateOrbitAndDerivative2<SharkFloatParams>(                                        \
        const HpSharkFloat<SharkFloatParams> *,                                                         \
        const HpSharkFloat<SharkFloatParams> *,                                                         \
        uint64_t,                                                                                       \
        HpSharkFloat<SharkFloatParams> *,                                                               \
        HpSharkFloat<SharkFloatParams> *,                                                               \
        HpSharkFloat<SharkFloatParams> *,                                                               \
        HpSharkFloat<SharkFloatParams> *,                                                               \
        typename SharkFloatParams::Float *,                                                             \
        typename SharkFloatParams::Float *,                                                             \
        uint32_t,                                                                                       \
        DebugHostCombo<SharkFloatParams> &,                                                             \
        HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *,                                      \
        HpShark::TestParams::VerboseMode);

#undef ExplicitlyInstantiate
#define ExplicitlyInstantiate(SharkFloatParams) ExplicitlyInstantiateDerivative(SharkFloatParams)
ExplicitInstantiateAll();
ExplicitlyInstantiate(SharkParamsFeatureFinder1);
ExplicitlyInstantiate(SharkParamsFeatureFinder7);
ExplicitlyInstantiate(SharkParamsFeatureFinder9);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder2);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder3);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder4);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder5);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder6);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder8);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder10);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder11);
ExplicitlyInstantiateDerivative(SharkParamsFeatureFinder12);

} // namespace HpShark::Tests
