#include "DebugChecksum.h"
#include "Exceptions.h"
#include "KernelHpSharkReferenceOrbit.h"
#include "LaunchParamsCalculator.h"
#include "ReferenceNTT.h"

#include <algorithm>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cstddef>
#include <cstdint>
#include <cuda/atomic>
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <sstream>

namespace cg = cooperative_groups;

namespace ReferenceDetail {

static __device__ SharkForceInlineReleaseOnly void MattsCudaAssert(bool cond);

// Runtime-purpose debug-state storage used by Reference checkpoints.
template <class SharkFloatParams, typename ArrayType>
static __device__ SharkForceInlineReleaseOnly void
StoreCurrentDebugState(DebugState<SharkFloatParams> *SharkRestrict debugStates,
                       cooperative_groups::grid_group &grid,
                       cooperative_groups::thread_block &block,
                       DebugStatePurpose purpose,
                       const ArrayType *SharkRestrict arrayToChecksum,
                       size_t arraySize)
{
    const auto curPurpose = static_cast<int32_t>(purpose);
    constexpr auto recursionDepth = 0;
    constexpr auto useConvolution = UseConvolution::No;
    constexpr auto callIndex = 0;

    debugStates[curPurpose].Reset(
        useConvolution, grid, block, arrayToChecksum, arraySize, purpose, recursionDepth, callIndex);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
StoreCurrentDebugValue(DebugState<SharkFloatParams> *SharkRestrict debugStates,
                       cooperative_groups::grid_group &grid,
                       cooperative_groups::thread_block &block,
                       DebugStatePurpose purpose,
                       const HpSharkFloat<SharkFloatParams> &value)
{
    const auto curPurpose = static_cast<int32_t>(purpose);
    constexpr auto recursionDepth = 0;
    constexpr auto useConvolution = UseConvolution::No;
    constexpr auto callIndex = 0;

    debugStates[curPurpose].Reset(
        useConvolution, grid, block, value, purpose, recursionDepth, callIndex);
}

namespace NTT {

static __device__ SharkForceInlineReleaseOnly uint64_t
AddP(uint64_t a, uint64_t b)
{
    uint64_t s = a + b;
    if (s < a || s >= SharkNTT::MagicPrime)
        s -= SharkNTT::MagicPrime;
    return s;
}

static __device__ SharkForceInlineReleaseOnly uint64_t
SubP(uint64_t a, uint64_t b)
{
    return (a >= b) ? (a - b) : (a + SharkNTT::MagicPrime - b);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly uint64_t
MontgomeryMul(cooperative_groups::grid_group &grid,
              cooperative_groups::thread_block &block,
              DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
              uint64_t a,
              uint64_t b)
{
    // Debug instrumentation (optionally compiled out via if constexpr).
    // Count as 7 "64-bit mul-equivalents": 3 for a*b, 3 for m*p, 1 for the add path.
    if constexpr (HpShark::DebugGlobalState) {
        DebugMultiplyIncrement<SharkFloatParams>(debugCombo, grid, block, 7);
    }

    // ---------------------------------------------------------------------
    // The modulus for this Montgomery domain is SharkNTT::MagicPrime.
    // Montgomery reduction computes:
    //
    //     r = (a * b * R^{-1}) mod p     (where R = 2^64)
    //
    // Given:
    //   NINV = -p^{-1} mod 2^64
    //
    // We compute:
    //   t      = a * b           (128-bit)
    //   m      = (tLo * NINV)   (mod R)
    //   mp     = m * p           (128-bit)
    //   u      = t + mp          (128-bit)
    //   r      = uHi (upper 64 bits)
    //
    // And finally, ensure r < p by subtracting p if needed.
    //
    // PTX is used to explicitly control 128-bit math via mul.lo/mul.hi and add.cc/addc.
    // ---------------------------------------------------------------------

    uint64_t tLo, tHi;   // 128-bit product of a*b
    uint64_t m;          // m = tLo * MagicPrimeInv (mod 2^64)
    uint64_t mpLo, mpHi; // 128-bit product m * MagicPrime

    // ---------------------------------------------------------------------
    // Compute:
    //   tLo  = (a * b) low  64 bits
    //   tHi  = (a * b) high 64 bits
    //   m     = (tLo * MagicPrimeInv) mod 2^64   (Montgomery trick)
    //   mpLo = (m * MagicPrime) low  64 bits
    //   mpHi = (m * MagicPrime) high 64 bits
    //
    // All in a single asm block so the compiler can't interleave or reorder them.
    // Using "=&l" marks outputs early-clobber, ensuring no operand overlap.
    // ---------------------------------------------------------------------
    asm("{\n\t"
        "  mul.lo.u64 %0, %5, %6;   // tLo = a * b (low 64 bits)\n\t"
        "  mul.hi.u64 %1, %5, %6;   // tHi = a * b (high 64 bits)\n\t"
        "  mul.lo.u64 %2, %0, %7;   // m    = tLo * MagicPrimeInv (mod 2^64)\n\t"
        "  mul.lo.u64 %3, %2, %8;   // mpLo = m * MagicPrime (low 64 bits)\n\t"
        "  mul.hi.u64 %4, %2, %8;   // mpHi = m * MagicPrime (high 64 bits)\n\t"
        "}\n\t"
        : "=&l"(tLo), "=&l"(tHi), "=&l"(m), "=&l"(mpLo), "=&l"(mpHi)
        : "l"(a),
          "l"(b),
          "l"(SharkNTT::MagicPrimeInv), // constant folded into immediate or const space
          "l"(SharkNTT::MagicPrime));   // same

    uint64_t uHi, carry1;

    // ---------------------------------------------------------------------
    // Now compute 128-bit addition:
    //     u = t + mp
    //
    // We only need uHi (upper 64 bits) for Montgomery reduction; the low limb is discarded.
    // Reuse mpLo as the low-sum scratch to reduce register pressure.
    //
    // add.cc        sets the carry flag (CC) from the low-limb addition.
    // addc.cc       adds the high limbs *plus the carry*, again updating CC.
    // addc          writes out the final carry (0 or 1) to carry1.
    // ---------------------------------------------------------------------
    asm("add.cc.u64  %0, %3, %4;\n\t" // mpLo = tLo + mpLo   (sets carry0)
        "addc.cc.u64 %1, %5, %6;\n\t" // uHi = tHi + mpHi + carry0   (sets carry1)
        "addc.u64    %2, 0, 0;\n\t"   // carry1 = final carry out
        : "+l"(mpLo), "=&l"(uHi), "=&l"(carry1)
        : "l"(tLo), "l"(mpLo), "l"(tHi), "l"(mpHi));

    // Candidate Montgomery result before final correction
    uint64_t r = uHi;

    // ---------------------------------------------------------------------
    // Final conditional subtraction:
    //
    //   if (carry1 || r >= p)
    //       r -= p;
    //
    // Implemented branchlessly using PTX predicates:
    //
    //   p_carry = (carry1 != 0)
    //   p_ge    = (r >= p)
    //   p_do    = p_carry || p_ge
    //
    // Subtract only when the Montgomery correction is required.  The predicated
    // instruction avoids warp divergence without doing a speculative subtract
    // followed by an undo add.
    // ---------------------------------------------------------------------
    {
        uint64_t p = SharkNTT::MagicPrime;

        asm volatile("{\n\t"
                     "  .reg .pred p_carry, p_ge, p_do;\n\t"
                     "  setp.ne.u64 p_carry, %1, 0;     // p_carry = (carry1 != 0)\n\t"
                     "  setp.ge.u64 p_ge, %0, %2;       // p_ge = (r >= p)\n\t"
                     "  or.pred p_do, p_carry, p_ge;    // p_do = p_carry || p_ge\n\t"
                     "  @p_do sub.u64 %0, %0, %2;        // if p_do, r = r - p\n\t"
                     "}\n\t"
                     : "+l"(r)
                     : "l"(carry1), "l"(p));
    }

    return r; // Fully normalized Montgomery product mod p
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly uint64_t
ToMontgomery(cooperative_groups::grid_group &grid,
             cooperative_groups::thread_block &block,
             DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
             uint64_t x)
{
    return MontgomeryMul(grid, block, debugCombo, x, SharkNTT::R2);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly uint64_t
FromMontgomery(cooperative_groups::grid_group &grid,
               cooperative_groups::thread_block &block,
               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
               uint64_t x)
{
    return MontgomeryMul(grid, block, debugCombo, x, 1);
}

enum class Multiway { OneWay, TwoWay, ThreeWay, FourWay, SevenWay };

template <class SharkFloatParams, Multiway Mode>
static __device__ inline void
LoadOneTilePhase1SM(cooperative_groups::thread_block &block,
                    uint64_t *SharkRestrict sharedDataA,
                    uint64_t *SharkRestrict sharedDataB,
                    uint64_t *SharkRestrict sharedDataC,
                    uint64_t *SharkRestrict sharedDataD,
                    const uint64_t *SharkRestrict A,
                    const uint64_t *SharkRestrict B,
                    const uint64_t *SharkRestrict C,
                    const uint64_t *SharkRestrict D,
                    uint32_t tile,
                    uint32_t TS,
                    uint32_t len)
{
    namespace cg = cooperative_groups;

    if constexpr (Mode == Multiway::OneWay || Mode == Multiway::TwoWay || Mode == Multiway::ThreeWay ||
                  Mode == Multiway::FourWay) {
        cg::memcpy_async(
            block, sharedDataA, &A[tile * TS], cuda::aligned_size_t<16>(len * sizeof(uint64_t)));
    }

    if constexpr (Mode == Multiway::TwoWay || Mode == Multiway::ThreeWay || Mode == Multiway::FourWay) {
        cg::memcpy_async(
            block, sharedDataB, &B[tile * TS], cuda::aligned_size_t<16>(len * sizeof(uint64_t)));
    }

    if constexpr (Mode == Multiway::ThreeWay || Mode == Multiway::FourWay) {
        cg::memcpy_async(
            block, sharedDataC, &C[tile * TS], cuda::aligned_size_t<16>(len * sizeof(uint64_t)));
    }

    if constexpr (Mode == Multiway::FourWay) {
        cg::memcpy_async(
            block, sharedDataD, &D[tile * TS], cuda::aligned_size_t<16>(len * sizeof(uint64_t)));
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ inline void
ProcessLoadedTilePhase1SM(cooperative_groups::thread_block &block,
                          cooperative_groups::grid_group &grid,
                          DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                          uint64_t *SharkRestrict sharedDataA,
                          uint64_t *SharkRestrict sharedDataB,
                          uint64_t *SharkRestrict sharedDataC,
                          uint64_t *SharkRestrict sharedDataD,
                          uint64_t *SharkRestrict A,
                          uint64_t *SharkRestrict B,
                          uint64_t *SharkRestrict C,
                          uint64_t *SharkRestrict D,
                          const uint64_t *SharkRestrict sharedTwiddles,
                          const uint64_t *SharkRestrict stageTwiddles,
                          uint32_t tile,
                          uint32_t TS,
                          uint32_t len,
                          uint32_t S1,
                          uint32_t cachedStages)
{
    const uint32_t tid = block.thread_index().x;
    const uint32_t step = block.size();

    // Stages s=1..S1 — single set of loops; reuse the same syncs for all arrays
    for (uint32_t s = 1; s <= S1; ++s) {
        const uint32_t m = 1u << s;
        const uint32_t half = m >> 1;

        const uint32_t twiddleBase = half - 1u;

        const uint32_t totalPairs = (len >> 1);

        const bool useSharedTwiddles = (s <= cachedStages && cachedStages > 0u);

        const uint64_t *SharkRestrict twiddleBaseForStage =
            useSharedTwiddles ? (sharedTwiddles + twiddleBase) : (stageTwiddles + twiddleBase);

        for (uint32_t p = tid; p < totalPairs; p += step) {
            const uint32_t group = p / half;
            const uint32_t j = p - group * half; // p % half
            const uint32_t i0 = group * m + j;
            const uint32_t i1 = i0 + half;

            const uint64_t wj = twiddleBaseForStage[j];

            // ---- A (shared) ----
            if constexpr (Mode == Multiway::OneWay) {
                const uint64_t U1 = sharedDataA[i0];
                const uint64_t V1 = sharedDataA[i1];

                const uint64_t t = MontgomeryMul(grid, block, debugCombo, V1, wj);

                sharedDataA[i0] = AddP(U1, t);
                sharedDataA[i1] = SubP(U1, t);
            }

            if constexpr (Mode == Multiway::TwoWay) {
                const uint64_t U1 = sharedDataA[i0];
                const uint64_t V1 = sharedDataA[i1];

                const uint64_t U2 = sharedDataB[i0];
                const uint64_t V2 = sharedDataB[i1];

                const uint64_t t1 = MontgomeryMul(grid, block, debugCombo, V1, wj);
                const uint64_t t2 = MontgomeryMul(grid, block, debugCombo, V2, wj);

                sharedDataA[i0] = AddP(U1, t1);
                sharedDataA[i1] = SubP(U1, t1);

                sharedDataB[i0] = AddP(U2, t2);
                sharedDataB[i1] = SubP(U2, t2);
            }

            if constexpr (Mode == Multiway::ThreeWay) {
                const uint64_t U1 = sharedDataA[i0];
                const uint64_t V1 = sharedDataA[i1];

                const uint64_t U2 = sharedDataB[i0];
                const uint64_t V2 = sharedDataB[i1];

                const uint64_t U3 = sharedDataC[i0];
                const uint64_t V3 = sharedDataC[i1];

                const uint64_t t1 = MontgomeryMul(grid, block, debugCombo, V1, wj);
                const uint64_t t2 = MontgomeryMul(grid, block, debugCombo, V2, wj);
                const uint64_t t3 = MontgomeryMul(grid, block, debugCombo, V3, wj);

                sharedDataA[i0] = AddP(U1, t1);
                sharedDataA[i1] = SubP(U1, t1);

                sharedDataB[i0] = AddP(U2, t2);
                sharedDataB[i1] = SubP(U2, t2);

                sharedDataC[i0] = AddP(U3, t3);
                sharedDataC[i1] = SubP(U3, t3);
            }

            if constexpr (Mode == Multiway::FourWay) {
                const uint64_t U1 = sharedDataA[i0];
                const uint64_t V1 = sharedDataA[i1];

                const uint64_t U2 = sharedDataB[i0];
                const uint64_t V2 = sharedDataB[i1];

                const uint64_t U3 = sharedDataC[i0];
                const uint64_t V3 = sharedDataC[i1];

                const uint64_t U4 = sharedDataD[i0];
                const uint64_t V4 = sharedDataD[i1];

                const uint64_t t1 = MontgomeryMul(grid, block, debugCombo, V1, wj);
                const uint64_t t2 = MontgomeryMul(grid, block, debugCombo, V2, wj);
                const uint64_t t3 = MontgomeryMul(grid, block, debugCombo, V3, wj);
                const uint64_t t4 = MontgomeryMul(grid, block, debugCombo, V4, wj);

                sharedDataA[i0] = AddP(U1, t1);
                sharedDataA[i1] = SubP(U1, t1);

                sharedDataB[i0] = AddP(U2, t2);
                sharedDataB[i1] = SubP(U2, t2);

                sharedDataC[i0] = AddP(U3, t3);
                sharedDataC[i1] = SubP(U3, t3);

                sharedDataD[i0] = AddP(U4, t4);
                sharedDataD[i1] = SubP(U4, t4);
            }
        }

        // Original per-stage barrier
        block.sync();
    }

    // Store tiles back to global
    for (uint32_t t = block.thread_index().x; t < len; t += block.size()) {
        if constexpr (Mode == Multiway::OneWay || Mode == Multiway::TwoWay ||
                      Mode == Multiway::ThreeWay || Mode == Multiway::FourWay) {
            A[tile * TS + t] = sharedDataA[t];
        }

        if constexpr (Mode == Multiway::TwoWay || Mode == Multiway::ThreeWay ||
                      Mode == Multiway::FourWay) {
            B[tile * TS + t] = sharedDataB[t];
        }

        if constexpr (Mode == Multiway::ThreeWay || Mode == Multiway::FourWay) {
            C[tile * TS + t] = sharedDataC[t];
        }

        if constexpr (Mode == Multiway::FourWay) {
            D[tile * TS + t] = sharedDataD[t];
        }
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessLoadedTilePhase1DIFSM(cooperative_groups::thread_block &block,
                             cooperative_groups::grid_group &grid,
                             DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                             uint64_t *SharkRestrict sharedDataA,
                             uint64_t *SharkRestrict sharedDataB,
                             uint64_t *SharkRestrict sharedDataC,
                             uint64_t *SharkRestrict sharedDataD,
                             uint64_t *SharkRestrict A,
                             uint64_t *SharkRestrict B,
                             uint64_t *SharkRestrict C,
                             uint64_t *SharkRestrict D,
                             const uint64_t *SharkRestrict sharedTwiddles,
                             const uint64_t *SharkRestrict stageTwiddles,
                             uint32_t tile,
                             uint32_t TS,
                             uint32_t len,
                             uint32_t S1,
                             uint32_t cachedStages)
{
    static_assert(Mode != Multiway::SevenWay);

    const uint32_t tid = block.thread_index().x;
    const uint32_t step = block.size();

    // Forward DIF stages run from the largest local span to the smallest one. The upper output
    // remains a sum, while the lower output is the twiddled difference.
    for (uint32_t stage = S1; stage > 0u; --stage) {
        const uint32_t butterflySpan = 1u << stage;
        const uint32_t halfSpan = butterflySpan >> 1u;
        const uint32_t twiddleStageOffset = halfSpan - 1u;
        const uint32_t totalPairs = len >> 1u;
        const bool useSharedTwiddles = stage <= cachedStages && cachedStages > 0u;
        const uint64_t *SharkRestrict twiddleBaseForStage =
            useSharedTwiddles ? sharedTwiddles + twiddleStageOffset : stageTwiddles + twiddleStageOffset;

        for (uint32_t pair = tid; pair < totalPairs; pair += step) {
            const uint32_t group = pair / halfSpan;
            const uint32_t j = pair - group * halfSpan;
            const uint32_t index0 = group * butterflySpan + j;
            const uint32_t index1 = index0 + halfSpan;
            const uint64_t twiddle = twiddleBaseForStage[j];

            if constexpr (Mode == Multiway::OneWay) {
                const uint64_t upper = sharedDataA[index0];
                const uint64_t lower = sharedDataA[index1];
                sharedDataA[index0] = AddP(upper, lower);
                sharedDataA[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upper, lower), twiddle);
            } else if constexpr (Mode == Multiway::TwoWay) {
                const uint64_t upperA = sharedDataA[index0];
                const uint64_t lowerA = sharedDataA[index1];
                const uint64_t upperB = sharedDataB[index0];
                const uint64_t lowerB = sharedDataB[index1];
                sharedDataA[index0] = AddP(upperA, lowerA);
                sharedDataA[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);
                sharedDataB[index0] = AddP(upperB, lowerB);
                sharedDataB[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);
            } else if constexpr (Mode == Multiway::ThreeWay) {
                const uint64_t upperA = sharedDataA[index0];
                const uint64_t lowerA = sharedDataA[index1];
                const uint64_t upperB = sharedDataB[index0];
                const uint64_t lowerB = sharedDataB[index1];
                const uint64_t upperC = sharedDataC[index0];
                const uint64_t lowerC = sharedDataC[index1];
                sharedDataA[index0] = AddP(upperA, lowerA);
                sharedDataA[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);
                sharedDataB[index0] = AddP(upperB, lowerB);
                sharedDataB[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);
                sharedDataC[index0] = AddP(upperC, lowerC);
                sharedDataC[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperC, lowerC), twiddle);
            } else {
                const uint64_t upperA = sharedDataA[index0];
                const uint64_t lowerA = sharedDataA[index1];
                const uint64_t upperB = sharedDataB[index0];
                const uint64_t lowerB = sharedDataB[index1];
                const uint64_t upperC = sharedDataC[index0];
                const uint64_t lowerC = sharedDataC[index1];
                const uint64_t upperD = sharedDataD[index0];
                const uint64_t lowerD = sharedDataD[index1];
                sharedDataA[index0] = AddP(upperA, lowerA);
                sharedDataA[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);
                sharedDataB[index0] = AddP(upperB, lowerB);
                sharedDataB[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);
                sharedDataC[index0] = AddP(upperC, lowerC);
                sharedDataC[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperC, lowerC), twiddle);
                sharedDataD[index0] = AddP(upperD, lowerD);
                sharedDataD[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperD, lowerD), twiddle);
            }
        }

        block.sync();
    }

    for (uint32_t index = block.thread_index().x; index < len; index += block.size()) {
        if constexpr (Mode == Multiway::OneWay || Mode == Multiway::TwoWay ||
                      Mode == Multiway::ThreeWay || Mode == Multiway::FourWay) {
            A[tile * TS + index] = sharedDataA[index];
        }
        if constexpr (Mode == Multiway::TwoWay || Mode == Multiway::ThreeWay ||
                      Mode == Multiway::FourWay) {
            B[tile * TS + index] = sharedDataB[index];
        }
        if constexpr (Mode == Multiway::ThreeWay || Mode == Multiway::FourWay) {
            C[tile * TS + index] = sharedDataC[index];
        }
        if constexpr (Mode == Multiway::FourWay) {
            D[tile * TS + index] = sharedDataD[index];
        }
    }
}

template <class SharkFloatParams, Multiway OneTwoThree, uint32_t TileSizeLog2>
static __device__ inline uint32_t
SmallRadixPhase1SM(uint64_t *SharkRestrict sharedData,
                   cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict A,
                   uint64_t *SharkRestrict B,
                   uint64_t *SharkRestrict C,
                   uint64_t *SharkRestrict D,
                   uint32_t N,
                   uint32_t stages,
                   const uint64_t *SharkRestrict stageTwiddles,
                   uint64_t *SharkRestrict E = nullptr,
                   uint64_t *SharkRestrict F = nullptr,
                   uint64_t *SharkRestrict G = nullptr)
{
    namespace cg = cooperative_groups;

    constexpr uint32_t TS = 1u << TileSizeLog2;

    auto countTrailingZeros = [](uint32_t x) -> uint32_t {
        uint32_t c = 0;
        while ((x & 1u) == 0u) {
            x >>= 1u;
            ++c;
        }
        return c;
    };

    const uint32_t S0 = (stages < TileSizeLog2) ? stages : TileSizeLog2;
    const uint32_t rem = (N & (TS - 1u));
    const uint32_t tailLength = (rem == 0u) ? TS : rem;
    const uint32_t tailStageCapacity = (rem == 0u) ? TileSizeLog2 : countTrailingZeros(tailLength);
    const uint32_t S1 = (S0 < tailStageCapacity) ? S0 : tailStageCapacity;
    if (S1 == 0)
        return 0;

    const uint32_t tiles = (N + TS - 1u) / TS;

    // Carve the tile buffers from the 16-byte-aligned shared-memory base.
    auto *SharkRestrict const sharedDataA = sharedData;
    auto *SharkRestrict const sharedDataB = sharedDataA + TS;
    auto *SharkRestrict const sharedDataC = sharedDataB + TS;
    [[maybe_unused]] auto *SharkRestrict const sharedDataD = sharedDataC + TS;
    [[maybe_unused]] auto *SharkRestrict const sharedDataE = sharedDataD + TS;

    // ----------------------------------------------------------------------
    // Shared twiddle cache for the *first few stages* (e.g. first 6).
    // We copy all needed twiddles for those stages once, up front.
    // Global flattened layout: stage s uses indices
    //   [twiddleBase .. twiddleBase + half-1], twiddleBase = 2^(s-1) - 1, half = 2^(s-1).
    // Total twiddles for stages 1..K = 2^K - 1.
    // ----------------------------------------------------------------------
    constexpr uint32_t MaxCachedStages = 7;
    [[maybe_unused]] constexpr uint32_t MaxCachedTwiddles =
        (1u << MaxCachedStages) - 1; // = 127; the aligned copy includes one padding entry.

    // Reserve shared space for cached twiddles after the last tile buffer.
    auto *SharkRestrict const sharedTwiddles =
        OneTwoThree == Multiway::SevenWay
            ? (sharedDataE + TS)
            : (OneTwoThree == Multiway::FourWay ? (sharedDataD + TS) : (sharedDataC + TS));

    const uint32_t cachedStages = (S1 < MaxCachedStages) ? S1 : MaxCachedStages;

    const uint32_t cachedTwiddles = (cachedStages > 0) ? ((1u << cachedStages) - 1u) : 0u;

    if (cachedTwiddles > 0) {
        // Copy all twiddles for stages 1..cachedStages in one shot:
        // these are stageTwiddles[0 .. cachedTwiddles-1].
        auto alignWorkspace = [](size_t value, size_t alignment) {
            return (value + alignment - 1) & ~(alignment - 1);
        };

        constexpr auto alignment = 16u;
        const auto alignedSize = alignWorkspace(cachedTwiddles * sizeof(uint64_t), alignment);
        cg::memcpy_async(
            block, sharedTwiddles, stageTwiddles, cuda::aligned_size_t<alignment>(alignedSize));
    }

    for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const bool isLast = (tile == tiles - 1);
        const bool hasNextTile = (tile + gridDim.x < tiles);
        const uint32_t len = isLast ? tailLength : TS; // divisible by 2^S1

        if constexpr (OneTwoThree == Multiway::SevenWay) {
            LoadOneTilePhase1SM<SharkFloatParams, Multiway::ThreeWay>(
                block, sharedDataA, sharedDataB, sharedDataC, nullptr, A, B, C, nullptr, tile, TS, len);
            LoadOneTilePhase1SM<SharkFloatParams, Multiway::TwoWay>(block,
                                                                    sharedDataD,
                                                                    sharedDataE,
                                                                    nullptr,
                                                                    nullptr,
                                                                    D,
                                                                    E,
                                                                    nullptr,
                                                                    nullptr,
                                                                    tile,
                                                                    TS,
                                                                    len);

            // The two newest async-copy groups are D/E. Wait for the earlier twiddle and A/B/C
            // groups, then hide D/E's remaining latency behind the A/B/C shared-memory stages.
            cg::wait_prior<2>(block);
            ProcessLoadedTilePhase1SM<SharkFloatParams, Multiway::ThreeWay>(block,
                                                                            grid,
                                                                            debugCombo,
                                                                            sharedDataA,
                                                                            sharedDataB,
                                                                            sharedDataC,
                                                                            nullptr,
                                                                            A,
                                                                            B,
                                                                            C,
                                                                            nullptr,
                                                                            sharedTwiddles,
                                                                            stageTwiddles,
                                                                            tile,
                                                                            TS,
                                                                            len,
                                                                            S1,
                                                                            cachedStages);

            // A/B/C have been stored, so their shared buffers can hold F/G. D/E should normally
            // already be resident after the A/B/C work, but the wait is required before reuse.
            cg::wait(block);
            LoadOneTilePhase1SM<SharkFloatParams, Multiway::TwoWay>(block,
                                                                    sharedDataA,
                                                                    sharedDataB,
                                                                    nullptr,
                                                                    nullptr,
                                                                    F,
                                                                    G,
                                                                    nullptr,
                                                                    nullptr,
                                                                    tile,
                                                                    TS,
                                                                    len);
            cg::wait(block);
            ProcessLoadedTilePhase1SM<SharkFloatParams, Multiway::FourWay>(block,
                                                                           grid,
                                                                           debugCombo,
                                                                           sharedDataD,
                                                                           sharedDataE,
                                                                           sharedDataA,
                                                                           sharedDataB,
                                                                           D,
                                                                           E,
                                                                           F,
                                                                           G,
                                                                           sharedTwiddles,
                                                                           stageTwiddles,
                                                                           tile,
                                                                           TS,
                                                                           len,
                                                                           S1,
                                                                           cachedStages);
        } else {
            LoadOneTilePhase1SM<SharkFloatParams, OneTwoThree>(
                block, sharedDataA, sharedDataB, sharedDataC, sharedDataD, A, B, C, D, tile, TS, len);
            cg::wait(block);
            ProcessLoadedTilePhase1SM<SharkFloatParams, OneTwoThree>(block,
                                                                     grid,
                                                                     debugCombo,
                                                                     sharedDataA,
                                                                     sharedDataB,
                                                                     sharedDataC,
                                                                     sharedDataD,
                                                                     A,
                                                                     B,
                                                                     C,
                                                                     D,
                                                                     sharedTwiddles,
                                                                     stageTwiddles,
                                                                     tile,
                                                                     TS,
                                                                     len,
                                                                     S1,
                                                                     cachedStages);
        }

        if (hasNextTile) {
            block.sync();
        }
    }

    // Blocks with no assigned tile can still have the one-time twiddle copy outstanding. Drain it
    // before phase 2 reuses the same shared-memory allocation for per-warp pages.
    cg::wait(block);
    grid.sync();
    return S1;
}

template <class SharkFloatParams, Multiway Mode, uint32_t TileSizeLog2>
static __device__ inline uint32_t
SmallRadixPhase1DIFSM(uint64_t *SharkRestrict sharedData,
                      cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      uint64_t *SharkRestrict A,
                      uint64_t *SharkRestrict B,
                      uint64_t *SharkRestrict C,
                      uint64_t *SharkRestrict D,
                      uint32_t N,
                      uint32_t stages,
                      const uint64_t *SharkRestrict stageTwiddles)
{
    static_assert(Mode != Multiway::SevenWay);

    namespace cg = cooperative_groups;

    constexpr uint32_t TS = 1u << TileSizeLog2;

    auto countTrailingZeros = [](uint32_t value) -> uint32_t {
        uint32_t count = 0;
        while ((value & 1u) == 0u) {
            value >>= 1u;
            ++count;
        }
        return count;
    };

    const uint32_t S0 = stages < TileSizeLog2 ? stages : TileSizeLog2;
    const uint32_t rem = N & (TS - 1u);
    const uint32_t tailLength = rem == 0u ? TS : rem;
    const uint32_t tailStageCapacity = rem == 0u ? TileSizeLog2 : countTrailingZeros(tailLength);
    const uint32_t S1 = S0 < tailStageCapacity ? S0 : tailStageCapacity;
    if (S1 == 0u)
        return 0u;

    const uint32_t tiles = (N + TS - 1u) / TS;
    auto *SharkRestrict const sharedDataA = sharedData;
    auto *SharkRestrict const sharedDataB = sharedDataA + TS;
    auto *SharkRestrict const sharedDataC = sharedDataB + TS;
    auto *SharkRestrict const sharedDataD = sharedDataC + TS;
    auto *SharkRestrict const sharedTwiddles =
        Mode == Multiway::FourWay ? sharedDataD + TS : sharedDataC + TS;

    constexpr uint32_t MaxCachedStages = 7u;
    const uint32_t cachedStages = S1 < MaxCachedStages ? S1 : MaxCachedStages;
    const uint32_t cachedTwiddles = cachedStages > 0u ? (1u << cachedStages) - 1u : 0u;

    if (cachedTwiddles > 0u) {
        auto alignWorkspace = [](size_t value, size_t alignment) {
            return (value + alignment - 1u) & ~(alignment - 1u);
        };
        constexpr auto alignment = 16u;
        const auto alignedSize = alignWorkspace(cachedTwiddles * sizeof(uint64_t), alignment);
        cg::memcpy_async(
            block, sharedTwiddles, stageTwiddles, cuda::aligned_size_t<alignment>(alignedSize));
    }

    for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const bool isLast = tile == tiles - 1u;
        const bool hasNextTile = tile + gridDim.x < tiles;
        const uint32_t len = isLast ? tailLength : TS;

        LoadOneTilePhase1SM<SharkFloatParams, Mode>(
            block, sharedDataA, sharedDataB, sharedDataC, sharedDataD, A, B, C, D, tile, TS, len);
        cg::wait(block);
        ProcessLoadedTilePhase1DIFSM<SharkFloatParams, Mode>(block,
                                                             grid,
                                                             debugCombo,
                                                             sharedDataA,
                                                             sharedDataB,
                                                             sharedDataC,
                                                             sharedDataD,
                                                             A,
                                                             B,
                                                             C,
                                                             D,
                                                             sharedTwiddles,
                                                             stageTwiddles,
                                                             tile,
                                                             TS,
                                                             len,
                                                             S1,
                                                             cachedStages);

        if (hasNextTile)
            block.sync();
    }

    cg::wait(block);
    grid.sync();
    return S1;
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessLoadedTileDIFInPlace(cooperative_groups::thread_block &block,
                            cooperative_groups::grid_group &grid,
                            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                            uint64_t *SharkRestrict sharedDataA,
                            uint64_t *SharkRestrict sharedDataB,
                            uint64_t *SharkRestrict sharedDataC,
                            uint64_t *SharkRestrict sharedDataD,
                            const uint64_t *SharkRestrict sharedTwiddles,
                            const uint64_t *SharkRestrict stageTwiddles,
                            uint32_t len,
                            uint32_t S1,
                            uint32_t cachedStages,
                            uint32_t lowestStageExclusive)
{
    static_assert(Mode == Multiway::TwoWay || Mode == Multiway::FourWay);

    const uint32_t tid = block.thread_index().x;
    const uint32_t step = block.size();
    for (uint32_t stage = S1; stage > lowestStageExclusive; --stage) {
        const uint32_t butterflySpan = 1u << stage;
        const uint32_t halfSpan = butterflySpan >> 1u;
        const uint32_t twiddleStageOffset = halfSpan - 1u;
        const uint32_t totalPairs = len >> 1u;
        const bool useSharedTwiddles = stage <= cachedStages && cachedStages > 0u;
        const uint64_t *SharkRestrict twiddleBaseForStage =
            useSharedTwiddles ? sharedTwiddles + twiddleStageOffset : stageTwiddles + twiddleStageOffset;

        for (uint32_t pair = tid; pair < totalPairs; pair += step) {
            const uint32_t group = pair / halfSpan;
            const uint32_t j = pair - group * halfSpan;
            const uint32_t index0 = group * butterflySpan + j;
            const uint32_t index1 = index0 + halfSpan;
            const uint64_t twiddle = twiddleBaseForStage[j];

            const uint64_t upperA = sharedDataA[index0];
            const uint64_t lowerA = sharedDataA[index1];
            sharedDataA[index0] = AddP(upperA, lowerA);
            sharedDataA[index1] = MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);

            const uint64_t upperB = sharedDataB[index0];
            const uint64_t lowerB = sharedDataB[index1];
            sharedDataB[index0] = AddP(upperB, lowerB);
            sharedDataB[index1] = MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);

            if constexpr (Mode == Multiway::FourWay) {
                const uint64_t upperC = sharedDataC[index0];
                const uint64_t lowerC = sharedDataC[index1];
                const uint64_t upperD = sharedDataD[index0];
                const uint64_t lowerD = sharedDataD[index1];
                sharedDataC[index0] = AddP(upperC, lowerC);
                sharedDataC[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperC, lowerC), twiddle);
                sharedDataD[index0] = AddP(upperD, lowerD);
                sharedDataD[index1] =
                    MontgomeryMul(grid, block, debugCombo, SubP(upperD, lowerD), twiddle);
            }
        }
        block.sync();
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessLoadedTileDITInPlace(cooperative_groups::thread_block &block,
                            cooperative_groups::grid_group &grid,
                            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                            uint64_t *SharkRestrict sharedDataA,
                            uint64_t *SharkRestrict sharedDataB,
                            uint64_t *SharkRestrict sharedDataC,
                            uint64_t *SharkRestrict sharedDataD,
                            const uint64_t *SharkRestrict sharedTwiddles,
                            const uint64_t *SharkRestrict stageTwiddles,
                            uint32_t len,
                            uint32_t firstStage,
                            uint32_t lastStage,
                            uint32_t cachedStages)
{
    static_assert(Mode == Multiway::TwoWay || Mode == Multiway::FourWay);

    const uint32_t tid = block.thread_index().x;
    const uint32_t step = block.size();
    for (uint32_t stage = firstStage; stage <= lastStage; ++stage) {
        const uint32_t butterflySpan = 1u << stage;
        const uint32_t halfSpan = butterflySpan >> 1u;
        const uint32_t twiddleStageOffset = halfSpan - 1u;
        const uint32_t totalPairs = len >> 1u;
        const bool useSharedTwiddles = stage <= cachedStages && cachedStages > 0u;
        const uint64_t *SharkRestrict twiddleBaseForStage =
            useSharedTwiddles ? sharedTwiddles + twiddleStageOffset : stageTwiddles + twiddleStageOffset;

        for (uint32_t pair = tid; pair < totalPairs; pair += step) {
            const uint32_t group = pair / halfSpan;
            const uint32_t j = pair - group * halfSpan;
            const uint32_t index0 = group * butterflySpan + j;
            const uint32_t index1 = index0 + halfSpan;
            const uint64_t twiddle = twiddleBaseForStage[j];

            const uint64_t upperA = sharedDataA[index0];
            const uint64_t lowerA = sharedDataA[index1];
            const uint64_t upperB = sharedDataB[index0];
            const uint64_t lowerB = sharedDataB[index1];
            const uint64_t productA = MontgomeryMul(grid, block, debugCombo, lowerA, twiddle);
            const uint64_t productB = MontgomeryMul(grid, block, debugCombo, lowerB, twiddle);
            sharedDataA[index0] = AddP(upperA, productA);
            sharedDataA[index1] = SubP(upperA, productA);
            sharedDataB[index0] = AddP(upperB, productB);
            sharedDataB[index1] = SubP(upperB, productB);

            if constexpr (Mode == Multiway::FourWay) {
                const uint64_t upperC = sharedDataC[index0];
                const uint64_t lowerC = sharedDataC[index1];
                const uint64_t upperD = sharedDataD[index0];
                const uint64_t lowerD = sharedDataD[index1];
                const uint64_t productC = MontgomeryMul(grid, block, debugCombo, lowerC, twiddle);
                const uint64_t productD = MontgomeryMul(grid, block, debugCombo, lowerD, twiddle);
                sharedDataC[index0] = AddP(upperC, productC);
                sharedDataC[index1] = SubP(upperC, productC);
                sharedDataD[index0] = AddP(upperD, productD);
                sharedDataD[index1] = SubP(upperD, productD);
            }
        }
        block.sync();
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessLoadedTileDITFinalStageToGlobal(cooperative_groups::thread_block &block,
                                       cooperative_groups::grid_group &grid,
                                       DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                       const uint64_t *SharkRestrict sharedDataA,
                                       const uint64_t *SharkRestrict sharedDataB,
                                       const uint64_t *SharkRestrict sharedDataC,
                                       const uint64_t *SharkRestrict sharedDataD,
                                       uint64_t *SharkRestrict outputA,
                                       uint64_t *SharkRestrict outputB,
                                       uint64_t *SharkRestrict outputC,
                                       uint64_t *SharkRestrict outputD,
                                       const uint64_t *SharkRestrict sharedTwiddles,
                                       const uint64_t *SharkRestrict stageTwiddles,
                                       uint32_t outputBase,
                                       uint32_t len,
                                       uint32_t stage,
                                       uint32_t cachedStages)
{
    static_assert(Mode == Multiway::TwoWay || Mode == Multiway::FourWay);

    const uint32_t butterflySpan = 1u << stage;
    const uint32_t halfSpan = butterflySpan >> 1u;
    const uint32_t twiddleStageOffset = halfSpan - 1u;
    const bool useSharedTwiddles = stage <= cachedStages && cachedStages > 0u;
    const uint64_t *SharkRestrict twiddleBaseForStage =
        useSharedTwiddles ? sharedTwiddles + twiddleStageOffset : stageTwiddles + twiddleStageOffset;
    const uint32_t tid = block.thread_index().x;
    const uint32_t step = block.size();
    const uint32_t totalPairs = len >> 1u;

    for (uint32_t pair = tid; pair < totalPairs; pair += step) {
        const uint32_t group = pair / halfSpan;
        const uint32_t j = pair - group * halfSpan;
        const uint32_t index0 = group * butterflySpan + j;
        const uint32_t index1 = index0 + halfSpan;
        const uint64_t twiddle = twiddleBaseForStage[j];

        const uint64_t upperA = sharedDataA[index0];
        const uint64_t lowerA = sharedDataA[index1];
        const uint64_t productA = MontgomeryMul(grid, block, debugCombo, lowerA, twiddle);
        outputA[outputBase + index0] = AddP(upperA, productA);
        outputA[outputBase + index1] = SubP(upperA, productA);

        const uint64_t upperB = sharedDataB[index0];
        const uint64_t lowerB = sharedDataB[index1];
        const uint64_t productB = MontgomeryMul(grid, block, debugCombo, lowerB, twiddle);
        outputB[outputBase + index0] = AddP(upperB, productB);
        outputB[outputBase + index1] = SubP(upperB, productB);

        if constexpr (Mode == Multiway::FourWay) {
            const uint64_t upperC = sharedDataC[index0];
            const uint64_t lowerC = sharedDataC[index1];
            const uint64_t productC = MontgomeryMul(grid, block, debugCombo, lowerC, twiddle);
            outputC[outputBase + index0] = AddP(upperC, productC);
            outputC[outputBase + index1] = SubP(upperC, productC);

            const uint64_t upperD = sharedDataD[index0];
            const uint64_t lowerD = sharedDataD[index1];
            const uint64_t productD = MontgomeryMul(grid, block, debugCombo, lowerD, twiddle);
            outputD[outputBase + index0] = AddP(upperD, productD);
            outputD[outputBase + index1] = SubP(upperD, productD);
        }
    }
}

// -----------------------------------------------------------------------------
// Per-warp, per-stage micro-tile processor.
// Handles:
//   - Mode = OneWay / TwoWay / ThreeWay / FourWay / SevenWay
//   - microTileWidth = 4 (OneWay) or 2 (Two/Three/Four/SevenWay)
// Updates jChunkIndex, tasksRemaining, blockIndex, and blockDataBaseIndex.
// -----------------------------------------------------------------------------
template <class SharkFloatParams, Multiway Mode, int microTileWidth>
static __device__ SharkForceInlineReleaseOnly void
ProcessTile(cooperative_groups::grid_group &grid,
            cooperative_groups::thread_block &block,
            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
            uint64_t *SharkRestrict A,
            uint64_t *SharkRestrict B,
            uint64_t *SharkRestrict C,
            uint64_t *SharkRestrict D,
            const uint64_t *SharkRestrict stageTwiddlesForStage,
            const uint32_t halfSpan,
            const uint32_t warpSize,
            const uint32_t numJChunks,
            const uint32_t laneIndex,
            const uint32_t butterflySpan,
            // mutable state for this warp-range:
            uint32_t &blockIndex,
            uint32_t &jChunkIndex,
            size_t &tasksRemaining,
            uint32_t &blockDataBaseIndex,
            // SevenWay extra arrays (nullptr for other modes)
            uint64_t *SharkRestrict E = nullptr,
            uint64_t *SharkRestrict F = nullptr,
            uint64_t *SharkRestrict G = nullptr)
{
    // Tile cannot cross block boundary or our assigned range
    const uint32_t roomInBlock = numJChunks - jChunkIndex;
    const uint32_t span = static_cast<uint32_t>(min(tasksRemaining, static_cast<size_t>(roomInBlock)));

    const uint32_t tileWidth =
        (microTileWidth == 4) ? std::min<uint32_t>(4u, span) : std::min<uint32_t>(2u, span);

    // Helper: load A/B/C/D/E/F/G for a given jIndex
    auto loadABCD = [&](uint32_t jIndex,
                        bool &inRange,
                        uint32_t &idxUpper,
                        uint32_t &idxLower,
                        uint64_t &aUpper,
                        uint64_t &aLower,
                        uint64_t &bUpper,
                        uint64_t &bLower,
                        uint64_t &cUpper,
                        uint64_t &cLower,
                        uint64_t &dUpper,
                        uint64_t &dLower,
                        uint64_t &eUpper,
                        uint64_t &eLower,
                        uint64_t &fUpper,
                        uint64_t &fLower,
                        uint64_t &gUpper,
                        uint64_t &gLower) {
        inRange = (jIndex < halfSpan);
        if (!inRange)
            return;

        idxUpper = blockDataBaseIndex + jIndex;
        idxLower = idxUpper + halfSpan;

        aUpper = A[idxUpper];
        aLower = A[idxLower];

        if constexpr (Mode != Multiway::OneWay) {
            bUpper = B[idxUpper];
            bLower = B[idxLower];
            if constexpr (Mode == Multiway::ThreeWay || Mode == Multiway::FourWay ||
                          Mode == Multiway::SevenWay) {
                cUpper = C[idxUpper];
                cLower = C[idxLower];
            }
            if constexpr (Mode == Multiway::FourWay || Mode == Multiway::SevenWay) {
                dUpper = D[idxUpper];
                dLower = D[idxLower];
            }
            if constexpr (Mode == Multiway::SevenWay) {
                eUpper = E[idxUpper];
                eLower = E[idxLower];
                fUpper = F[idxUpper];
                fLower = F[idxLower];
                gUpper = G[idxUpper];
                gLower = G[idxLower];
            }
        }
    };

    // Helper: apply Cooley–Tukey butterfly:
    //   u' = u + t
    //   v' = u - t
    // with t = v * twiddle, where u = upper, v = lower.
    auto applyButterfly = [&](uint32_t idxUpper,
                              uint32_t idxLower,
                              uint64_t aUpper,
                              uint64_t aLower,
                              uint64_t bUpper,
                              uint64_t bLower,
                              uint64_t cUpper,
                              uint64_t cLower,
                              uint64_t dUpper,
                              uint64_t dLower,
                              uint64_t eUpper,
                              uint64_t eLower,
                              uint64_t fUpper,
                              uint64_t fLower,
                              uint64_t gUpper,
                              uint64_t gLower,
                              uint64_t twiddle) {
        if constexpr (Mode == Multiway::OneWay) {
            const uint64_t tA = MontgomeryMul(grid, block, debugCombo, aLower, twiddle);
            A[idxUpper] = AddP(aUpper, tA);
            A[idxLower] = SubP(aUpper, tA);
        } else if constexpr (Mode == Multiway::TwoWay) {
            const uint64_t tA = MontgomeryMul(grid, block, debugCombo, aLower, twiddle);
            const uint64_t tB = MontgomeryMul(grid, block, debugCombo, bLower, twiddle);
            A[idxUpper] = AddP(aUpper, tA);
            A[idxLower] = SubP(aUpper, tA);
            B[idxUpper] = AddP(bUpper, tB);
            B[idxLower] = SubP(bUpper, tB);
        } else if constexpr (Mode == Multiway::ThreeWay) {
            const uint64_t tA = MontgomeryMul(grid, block, debugCombo, aLower, twiddle);
            const uint64_t tB = MontgomeryMul(grid, block, debugCombo, bLower, twiddle);
            const uint64_t tC = MontgomeryMul(grid, block, debugCombo, cLower, twiddle);
            A[idxUpper] = AddP(aUpper, tA);
            A[idxLower] = SubP(aUpper, tA);
            B[idxUpper] = AddP(bUpper, tB);
            B[idxLower] = SubP(bUpper, tB);
            C[idxUpper] = AddP(cUpper, tC);
            C[idxLower] = SubP(cUpper, tC);
        } else if constexpr (Mode == Multiway::FourWay) {
            const uint64_t tA = MontgomeryMul(grid, block, debugCombo, aLower, twiddle);
            const uint64_t tB = MontgomeryMul(grid, block, debugCombo, bLower, twiddle);
            const uint64_t tC = MontgomeryMul(grid, block, debugCombo, cLower, twiddle);
            const uint64_t tD = MontgomeryMul(grid, block, debugCombo, dLower, twiddle);
            A[idxUpper] = AddP(aUpper, tA);
            A[idxLower] = SubP(aUpper, tA);
            B[idxUpper] = AddP(bUpper, tB);
            B[idxLower] = SubP(bUpper, tB);
            C[idxUpper] = AddP(cUpper, tC);
            C[idxLower] = SubP(cUpper, tC);
            D[idxUpper] = AddP(dUpper, tD);
            D[idxLower] = SubP(dUpper, tD);
        } else { // SevenWay
            const uint64_t tA = MontgomeryMul(grid, block, debugCombo, aLower, twiddle);
            const uint64_t tB = MontgomeryMul(grid, block, debugCombo, bLower, twiddle);
            const uint64_t tC = MontgomeryMul(grid, block, debugCombo, cLower, twiddle);
            const uint64_t tD = MontgomeryMul(grid, block, debugCombo, dLower, twiddle);
            const uint64_t tE = MontgomeryMul(grid, block, debugCombo, eLower, twiddle);
            const uint64_t tF = MontgomeryMul(grid, block, debugCombo, fLower, twiddle);
            const uint64_t tG = MontgomeryMul(grid, block, debugCombo, gLower, twiddle);
            A[idxUpper] = AddP(aUpper, tA);
            A[idxLower] = SubP(aUpper, tA);
            B[idxUpper] = AddP(bUpper, tB);
            B[idxLower] = SubP(bUpper, tB);
            C[idxUpper] = AddP(cUpper, tC);
            C[idxLower] = SubP(cUpper, tC);
            D[idxUpper] = AddP(dUpper, tD);
            D[idxLower] = SubP(dUpper, tD);
            E[idxUpper] = AddP(eUpper, tE);
            E[idxLower] = SubP(eUpper, tE);
            F[idxUpper] = AddP(fUpper, tF);
            F[idxLower] = SubP(fUpper, tF);
            G[idxUpper] = AddP(gUpper, tG);
            G[idxLower] = SubP(gUpper, tG);
        }
    };

    auto loadTwiddlePrecomputed = [&](uint32_t jIndex, bool inRange) -> uint64_t {
        if (!inRange)
            return 0;
        return stageTwiddlesForStage[jIndex];
    };

    // ===== position 0 =====
    const uint32_t jIndex0 = laneIndex + jChunkIndex * warpSize;

    bool inRange0 = false;
    uint32_t indexUpper0 = 0, indexLower0 = 0;
    uint64_t aUpper0 = 0, aLower0 = 0;
    uint64_t bUpper0 = 0, bLower0 = 0;
    uint64_t cUpper0 = 0, cLower0 = 0;
    uint64_t dUpper0 = 0, dLower0 = 0;
    uint64_t eUpper0 = 0, eLower0 = 0;
    uint64_t fUpper0 = 0, fLower0 = 0;
    uint64_t gUpper0 = 0, gLower0 = 0;

    loadABCD(jIndex0,
             inRange0,
             indexUpper0,
             indexLower0,
             aUpper0,
             aLower0,
             bUpper0,
             bLower0,
             cUpper0,
             cLower0,
             dUpper0,
             dLower0,
             eUpper0,
             eLower0,
             fUpper0,
             fLower0,
             gUpper0,
             gLower0);

    uint64_t twiddle0 = 0;
    if (inRange0) {
        twiddle0 = loadTwiddlePrecomputed(jIndex0, /*inRange=*/true);
    }

    // ===== position 1 (if any) =====
    bool inRange1 = false;
    uint32_t indexUpper1 = 0, indexLower1 = 0;
    uint64_t aUpper1 = 0, aLower1 = 0;
    uint64_t bUpper1 = 0, bLower1 = 0;
    uint64_t cUpper1 = 0, cLower1 = 0;
    uint64_t dUpper1 = 0, dLower1 = 0;
    uint64_t eUpper1 = 0, eLower1 = 0;
    uint64_t fUpper1 = 0, fLower1 = 0;
    uint64_t gUpper1 = 0, gLower1 = 0;
    uint64_t twiddle1 = 0;

    if (tileWidth >= 2) {
        const uint32_t jIndex1 = jIndex0 + warpSize;

        loadABCD(jIndex1,
                 inRange1,
                 indexUpper1,
                 indexLower1,
                 aUpper1,
                 aLower1,
                 bUpper1,
                 bLower1,
                 cUpper1,
                 cLower1,
                 dUpper1,
                 dLower1,
                 eUpper1,
                 eLower1,
                 fUpper1,
                 fLower1,
                 gUpper1,
                 gLower1);

        if (inRange1) {
            twiddle1 = loadTwiddlePrecomputed(jIndex1, /*inRange=*/true);
        }
    }

    // ===== position 2/3 (OneWay only) =====
    bool inRange2 = false, inRange3 = false;
    uint32_t indexUpper2 = 0, indexLower2 = 0;
    uint64_t aUpper2 = 0, aLower2 = 0;
    uint64_t bUpper2 = 0, bLower2 = 0;
    uint64_t cUpper2 = 0, cLower2 = 0;
    uint64_t dUpper2 = 0, dLower2 = 0;
    uint64_t eUpper2 = 0, eLower2 = 0;
    uint64_t fUpper2 = 0, fLower2 = 0;
    uint64_t gUpper2 = 0, gLower2 = 0;
    uint32_t indexUpper3 = 0, indexLower3 = 0;
    uint64_t aUpper3 = 0, aLower3 = 0;
    uint64_t bUpper3 = 0, bLower3 = 0;
    uint64_t cUpper3 = 0, cLower3 = 0;
    uint64_t dUpper3 = 0, dLower3 = 0;
    uint64_t eUpper3 = 0, eLower3 = 0;
    uint64_t fUpper3 = 0, fLower3 = 0;
    uint64_t gUpper3 = 0, gLower3 = 0;
    uint64_t twiddle2 = 0, twiddle3 = 0;

    if constexpr (microTileWidth == 4) {
        if (tileWidth >= 3) {
            const uint32_t jIndex2 = jIndex0 + 2u * warpSize;
            loadABCD(jIndex2,
                     inRange2,
                     indexUpper2,
                     indexLower2,
                     aUpper2,
                     aLower2,
                     bUpper2,
                     bLower2,
                     cUpper2,
                     cLower2,
                     dUpper2,
                     dLower2,
                     eUpper2,
                     eLower2,
                     fUpper2,
                     fLower2,
                     gUpper2,
                     gLower2);

            if (inRange2) {
                twiddle2 = loadTwiddlePrecomputed(jIndex2, /*inRange=*/true);
            }
        }
        if (tileWidth >= 4) {
            const uint32_t jIndex3 = jIndex0 + 3u * warpSize;
            loadABCD(jIndex3,
                     inRange3,
                     indexUpper3,
                     indexLower3,
                     aUpper3,
                     aLower3,
                     bUpper3,
                     bLower3,
                     cUpper3,
                     cLower3,
                     dUpper3,
                     dLower3,
                     eUpper3,
                     eLower3,
                     fUpper3,
                     fLower3,
                     gUpper3,
                     gLower3);

            if (inRange3) {
                twiddle3 = loadTwiddlePrecomputed(jIndex3, /*inRange=*/true);
            }
        }
    }

    // ---- compute/store: position 0 ----
    if (inRange0) {
        applyButterfly(indexUpper0,
                       indexLower0,
                       aUpper0,
                       aLower0,
                       bUpper0,
                       bLower0,
                       cUpper0,
                       cLower0,
                       dUpper0,
                       dLower0,
                       eUpper0,
                       eLower0,
                       fUpper0,
                       fLower0,
                       gUpper0,
                       gLower0,
                       twiddle0);
    }

    // ---- compute/store: position 1 ----
    if (tileWidth >= 2 && inRange1) {
        applyButterfly(indexUpper1,
                       indexLower1,
                       aUpper1,
                       aLower1,
                       bUpper1,
                       bLower1,
                       cUpper1,
                       cLower1,
                       dUpper1,
                       dLower1,
                       eUpper1,
                       eLower1,
                       fUpper1,
                       fLower1,
                       gUpper1,
                       gLower1,
                       twiddle1);
    }

    // ---- compute/store: positions 2 & 3 (OneWay only) ----
    if constexpr (microTileWidth == 4) {
        if (tileWidth >= 3 && inRange2) {
            applyButterfly(indexUpper2,
                           indexLower2,
                           aUpper2,
                           aLower2,
                           bUpper2,
                           bLower2,
                           cUpper2,
                           cLower2,
                           dUpper2,
                           dLower2,
                           eUpper2,
                           eLower2,
                           fUpper2,
                           fLower2,
                           gUpper2,
                           gLower2,
                           twiddle2);
        }
        if (tileWidth >= 4 && inRange3) {
            applyButterfly(indexUpper3,
                           indexLower3,
                           aUpper3,
                           aLower3,
                           bUpper3,
                           bLower3,
                           cUpper3,
                           cLower3,
                           dUpper3,
                           dLower3,
                           eUpper3,
                           eLower3,
                           fUpper3,
                           fLower3,
                           gUpper3,
                           gLower3,
                           twiddle3);
        }
    }

    // ---- advance within block by 'tileWidth' and update state ----
    jChunkIndex += tileWidth;
    tasksRemaining -= tileWidth;

    if (jChunkIndex == numJChunks) {
        // wrap to next block
        jChunkIndex = 0;
        blockIndex += 1;
        blockDataBaseIndex += butterflySpan;
    }
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
StoreRadix2Butterfly(cooperative_groups::grid_group &grid,
                     cooperative_groups::thread_block &block,
                     DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                     uint64_t *SharkRestrict data,
                     uint32_t upperIndex,
                     uint32_t lowerIndex,
                     uint64_t upper,
                     uint64_t lower,
                     uint64_t twiddle)
{
    const uint64_t product = MontgomeryMul(grid, block, debugCombo, lower, twiddle);
    data[upperIndex] = AddP(upper, product);
    data[lowerIndex] = SubP(upper, product);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
StoreRadix2DIFButterfly(cooperative_groups::grid_group &grid,
                        cooperative_groups::thread_block &block,
                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                        uint64_t *SharkRestrict data,
                        uint32_t upperIndex,
                        uint32_t lowerIndex,
                        uint64_t upper,
                        uint64_t lower,
                        uint64_t twiddle)
{
    // Unlike the DIT butterfly above, forward DIF applies the twiddle after subtraction.
    data[upperIndex] = AddP(upper, lower);
    data[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upper, lower), twiddle);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
StoreRadix4StagePair(cooperative_groups::grid_group &grid,
                     cooperative_groups::thread_block &block,
                     DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                     uint64_t *SharkRestrict data,
                     uint32_t index0,
                     uint32_t index1,
                     uint32_t index2,
                     uint32_t index3,
                     uint64_t value0,
                     uint64_t value1,
                     uint64_t value2,
                     uint64_t value3,
                     uint64_t firstStageTwiddle,
                     uint64_t secondStageTwiddle0,
                     uint64_t secondStageTwiddle1)
{
    const uint64_t firstProduct0 = MontgomeryMul(grid, block, debugCombo, value1, firstStageTwiddle);
    const uint64_t firstProduct1 = MontgomeryMul(grid, block, debugCombo, value3, firstStageTwiddle);
    const uint64_t firstValue0 = AddP(value0, firstProduct0);
    const uint64_t firstValue1 = SubP(value0, firstProduct0);
    const uint64_t firstValue2 = AddP(value2, firstProduct1);
    const uint64_t firstValue3 = SubP(value2, firstProduct1);

    const uint64_t secondProduct0 =
        MontgomeryMul(grid, block, debugCombo, firstValue2, secondStageTwiddle0);
    const uint64_t secondProduct1 =
        MontgomeryMul(grid, block, debugCombo, firstValue3, secondStageTwiddle1);

    data[index0] = AddP(firstValue0, secondProduct0);
    data[index2] = SubP(firstValue0, secondProduct0);
    data[index1] = AddP(firstValue1, secondProduct1);
    data[index3] = SubP(firstValue1, secondProduct1);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
StoreRadix4DIFStagePair(cooperative_groups::grid_group &grid,
                        cooperative_groups::thread_block &block,
                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                        uint64_t *SharkRestrict data,
                        uint32_t index0,
                        uint32_t index1,
                        uint32_t index2,
                        uint32_t index3,
                        uint64_t value0,
                        uint64_t value1,
                        uint64_t value2,
                        uint64_t value3,
                        uint64_t firstStageTwiddle0,
                        uint64_t firstStageTwiddle1,
                        uint64_t secondStageTwiddle)
{
    const uint64_t firstValue0 = AddP(value0, value2);
    const uint64_t firstValue1 = AddP(value1, value3);
    const uint64_t firstProduct0 =
        MontgomeryMul(grid, block, debugCombo, SubP(value0, value2), firstStageTwiddle0);
    const uint64_t firstProduct1 =
        MontgomeryMul(grid, block, debugCombo, SubP(value1, value3), firstStageTwiddle1);

    const uint64_t secondValue0 = AddP(firstValue0, firstValue1);
    const uint64_t secondValue1 =
        MontgomeryMul(grid, block, debugCombo, SubP(firstValue0, firstValue1), secondStageTwiddle);
    const uint64_t secondValue2 = AddP(firstProduct0, firstProduct1);
    const uint64_t secondValue3 =
        MontgomeryMul(grid, block, debugCombo, SubP(firstProduct0, firstProduct1), secondStageTwiddle);

    data[index0] = secondValue0;
    data[index1] = secondValue1;
    data[index2] = secondValue2;
    data[index3] = secondValue3;
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessRadix2DIFStage(cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      uint64_t *SharkRestrict A,
                      uint64_t *SharkRestrict B,
                      uint64_t *SharkRestrict C,
                      uint64_t *SharkRestrict D,
                      uint64_t *SharkRestrict E,
                      uint64_t *SharkRestrict F,
                      uint64_t *SharkRestrict G,
                      const uint64_t *SharkRestrict stageTwiddleTable,
                      uint32_t transformSize,
                      uint32_t stageIndex,
                      size_t globalThreadIndex,
                      size_t gridSize)
{
    const uint32_t butterflySpan = 1u << stageIndex;
    const uint32_t halfSpan = butterflySpan >> 1u;
    const uint32_t twiddleStageOffset = halfSpan - 1u;
    const size_t butterflyCount = static_cast<size_t>(transformSize) >> 1u;

    for (size_t task = globalThreadIndex; task < butterflyCount; task += gridSize) {
        const uint32_t blockIndex = static_cast<uint32_t>(task / halfSpan);
        const uint32_t jIndex = static_cast<uint32_t>(task - static_cast<size_t>(blockIndex) * halfSpan);
        const uint32_t upperIndex = blockIndex * butterflySpan + jIndex;
        const uint32_t lowerIndex = upperIndex + halfSpan;
        const uint64_t twiddle = stageTwiddleTable[twiddleStageOffset + jIndex];

        if constexpr (Mode == Multiway::OneWay) {
            const uint64_t upper = A[upperIndex];
            const uint64_t lower = A[lowerIndex];
            A[upperIndex] = AddP(upper, lower);
            A[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upper, lower), twiddle);
        } else if constexpr (Mode == Multiway::TwoWay) {
            const uint64_t upperA = A[upperIndex];
            const uint64_t lowerA = A[lowerIndex];
            const uint64_t upperB = B[upperIndex];
            const uint64_t lowerB = B[lowerIndex];
            A[upperIndex] = AddP(upperA, lowerA);
            A[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);
            B[upperIndex] = AddP(upperB, lowerB);
            B[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);
        } else if constexpr (Mode == Multiway::ThreeWay) {
            const uint64_t upperA = A[upperIndex];
            const uint64_t lowerA = A[lowerIndex];
            const uint64_t upperB = B[upperIndex];
            const uint64_t lowerB = B[lowerIndex];
            const uint64_t upperC = C[upperIndex];
            const uint64_t lowerC = C[lowerIndex];
            A[upperIndex] = AddP(upperA, lowerA);
            A[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);
            B[upperIndex] = AddP(upperB, lowerB);
            B[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);
            C[upperIndex] = AddP(upperC, lowerC);
            C[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperC, lowerC), twiddle);
        } else if constexpr (Mode == Multiway::FourWay) {
            const uint64_t upperA = A[upperIndex];
            const uint64_t lowerA = A[lowerIndex];
            const uint64_t upperB = B[upperIndex];
            const uint64_t lowerB = B[lowerIndex];
            const uint64_t upperC = C[upperIndex];
            const uint64_t lowerC = C[lowerIndex];
            const uint64_t upperD = D[upperIndex];
            const uint64_t lowerD = D[lowerIndex];
            A[upperIndex] = AddP(upperA, lowerA);
            A[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);
            B[upperIndex] = AddP(upperB, lowerB);
            B[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);
            C[upperIndex] = AddP(upperC, lowerC);
            C[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperC, lowerC), twiddle);
            D[upperIndex] = AddP(upperD, lowerD);
            D[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperD, lowerD), twiddle);
        } else {
            const uint64_t upperA = A[upperIndex];
            const uint64_t lowerA = A[lowerIndex];
            const uint64_t upperB = B[upperIndex];
            const uint64_t lowerB = B[lowerIndex];
            const uint64_t upperC = C[upperIndex];
            const uint64_t lowerC = C[lowerIndex];
            const uint64_t upperD = D[upperIndex];
            const uint64_t lowerD = D[lowerIndex];
            const uint64_t upperE = E[upperIndex];
            const uint64_t lowerE = E[lowerIndex];
            const uint64_t upperF = F[upperIndex];
            const uint64_t lowerF = F[lowerIndex];
            const uint64_t upperG = G[upperIndex];
            const uint64_t lowerG = G[lowerIndex];
            A[upperIndex] = AddP(upperA, lowerA);
            A[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperA, lowerA), twiddle);
            B[upperIndex] = AddP(upperB, lowerB);
            B[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperB, lowerB), twiddle);
            C[upperIndex] = AddP(upperC, lowerC);
            C[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperC, lowerC), twiddle);
            D[upperIndex] = AddP(upperD, lowerD);
            D[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperD, lowerD), twiddle);
            E[upperIndex] = AddP(upperE, lowerE);
            E[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperE, lowerE), twiddle);
            F[upperIndex] = AddP(upperF, lowerF);
            F[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperF, lowerF), twiddle);
            G[upperIndex] = AddP(upperG, lowerG);
            G[lowerIndex] = MontgomeryMul(grid, block, debugCombo, SubP(upperG, lowerG), twiddle);
        }
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ForwardDIFScalar(cooperative_groups::grid_group &grid,
                 cooperative_groups::thread_block &block,
                 DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                 uint64_t *SharkRestrict A,
                 uint64_t *SharkRestrict B,
                 uint64_t *SharkRestrict C,
                 uint64_t *SharkRestrict D,
                 uint64_t *SharkRestrict E,
                 uint64_t *SharkRestrict F,
                 uint64_t *SharkRestrict G,
                 const uint64_t *SharkRestrict stageTwiddleTable,
                 uint32_t transformSize,
                 uint32_t numStages,
                 size_t globalThreadIndex,
                 size_t gridSize)
{
    for (uint32_t stageIndex = numStages; stageIndex > 0u; --stageIndex) {
        ProcessRadix2DIFStage<SharkFloatParams, Mode>(grid,
                                                      block,
                                                      debugCombo,
                                                      A,
                                                      B,
                                                      C,
                                                      D,
                                                      E,
                                                      F,
                                                      G,
                                                      stageTwiddleTable,
                                                      transformSize,
                                                      stageIndex,
                                                      globalThreadIndex,
                                                      gridSize);
        grid.sync();
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessRadix4DIFStagePairPipelined(uint64_t *SharkRestrict sharedData,
                                   cooperative_groups::grid_group &grid,
                                   cooperative_groups::thread_block &block,
                                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                   uint64_t *SharkRestrict A,
                                   uint64_t *SharkRestrict B,
                                   uint64_t *SharkRestrict C,
                                   uint64_t *SharkRestrict D,
                                   const uint64_t *SharkRestrict stageTwiddleTable,
                                   uint32_t transformSize,
                                   uint32_t firstStageIndex,
                                   uint32_t warpIndex,
                                   uint32_t numWarpsGrid)
{
    static_assert(Mode != Multiway::SevenWay);

    namespace cg = cooperative_groups;

    constexpr uint32_t WarpSize = 32u;
    constexpr uint32_t PlanesPerPage = 4u;
    constexpr uint32_t PipelineSlots = 2u;
    constexpr uint32_t MaxWarpsPerBlock = 512u / WarpSize;
    constexpr size_t MaxPipelineBytes =
        PipelineSlots * MaxWarpsPerBlock * PlanesPerPage * WarpSize * sizeof(uint64_t);
    static_assert(MaxPipelineBytes == 32u * 1024u);

    const auto warp = cg::tiled_partition<WarpSize>(block);
    const uint32_t laneIndex = warp.thread_rank();
    const uint32_t localWarpIndex = block.thread_index().x / WarpSize;
    const uint32_t warpsPerBlock = block.size() / WarpSize;
    const uint32_t slotStride = warpsPerBlock * PlanesPerPage * WarpSize;
    uint64_t *SharkRestrict const warpPage0 = sharedData + localWarpIndex * PlanesPerPage * WarpSize;
    uint64_t *SharkRestrict const warpPage1 =
        sharedData + slotStride + localWarpIndex * PlanesPerPage * WarpSize;

    const uint32_t firstHalfSpan = 1u << (firstStageIndex - 1u);
    const uint32_t secondHalfSpan = firstHalfSpan >> 1u;
    const uint32_t combinedSpan = firstHalfSpan << 1u;
    const uint64_t *SharkRestrict const firstStageTwiddles = stageTwiddleTable + firstHalfSpan - 1u;
    const uint64_t *SharkRestrict const secondStageTwiddles = stageTwiddleTable + secondHalfSpan - 1u;
    const uint32_t numJChunks = secondHalfSpan / WarpSize;
    const uint32_t numBlocks = transformSize / combinedSpan;
    const size_t totalTasks = static_cast<size_t>(numBlocks) * numJChunks;
    const size_t tasksPerWarp = (totalTasks + numWarpsGrid - 1ull) / numWarpsGrid;
    const size_t warpTaskBegin = static_cast<size_t>(warpIndex) * tasksPerWarp;
    const size_t warpTaskEnd = min(totalTasks, warpTaskBegin + tasksPerWarp);

    if (warpTaskBegin >= warpTaskEnd)
        return;

    constexpr size_t PlaneBytes = WarpSize * sizeof(uint64_t);
    auto issuePage = [&](size_t taskIndex, uint64_t *SharkRestrict page) {
        const uint32_t blockIndex = static_cast<uint32_t>(taskIndex / numJChunks);
        const uint32_t jChunkIndex =
            static_cast<uint32_t>(taskIndex - static_cast<size_t>(blockIndex) * numJChunks);
        const uint32_t pageBase = blockIndex * combinedSpan + jChunkIndex * WarpSize;

        cg::memcpy_async(warp, page, A + pageBase, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(
            warp, page + WarpSize, A + pageBase + secondHalfSpan, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(warp,
                         page + 2u * WarpSize,
                         A + pageBase + firstHalfSpan,
                         cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(warp,
                         page + 3u * WarpSize,
                         A + pageBase + firstHalfSpan + secondHalfSpan,
                         cuda::aligned_size_t<16>(PlaneBytes));
    };

    auto processDirectArray = [&](uint64_t *SharkRestrict data,
                                  uint32_t index0,
                                  uint32_t index1,
                                  uint32_t index2,
                                  uint32_t index3,
                                  uint64_t firstTwiddle0,
                                  uint64_t firstTwiddle1,
                                  uint64_t secondTwiddle) {
        StoreRadix4DIFStagePair(grid,
                                block,
                                debugCombo,
                                data,
                                index0,
                                index1,
                                index2,
                                index3,
                                data[index0],
                                data[index1],
                                data[index2],
                                data[index3],
                                firstTwiddle0,
                                firstTwiddle1,
                                secondTwiddle);
    };

    uint32_t currentSlot = 0u;
    issuePage(warpTaskBegin, warpPage0);

    for (size_t taskIndex = warpTaskBegin; taskIndex < warpTaskEnd; ++taskIndex) {
        const uint32_t blockIndex = static_cast<uint32_t>(taskIndex / numJChunks);
        const uint32_t jChunkIndex =
            static_cast<uint32_t>(taskIndex - static_cast<size_t>(blockIndex) * numJChunks);
        const uint32_t jIndex = jChunkIndex * WarpSize + laneIndex;
        const uint32_t index0 = blockIndex * combinedSpan + jIndex;
        const uint32_t index1 = index0 + secondHalfSpan;
        const uint32_t index2 = index0 + firstHalfSpan;
        const uint32_t index3 = index2 + secondHalfSpan;
        const uint64_t firstTwiddle0 = firstStageTwiddles[jIndex];
        const uint64_t firstTwiddle1 = firstStageTwiddles[jIndex + secondHalfSpan];
        const uint64_t secondTwiddle = secondStageTwiddles[jIndex];

        if constexpr (Mode != Multiway::OneWay)
            processDirectArray(
                B, index0, index1, index2, index3, firstTwiddle0, firstTwiddle1, secondTwiddle);
        if constexpr (Mode == Multiway::ThreeWay || Mode == Multiway::FourWay)
            processDirectArray(
                C, index0, index1, index2, index3, firstTwiddle0, firstTwiddle1, secondTwiddle);
        if constexpr (Mode == Multiway::FourWay)
            processDirectArray(
                D, index0, index1, index2, index3, firstTwiddle0, firstTwiddle1, secondTwiddle);

        cg::wait(warp);

        const bool hasNextTask = taskIndex + 1u < warpTaskEnd;
        uint64_t *SharkRestrict const currentPage = currentSlot == 0u ? warpPage0 : warpPage1;
        if (hasNextTask) {
            uint64_t *SharkRestrict const nextPage = currentSlot == 0u ? warpPage1 : warpPage0;
            issuePage(taskIndex + 1u, nextPage);
        }

        StoreRadix4DIFStagePair(grid,
                                block,
                                debugCombo,
                                A,
                                index0,
                                index1,
                                index2,
                                index3,
                                currentPage[laneIndex],
                                currentPage[WarpSize + laneIndex],
                                currentPage[2u * WarpSize + laneIndex],
                                currentPage[3u * WarpSize + laneIndex],
                                firstTwiddle0,
                                firstTwiddle1,
                                secondTwiddle);
        currentSlot ^= 1u;
    }
}

// Pair two large radix-2 stages for the regular TwoWay/ThreeWay transforms. One array is staged
// through a four-plane per-warp page while the remaining arrays provide enough independent
// Montgomery work to cover the copy. Pairing the stages removes one complete global read/write pass
// and one grid barrier independently of how much copy latency is hidden.
template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessRadix4StagePairPipelined(uint64_t *SharkRestrict sharedData,
                                cooperative_groups::grid_group &grid,
                                cooperative_groups::thread_block &block,
                                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                uint64_t *SharkRestrict A,
                                uint64_t *SharkRestrict B,
                                uint64_t *SharkRestrict C,
                                const uint64_t *SharkRestrict stageTwiddleTable,
                                uint32_t transformSize,
                                uint32_t firstStageIndex,
                                uint32_t warpIndex,
                                uint32_t numWarpsGrid)
{
    static_assert(Mode == Multiway::TwoWay || Mode == Multiway::ThreeWay);

    namespace cg = cooperative_groups;
    constexpr uint32_t WarpSize = 32u;
    constexpr uint32_t PlanesPerPage = 4u;
    constexpr uint32_t PipelineSlots = 2u;
    constexpr uint32_t MaxWarpsPerBlock = 512u / WarpSize;
    constexpr size_t MaxPipelineBytes =
        PipelineSlots * MaxWarpsPerBlock * PlanesPerPage * WarpSize * sizeof(uint64_t);
    static_assert(MaxPipelineBytes == 32u * 1024u);

    const auto warp = cg::tiled_partition<WarpSize>(block);
    const uint32_t laneIndex = warp.thread_rank();
    const uint32_t localWarpIndex = block.thread_index().x / WarpSize;
    const uint32_t warpsPerBlock = block.size() / WarpSize;
    const uint32_t slotStride = warpsPerBlock * PlanesPerPage * WarpSize;
    uint64_t *SharkRestrict const warpPage0 = sharedData + localWarpIndex * PlanesPerPage * WarpSize;
    uint64_t *SharkRestrict const warpPage1 =
        sharedData + slotStride + localWarpIndex * PlanesPerPage * WarpSize;

    const uint32_t firstHalfSpan = 1u << (firstStageIndex - 1u);
    const uint32_t secondHalfSpan = firstHalfSpan << 1u;
    const uint32_t combinedSpan = secondHalfSpan << 1u;
    const uint64_t *SharkRestrict const firstStageTwiddles = stageTwiddleTable + firstHalfSpan - 1u;
    const uint64_t *SharkRestrict const secondStageTwiddles = stageTwiddleTable + secondHalfSpan - 1u;
    const uint32_t numJChunks = firstHalfSpan / WarpSize;
    const uint32_t numBlocks = transformSize / combinedSpan;
    const size_t totalTasks = static_cast<size_t>(numBlocks) * numJChunks;
    const size_t tasksPerWarp = (totalTasks + numWarpsGrid - 1ull) / numWarpsGrid;
    const size_t warpTaskBegin = static_cast<size_t>(warpIndex) * tasksPerWarp;
    const size_t warpTaskEnd = min(totalTasks, warpTaskBegin + tasksPerWarp);

    if (warpTaskBegin >= warpTaskEnd)
        return;

    constexpr size_t PlaneBytes = WarpSize * sizeof(uint64_t);
    auto issuePage = [&](size_t taskIndex, uint64_t *SharkRestrict page) {
        const uint32_t blockIndex = static_cast<uint32_t>(taskIndex / numJChunks);
        const uint32_t jChunkIndex =
            static_cast<uint32_t>(taskIndex - static_cast<size_t>(blockIndex) * numJChunks);
        const uint32_t pageBase = blockIndex * combinedSpan + jChunkIndex * WarpSize;

        cg::memcpy_async(warp, page, A + pageBase, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(
            warp, page + WarpSize, A + pageBase + firstHalfSpan, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(warp,
                         page + 2u * WarpSize,
                         A + pageBase + secondHalfSpan,
                         cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(warp,
                         page + 3u * WarpSize,
                         A + pageBase + secondHalfSpan + firstHalfSpan,
                         cuda::aligned_size_t<16>(PlaneBytes));
    };

    auto processDirectArray = [&](uint64_t *SharkRestrict data,
                                  uint32_t index0,
                                  uint32_t index1,
                                  uint32_t index2,
                                  uint32_t index3,
                                  uint64_t firstTwiddle,
                                  uint64_t secondTwiddle0,
                                  uint64_t secondTwiddle1) {
        const uint64_t value0 = data[index0];
        const uint64_t value1 = data[index1];
        const uint64_t value2 = data[index2];
        const uint64_t value3 = data[index3];
        StoreRadix4StagePair(grid,
                             block,
                             debugCombo,
                             data,
                             index0,
                             index1,
                             index2,
                             index3,
                             value0,
                             value1,
                             value2,
                             value3,
                             firstTwiddle,
                             secondTwiddle0,
                             secondTwiddle1);
    };

    uint32_t currentSlot = 0u;
    issuePage(warpTaskBegin, warpPage0);

    for (size_t taskIndex = warpTaskBegin; taskIndex < warpTaskEnd; ++taskIndex) {
        const uint32_t blockIndex = static_cast<uint32_t>(taskIndex / numJChunks);
        const uint32_t jChunkIndex =
            static_cast<uint32_t>(taskIndex - static_cast<size_t>(blockIndex) * numJChunks);
        const uint32_t jIndex = jChunkIndex * WarpSize + laneIndex;
        const uint32_t index0 = blockIndex * combinedSpan + jIndex;
        const uint32_t index1 = index0 + firstHalfSpan;
        const uint32_t index2 = index0 + secondHalfSpan;
        const uint32_t index3 = index2 + firstHalfSpan;
        const uint64_t firstTwiddle = firstStageTwiddles[jIndex];
        const uint64_t secondTwiddle0 = secondStageTwiddles[jIndex];
        const uint64_t secondTwiddle1 = secondStageTwiddles[jIndex + firstHalfSpan];

        processDirectArray(
            B, index0, index1, index2, index3, firstTwiddle, secondTwiddle0, secondTwiddle1);
        if constexpr (Mode == Multiway::ThreeWay) {
            processDirectArray(
                C, index0, index1, index2, index3, firstTwiddle, secondTwiddle0, secondTwiddle1);
        }

        cg::wait(warp);

        const bool hasNextTask = taskIndex + 1u < warpTaskEnd;
        uint64_t *SharkRestrict const currentPage = currentSlot == 0u ? warpPage0 : warpPage1;
        if (hasNextTask) {
            uint64_t *SharkRestrict const nextPage = currentSlot == 0u ? warpPage1 : warpPage0;
            issuePage(taskIndex + 1u, nextPage);
        }

        StoreRadix4StagePair(grid,
                             block,
                             debugCombo,
                             A,
                             index0,
                             index1,
                             index2,
                             index3,
                             currentPage[laneIndex],
                             currentPage[WarpSize + laneIndex],
                             currentPage[2u * WarpSize + laneIndex],
                             currentPage[3u * WarpSize + laneIndex],
                             firstTwiddle,
                             secondTwiddle0,
                             secondTwiddle1);
        currentSlot ^= 1u;
    }
}

// SevenWay keeps E/F/G in a six-plane double buffer. A/B/C/D are read directly and supply four
// independent Montgomery products while each page is moving from global to shared memory.
template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
ProcessRadix2StagePipelinedSevenWay(uint64_t *SharkRestrict sharedData,
                                    cooperative_groups::grid_group &grid,
                                    cooperative_groups::thread_block &block,
                                    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                    uint64_t *SharkRestrict A,
                                    uint64_t *SharkRestrict B,
                                    uint64_t *SharkRestrict C,
                                    uint64_t *SharkRestrict D,
                                    uint64_t *SharkRestrict E,
                                    uint64_t *SharkRestrict F,
                                    uint64_t *SharkRestrict G,
                                    const uint64_t *SharkRestrict stageTwiddles,
                                    uint32_t transformSize,
                                    uint32_t butterflySpan,
                                    uint32_t warpIndex,
                                    uint32_t numWarpsGrid)
{
    namespace cg = cooperative_groups;
    constexpr uint32_t WarpSize = 32u;
    constexpr uint32_t PlanesPerPage = 6u;
    constexpr uint32_t PipelineSlots = 2u;
    constexpr uint32_t MaxWarpsPerBlock = 512u / WarpSize;
    constexpr size_t MaxPipelineBytes =
        PipelineSlots * MaxWarpsPerBlock * PlanesPerPage * WarpSize * sizeof(uint64_t);
    static_assert(MaxPipelineBytes == 48u * 1024u);

    const auto warp = cg::tiled_partition<WarpSize>(block);
    const uint32_t laneIndex = warp.thread_rank();
    const uint32_t localWarpIndex = block.thread_index().x / WarpSize;
    const uint32_t warpsPerBlock = block.size() / WarpSize;
    const uint32_t slotStride = warpsPerBlock * PlanesPerPage * WarpSize;
    uint64_t *SharkRestrict const warpPage0 = sharedData + localWarpIndex * PlanesPerPage * WarpSize;
    uint64_t *SharkRestrict const warpPage1 =
        sharedData + slotStride + localWarpIndex * PlanesPerPage * WarpSize;

    const uint32_t halfSpan = butterflySpan >> 1u;
    const uint32_t numJChunks = halfSpan / WarpSize;
    const uint32_t numBlocks = transformSize / butterflySpan;
    const size_t totalTasks = static_cast<size_t>(numBlocks) * numJChunks;
    const size_t tasksPerWarp = (totalTasks + numWarpsGrid - 1ull) / numWarpsGrid;
    const size_t warpTaskBegin = static_cast<size_t>(warpIndex) * tasksPerWarp;
    const size_t warpTaskEnd = min(totalTasks, warpTaskBegin + tasksPerWarp);

    if (warpTaskBegin >= warpTaskEnd)
        return;

    constexpr size_t PlaneBytes = WarpSize * sizeof(uint64_t);
    auto issuePage = [&](size_t taskIndex, uint64_t *SharkRestrict page) {
        const uint32_t blockIndex = static_cast<uint32_t>(taskIndex / numJChunks);
        const uint32_t jChunkIndex =
            static_cast<uint32_t>(taskIndex - static_cast<size_t>(blockIndex) * numJChunks);
        const uint32_t upperBase = blockIndex * butterflySpan + jChunkIndex * WarpSize;
        const uint32_t lowerBase = upperBase + halfSpan;

        cg::memcpy_async(warp, page, E + upperBase, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(warp, page + WarpSize, E + lowerBase, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(
            warp, page + 2u * WarpSize, F + upperBase, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(
            warp, page + 3u * WarpSize, F + lowerBase, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(
            warp, page + 4u * WarpSize, G + upperBase, cuda::aligned_size_t<16>(PlaneBytes));
        cg::memcpy_async(
            warp, page + 5u * WarpSize, G + lowerBase, cuda::aligned_size_t<16>(PlaneBytes));
    };

    auto processDirectArray =
        [&](uint64_t *SharkRestrict data, uint32_t upperIndex, uint32_t lowerIndex, uint64_t twiddle) {
            const uint64_t upper = data[upperIndex];
            const uint64_t lower = data[lowerIndex];
            StoreRadix2Butterfly(
                grid, block, debugCombo, data, upperIndex, lowerIndex, upper, lower, twiddle);
        };

    uint32_t currentSlot = 0u;
    issuePage(warpTaskBegin, warpPage0);

    for (size_t taskIndex = warpTaskBegin; taskIndex < warpTaskEnd; ++taskIndex) {
        const uint32_t blockIndex = static_cast<uint32_t>(taskIndex / numJChunks);
        const uint32_t jChunkIndex =
            static_cast<uint32_t>(taskIndex - static_cast<size_t>(blockIndex) * numJChunks);
        const uint32_t jIndex = jChunkIndex * WarpSize + laneIndex;
        const uint32_t upperIndex = blockIndex * butterflySpan + jIndex;
        const uint32_t lowerIndex = upperIndex + halfSpan;
        const uint64_t twiddle = stageTwiddles[jIndex];

        processDirectArray(A, upperIndex, lowerIndex, twiddle);
        processDirectArray(B, upperIndex, lowerIndex, twiddle);
        processDirectArray(C, upperIndex, lowerIndex, twiddle);
        processDirectArray(D, upperIndex, lowerIndex, twiddle);

        cg::wait(warp);

        const bool hasNextTask = taskIndex + 1u < warpTaskEnd;
        uint64_t *SharkRestrict const currentPage = currentSlot == 0u ? warpPage0 : warpPage1;
        if (hasNextTask) {
            uint64_t *SharkRestrict const nextPage = currentSlot == 0u ? warpPage1 : warpPage0;
            issuePage(taskIndex + 1u, nextPage);
        }

        StoreRadix2Butterfly(grid,
                             block,
                             debugCombo,
                             E,
                             upperIndex,
                             lowerIndex,
                             currentPage[laneIndex],
                             currentPage[WarpSize + laneIndex],
                             twiddle);
        StoreRadix2Butterfly(grid,
                             block,
                             debugCombo,
                             F,
                             upperIndex,
                             lowerIndex,
                             currentPage[2u * WarpSize + laneIndex],
                             currentPage[3u * WarpSize + laneIndex],
                             twiddle);
        StoreRadix2Butterfly(grid,
                             block,
                             debugCombo,
                             G,
                             upperIndex,
                             lowerIndex,
                             currentPage[4u * WarpSize + laneIndex],
                             currentPage[5u * WarpSize + laneIndex],
                             twiddle);
        currentSlot ^= 1u;
    }
}

// -----------------------------------------------------------------------------
// Unified 1-way / 7-way radix-2 NTT with warp-strided twiddles,
// early shared-memory microkernel, and Phase-2 static contiguous striping.
// Multiway::OneWay   : operates on A only
// Multiway::TwoWay   : operates on A, B
// Multiway::ThreeWay : operates on A, B, C in lockstep
// Multiway::FourWay  : operates on A, B, C, D in lockstep
// Multiway::SevenWay : operates on A, B, C, D, E, F, G in lockstep
// -----------------------------------------------------------------------------
template <class SharkFloatParams, Multiway OneTwoThree, bool Inverse, bool DecimationInFrequency = false>
static __device__ SharkForceInlineReleaseOnly void
NTTRadix2GridStride(uint64_t *SharkRestrict sharedData,
                    cooperative_groups::grid_group &grid,
                    cooperative_groups::thread_block &block,
                    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                    uint64_t *SharkRestrict globalSync1,
                    uint64_t *SharkRestrict A,
                    uint64_t *SharkRestrict B,
                    uint64_t *SharkRestrict C,
                    uint64_t *SharkRestrict D,
                    const SharkNTT::RootTables &rootTables,
                    uint64_t *SharkRestrict E = nullptr,
                    uint64_t *SharkRestrict F = nullptr,
                    uint64_t *SharkRestrict G = nullptr)
{
    uint32_t transformSize = rootTables.N;
    uint32_t numStages = rootTables.stages;

    const uint64_t *SharkRestrict stageTwiddleTable; // flattened twiddle table

    if constexpr (!Inverse) {
        stageTwiddleTable = rootTables.stage_twiddles_fwd;
    } else {
        stageTwiddleTable = rootTables.stage_twiddles_inv;
    }

    constexpr auto TileSizeLog2 = 10u;
    constexpr uint32_t warpSize = 32u;

    const size_t gridSize = grid.size();
    const auto globalThreadIndex = block.thread_index().x + block.group_index().x * blockDim.x;
    const uint32_t laneIndex = static_cast<uint32_t>(globalThreadIndex & (warpSize - 1u));
    const uint32_t warpIndex = static_cast<uint32_t>(globalThreadIndex / warpSize);
    const uint32_t numWarpsGrid = static_cast<uint32_t>(gridSize / warpSize);

    if constexpr (DecimationInFrequency) {
        static_assert(!Inverse);
        constexpr bool useScalarForwardDIF = false;
        if constexpr (OneTwoThree == Multiway::SevenWay || useScalarForwardDIF) {
            ForwardDIFScalar<SharkFloatParams, OneTwoThree>(grid,
                                                            block,
                                                            debugCombo,
                                                            A,
                                                            B,
                                                            C,
                                                            D,
                                                            E,
                                                            F,
                                                            G,
                                                            stageTwiddleTable,
                                                            transformSize,
                                                            numStages,
                                                            static_cast<size_t>(globalThreadIndex),
                                                            gridSize);
            return;
        } else {
            const uint32_t smallStageCount = numStages < TileSizeLog2 ? numStages : TileSizeLog2;
            uint32_t stageIndex = numStages;
            while (stageIndex > smallStageCount + 1u) {
                ProcessRadix4DIFStagePairPipelined<SharkFloatParams, OneTwoThree>(sharedData,
                                                                                  grid,
                                                                                  block,
                                                                                  debugCombo,
                                                                                  A,
                                                                                  B,
                                                                                  C,
                                                                                  D,
                                                                                  stageTwiddleTable,
                                                                                  transformSize,
                                                                                  stageIndex,
                                                                                  warpIndex,
                                                                                  numWarpsGrid);
                grid.sync();
                stageIndex -= 2u;
            }

            if (stageIndex > smallStageCount) {
                ProcessRadix2DIFStage<SharkFloatParams, OneTwoThree>(
                    grid,
                    block,
                    debugCombo,
                    A,
                    B,
                    C,
                    D,
                    E,
                    F,
                    G,
                    stageTwiddleTable,
                    transformSize,
                    stageIndex,
                    static_cast<size_t>(globalThreadIndex),
                    gridSize);
                grid.sync();
            }

            if (smallStageCount > 0u) {
                SmallRadixPhase1DIFSM<SharkFloatParams, OneTwoThree, TileSizeLog2>(sharedData,
                                                                                   grid,
                                                                                   block,
                                                                                   debugCombo,
                                                                                   A,
                                                                                   B,
                                                                                   C,
                                                                                   D,
                                                                                   transformSize,
                                                                                   numStages,
                                                                                   stageTwiddleTable);
            }
        }
        return;
    }

    uint32_t firstLargeStage = 0;

    // Phase 1: small-radix microkernel
    if constexpr (OneTwoThree == Multiway::OneWay) {
        firstLargeStage =
            SmallRadixPhase1SM<SharkFloatParams, Multiway::OneWay, TileSizeLog2>(sharedData,
                                                                                 grid,
                                                                                 block,
                                                                                 debugCombo,
                                                                                 A,
                                                                                 nullptr,
                                                                                 nullptr,
                                                                                 nullptr,
                                                                                 transformSize,
                                                                                 numStages,
                                                                                 stageTwiddleTable);
    } else if constexpr (OneTwoThree == Multiway::TwoWay) {
        firstLargeStage =
            SmallRadixPhase1SM<SharkFloatParams, Multiway::TwoWay, TileSizeLog2>(sharedData,
                                                                                 grid,
                                                                                 block,
                                                                                 debugCombo,
                                                                                 A,
                                                                                 B,
                                                                                 nullptr,
                                                                                 nullptr,
                                                                                 transformSize,
                                                                                 numStages,
                                                                                 stageTwiddleTable);
    } else if constexpr (OneTwoThree == Multiway::ThreeWay) {
        firstLargeStage =
            SmallRadixPhase1SM<SharkFloatParams, Multiway::ThreeWay, TileSizeLog2>(sharedData,
                                                                                   grid,
                                                                                   block,
                                                                                   debugCombo,
                                                                                   A,
                                                                                   B,
                                                                                   C,
                                                                                   nullptr,
                                                                                   transformSize,
                                                                                   numStages,
                                                                                   stageTwiddleTable);
    } else if constexpr (OneTwoThree == Multiway::FourWay) {
        firstLargeStage =
            SmallRadixPhase1SM<SharkFloatParams, Multiway::FourWay, TileSizeLog2>(sharedData,
                                                                                  grid,
                                                                                  block,
                                                                                  debugCombo,
                                                                                  A,
                                                                                  B,
                                                                                  C,
                                                                                  D,
                                                                                  transformSize,
                                                                                  numStages,
                                                                                  stageTwiddleTable);
    } else if constexpr (OneTwoThree == Multiway::SevenWay) {
        // SevenWay: interleaved ThreeWay + FourWay per tile in a single call
        firstLargeStage =
            SmallRadixPhase1SM<SharkFloatParams, Multiway::SevenWay, TileSizeLog2>(sharedData,
                                                                                   grid,
                                                                                   block,
                                                                                   debugCombo,
                                                                                   A,
                                                                                   B,
                                                                                   C,
                                                                                   D,
                                                                                   transformSize,
                                                                                   numStages,
                                                                                   stageTwiddleTable,
                                                                                   E,
                                                                                   F,
                                                                                   G);
    }

    // =========================
    // Phase 2: static contiguous striping by warp (no atomics). TwoWay/ThreeWay pair stages into a
    // radix-4 pass; SevenWay pipelines three arrays through shared memory for each radix-2 pass.
    // =========================
    for (uint32_t stageIndex = firstLargeStage + 1; stageIndex <= numStages; ++stageIndex) {
        const uint32_t butterflySpan = 1u << stageIndex; // m
        const uint32_t halfSpan = butterflySpan >> 1;    // m/2

        // base into flattened stageTwiddleTable for this stage:
        // stage s has 'halfSpan' twiddles; they live at indices
        // [twiddleStageOffset .. twiddleStageOffset + halfSpan-1]
        // with twiddleStageOffset = 2^(s-1) - 1 = halfSpan - 1
        const uint32_t twiddleStageOffset = halfSpan - 1u;
        const uint64_t *SharkRestrict stageTwiddlesForStage = stageTwiddleTable + twiddleStageOffset;

        if constexpr (OneTwoThree == Multiway::TwoWay || OneTwoThree == Multiway::ThreeWay) {
            if (stageIndex < numStages) {
                ProcessRadix4StagePairPipelined<SharkFloatParams, OneTwoThree>(sharedData,
                                                                               grid,
                                                                               block,
                                                                               debugCombo,
                                                                               A,
                                                                               B,
                                                                               C,
                                                                               stageTwiddleTable,
                                                                               transformSize,
                                                                               stageIndex,
                                                                               warpIndex,
                                                                               numWarpsGrid);
                grid.sync();
                ++stageIndex;
                continue;
            }
        }

        if constexpr (OneTwoThree == Multiway::SevenWay) {
            ProcessRadix2StagePipelinedSevenWay(sharedData,
                                                grid,
                                                block,
                                                debugCombo,
                                                A,
                                                B,
                                                C,
                                                D,
                                                E,
                                                F,
                                                G,
                                                stageTwiddlesForStage,
                                                transformSize,
                                                butterflySpan,
                                                warpIndex,
                                                numWarpsGrid);
            grid.sync();
            continue;
        }

        const uint32_t numJChunks = (halfSpan + (warpSize - 1u)) / warpSize; // ceil(halfSpan/warpSize)

        const uint32_t numBlocksPerStage = transformSize / butterflySpan;
        const size_t totalTasks = static_cast<size_t>(numBlocksPerStage) *
                                  static_cast<size_t>(numJChunks); // == N/64, invariant in s

        // -------- Static contiguous partition: each warp gets one equal-sized range --------
        const size_t tasksPerWarp = (totalTasks + numWarpsGrid - 1ull) / numWarpsGrid; // ceil
        size_t warpTaskBegin = static_cast<size_t>(warpIndex) * tasksPerWarp;
        size_t warpTaskEnd = min(totalTasks, warpTaskBegin + tasksPerWarp);

        if (warpTaskBegin < warpTaskEnd) {
            // Decode the first ticket in our contiguous range
            uint32_t blockIndex = static_cast<uint32_t>(warpTaskBegin / numJChunks);
            uint32_t jChunkIndex =
                static_cast<uint32_t>(warpTaskBegin - static_cast<size_t>(blockIndex) * numJChunks);

            uint32_t blockDataBaseIndex = blockIndex * butterflySpan;
            size_t tasksRemaining = warpTaskEnd - warpTaskBegin;

            if constexpr (OneTwoThree != Multiway::SevenWay) {
                constexpr int microTileWidth = (OneTwoThree == Multiway::OneWay ? 4 : 2);
                while (tasksRemaining) {
                    ProcessTile<SharkFloatParams, OneTwoThree, microTileWidth>(grid,
                                                                               block,
                                                                               debugCombo,
                                                                               A,
                                                                               B,
                                                                               C,
                                                                               D,
                                                                               stageTwiddlesForStage,
                                                                               halfSpan,
                                                                               warpSize,
                                                                               numJChunks,
                                                                               laneIndex,
                                                                               butterflySpan,
                                                                               blockIndex,
                                                                               jChunkIndex,
                                                                               tasksRemaining,
                                                                               blockDataBaseIndex);
                }
            }
        }

        // One grid-wide barrier per stage (still required for correctness)
        grid.sync();
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ForwardDIFLargeStages(uint64_t *SharkRestrict sharedData,
                      cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      uint64_t *SharkRestrict A,
                      uint64_t *SharkRestrict B,
                      uint64_t *SharkRestrict C,
                      uint64_t *SharkRestrict D,
                      const SharkNTT::RootTables &rootTables,
                      uint32_t highestStageIndex)
{
    static_assert(Mode == Multiway::TwoWay || Mode == Multiway::FourWay);
    constexpr uint32_t TileSizeLog2 = 10u;
    constexpr uint32_t WarpSize = 32u;
    const uint32_t transformSize = rootTables.N;
    const uint32_t numStages = rootTables.stages;
    const uint64_t *SharkRestrict stageTwiddleTable = rootTables.stage_twiddles_fwd;
    const size_t gridSize = grid.size();
    const size_t globalThreadIndex = block.thread_index().x + block.group_index().x * blockDim.x;
    const uint32_t warpIndex = static_cast<uint32_t>(globalThreadIndex / WarpSize);
    const uint32_t numWarpsGrid = static_cast<uint32_t>(gridSize / WarpSize);
    const uint32_t smallStageCount = numStages < TileSizeLog2 ? numStages : TileSizeLog2;

    uint32_t stageIndex = highestStageIndex;
    while (stageIndex > smallStageCount + 1u) {
        ProcessRadix4DIFStagePairPipelined<SharkFloatParams, Mode>(sharedData,
                                                                   grid,
                                                                   block,
                                                                   debugCombo,
                                                                   A,
                                                                   B,
                                                                   C,
                                                                   D,
                                                                   stageTwiddleTable,
                                                                   transformSize,
                                                                   stageIndex,
                                                                   warpIndex,
                                                                   numWarpsGrid);
        grid.sync();
        stageIndex -= 2u;
    }

    if (stageIndex > smallStageCount) {
        ProcessRadix2DIFStage<SharkFloatParams, Mode>(grid,
                                                      block,
                                                      debugCombo,
                                                      A,
                                                      B,
                                                      C,
                                                      D,
                                                      nullptr,
                                                      nullptr,
                                                      nullptr,
                                                      stageTwiddleTable,
                                                      transformSize,
                                                      stageIndex,
                                                      globalThreadIndex,
                                                      gridSize);
        grid.sync();
    }
}

template <class SharkFloatParams, Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
InverseDITLargeStages(uint64_t *SharkRestrict sharedData,
                      cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      uint64_t *SharkRestrict A,
                      uint64_t *SharkRestrict B,
                      uint64_t *SharkRestrict C,
                      uint64_t *SharkRestrict D,
                      const SharkNTT::RootTables &rootTables)
{
    static_assert(Mode == Multiway::TwoWay || Mode == Multiway::FourWay);
    constexpr uint32_t TileSizeLog2 = 10u;
    constexpr uint32_t WarpSize = 32u;
    const uint32_t transformSize = rootTables.N;
    const uint32_t numStages = rootTables.stages;
    const uint64_t *SharkRestrict stageTwiddleTable = rootTables.stage_twiddles_inv;
    const size_t gridSize = grid.size();
    const size_t globalThreadIndex = block.thread_index().x + block.group_index().x * blockDim.x;
    const uint32_t laneIndex = static_cast<uint32_t>(globalThreadIndex & (WarpSize - 1u));
    const uint32_t warpIndex = static_cast<uint32_t>(globalThreadIndex / WarpSize);
    const uint32_t numWarpsGrid = static_cast<uint32_t>(gridSize / WarpSize);
    const uint32_t firstLargeStage = numStages < TileSizeLog2 ? numStages : TileSizeLog2;

    for (uint32_t stageIndex = firstLargeStage + 1u; stageIndex <= numStages; ++stageIndex) {
        const uint32_t butterflySpan = 1u << stageIndex;
        const uint32_t halfSpan = butterflySpan >> 1u;
        const uint32_t twiddleStageOffset = halfSpan - 1u;
        const uint64_t *SharkRestrict stageTwiddlesForStage = stageTwiddleTable + twiddleStageOffset;

        if constexpr (Mode == Multiway::TwoWay) {
            if (stageIndex < numStages) {
                ProcessRadix4StagePairPipelined<SharkFloatParams, Mode>(sharedData,
                                                                        grid,
                                                                        block,
                                                                        debugCombo,
                                                                        A,
                                                                        B,
                                                                        C,
                                                                        stageTwiddleTable,
                                                                        transformSize,
                                                                        stageIndex,
                                                                        warpIndex,
                                                                        numWarpsGrid);
                grid.sync();
                ++stageIndex;
                continue;
            }
        }

        const uint32_t numJChunks = (halfSpan + (WarpSize - 1u)) / WarpSize;
        const uint32_t numBlocksPerStage = transformSize / butterflySpan;
        const size_t totalTasks = static_cast<size_t>(numBlocksPerStage) * numJChunks;
        const size_t tasksPerWarp = (totalTasks + numWarpsGrid - 1ull) / numWarpsGrid;
        size_t warpTaskBegin = static_cast<size_t>(warpIndex) * tasksPerWarp;
        size_t warpTaskEnd = min(totalTasks, warpTaskBegin + tasksPerWarp);

        if (warpTaskBegin < warpTaskEnd) {
            uint32_t blockIndex = static_cast<uint32_t>(warpTaskBegin / numJChunks);
            uint32_t jChunkIndex =
                static_cast<uint32_t>(warpTaskBegin - static_cast<size_t>(blockIndex) * numJChunks);
            uint32_t blockDataBaseIndex = blockIndex * butterflySpan;
            size_t tasksRemaining = warpTaskEnd - warpTaskBegin;
            while (tasksRemaining) {
                ProcessTile<SharkFloatParams, Mode, 2>(grid,
                                                       block,
                                                       debugCombo,
                                                       A,
                                                       B,
                                                       C,
                                                       D,
                                                       stageTwiddlesForStage,
                                                       halfSpan,
                                                       WarpSize,
                                                       numJChunks,
                                                       laneIndex,
                                                       butterflySpan,
                                                       blockIndex,
                                                       jChunkIndex,
                                                       tasksRemaining,
                                                       blockDataBaseIndex);
            }
        }
        grid.sync();
    }

    // Publish the preceding fused small-stage output even when this transform has no
    // large-stage loop.  Callers can therefore rely on this function as the inverse
    // transform's completion barrier in every supported transform-size tier.
    if (firstLargeStage == numStages)
        grid.sync();
}

//==================================================================================================
//                       Pack (base-2^b) and Unpack (to Final128)
//==================================================================================================

} // namespace NTT

#if defined(_DEBUG) || defined(__CUDACC_DEBUG__)
static __device__ SharkForceInlineReleaseOnly void
MattsCudaAssert(bool cond)
{
    if (!cond) {
        //  asm("brkpt;");
        for (;;)
            ;
    }
}
#else
static __device__ SharkForceInlineReleaseOnly void
MattsCudaAssert(bool)
{
    // no-op in release builds
}
#endif

struct FusedTerm {
    bool IsZero;
    int32_t Exponent;
};

static __device__ bool
IsLeader(const cooperative_groups::thread_block &block)
{
    return block.group_index().x == 0 && block.thread_index().x == 0;
}

static __device__ uint32_t
GridThreadRank(const cooperative_groups::thread_block &block)
{
    return block.thread_index().x + block.group_index().x * blockDim.x;
}

template <class SharkFloatParams, class ArrayType>
__device__ void
StoreReferenceDebugState(DebugState<SharkFloatParams> *SharkRestrict debugStates,
                         cooperative_groups::grid_group &grid,
                         cooperative_groups::thread_block &block,
                         DebugStatePurpose purpose,
                         const ArrayType *SharkRestrict arrayToChecksum,
                         size_t arraySize)
{
    if constexpr (HpShark::DebugChecksums) {
        grid.sync();
        StoreCurrentDebugState<SharkFloatParams, ArrayType>(
            debugStates, grid, block, purpose, arrayToChecksum, arraySize);
        grid.sync();
    }
}

template <class SharkFloatParams, class ArrayType>
__device__ void
StoreReferenceDebugStateBatch(DebugState<SharkFloatParams> *SharkRestrict debugStates,
                              cooperative_groups::grid_group &grid,
                              cooperative_groups::thread_block &block,
                              DebugStatePurpose purpose0,
                              const ArrayType *SharkRestrict array0,
                              DebugStatePurpose purpose1,
                              const ArrayType *SharkRestrict array1,
                              size_t arraySize)
{
    if constexpr (HpShark::DebugChecksums) {
        grid.sync();
        StoreCurrentDebugState<SharkFloatParams, ArrayType>(
            debugStates, grid, block, purpose0, array0, arraySize);
        StoreCurrentDebugState<SharkFloatParams, ArrayType>(
            debugStates, grid, block, purpose1, array1, arraySize);
        grid.sync();
    }
}

template <class SharkFloatParams, class ArrayType>
__device__ void
StoreReferenceDebugStateBatch(DebugState<SharkFloatParams> *SharkRestrict debugStates,
                              cooperative_groups::grid_group &grid,
                              cooperative_groups::thread_block &block,
                              DebugStatePurpose purpose0,
                              const ArrayType *SharkRestrict array0,
                              DebugStatePurpose purpose1,
                              const ArrayType *SharkRestrict array1,
                              DebugStatePurpose purpose2,
                              const ArrayType *SharkRestrict array2,
                              DebugStatePurpose purpose3,
                              const ArrayType *SharkRestrict array3,
                              size_t arraySize)
{
    if constexpr (HpShark::DebugChecksums) {
        grid.sync();
        StoreCurrentDebugState<SharkFloatParams, ArrayType>(
            debugStates, grid, block, purpose0, array0, arraySize);
        StoreCurrentDebugState<SharkFloatParams, ArrayType>(
            debugStates, grid, block, purpose1, array1, arraySize);
        StoreCurrentDebugState<SharkFloatParams, ArrayType>(
            debugStates, grid, block, purpose2, array2, arraySize);
        StoreCurrentDebugState<SharkFloatParams, ArrayType>(
            debugStates, grid, block, purpose3, array3, arraySize);
        grid.sync();
    }
}

template <class SharkFloatParams>
__device__ void
StoreReferenceDebugValueBatch(DebugState<SharkFloatParams> *SharkRestrict debugStates,
                              cooperative_groups::grid_group &grid,
                              cooperative_groups::thread_block &block,
                              DebugStatePurpose purpose0,
                              const HpSharkFloat<SharkFloatParams> &value0,
                              DebugStatePurpose purpose1,
                              const HpSharkFloat<SharkFloatParams> &value1)
{
    if constexpr (HpShark::DebugChecksums) {
        grid.sync();
        StoreCurrentDebugValue<SharkFloatParams>(debugStates, grid, block, purpose0, value0);
        StoreCurrentDebugValue<SharkFloatParams>(debugStates, grid, block, purpose1, value1);
        grid.sync();
    }
}

template <class SharkFloatParams>
__device__ void
StoreReferenceDebugValueBatch(DebugState<SharkFloatParams> *SharkRestrict debugStates,
                              cooperative_groups::grid_group &grid,
                              cooperative_groups::thread_block &block,
                              DebugStatePurpose purpose0,
                              const HpSharkFloat<SharkFloatParams> &value0,
                              DebugStatePurpose purpose1,
                              const HpSharkFloat<SharkFloatParams> &value1,
                              DebugStatePurpose purpose2,
                              const HpSharkFloat<SharkFloatParams> &value2,
                              DebugStatePurpose purpose3,
                              const HpSharkFloat<SharkFloatParams> &value3)
{
    if constexpr (HpShark::DebugChecksums) {
        grid.sync();
        StoreCurrentDebugValue<SharkFloatParams>(debugStates, grid, block, purpose0, value0);
        StoreCurrentDebugValue<SharkFloatParams>(debugStates, grid, block, purpose1, value1);
        StoreCurrentDebugValue<SharkFloatParams>(debugStates, grid, block, purpose2, value2);
        StoreCurrentDebugValue<SharkFloatParams>(debugStates, grid, block, purpose3, value3);
        grid.sync();
    }
}

static __device__ uint64_t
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

static __device__ uint32_t
CountTrailingZeros(uint32_t value)
{
    MattsCudaAssert(value != 0u);
    return static_cast<uint32_t>(__ffs(static_cast<int>(value)) - 1);
}

static __device__ uint64_t
AddPSerial(uint64_t a, uint64_t b)
{
    const uint64_t sum = a + b;
    return (sum < a || sum >= SharkNTT::MagicPrime) ? sum - SharkNTT::MagicPrime : sum;
}

static __device__ uint64_t
SubPSerial(uint64_t a, uint64_t b)
{
    return (a >= b) ? a - b : a + SharkNTT::MagicPrime - b;
}

template <class SharkFloatParams>
__device__ bool
IsZero(const HpSharkFloat<SharkFloatParams> &value)
{
    // reference kernel finalization keeps every nonzero value normalized to the high bit of the top
    // limb.
    const uint32_t top = value.Digits[SharkFloatParams::GlobalNumUint32 - 1];
    MattsCudaAssert(top == 0u || (top & 0x8000'0000u) != 0u);
    return top == 0u;
}

template <class SharkFloatParams>
__device__ void
SetZeroDigits(cooperative_groups::grid_group &grid,
              cooperative_groups::thread_block &block,
              HpSharkFloat<SharkFloatParams> *SharkRestrict output)
{
    constexpr uint32_t DigitCount = SharkFloatParams::GlobalNumUint32;
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t digitIndex = GridThreadRank(block); digitIndex < DigitCount; digitIndex += gridSize) {
        output->Digits[digitIndex] = 0u;
    }
}

template <class SharkFloatParams>
__device__ void
SetZeroMetadata(cooperative_groups::thread_block &block,
                HpSharkFloat<SharkFloatParams> *SharkRestrict output)
{
    if (IsLeader(block)) {
        output->Exponent = -100'000'000;
        output->SetNegative(false);
    }
}

template <class SharkFloatParams>
__device__ void
SetZeroBatch(cooperative_groups::grid_group &grid,
             cooperative_groups::thread_block &block,
             HpSharkFloat<SharkFloatParams> *SharkRestrict output0,
             HpSharkFloat<SharkFloatParams> *SharkRestrict output1)
{
    SetZeroDigits(grid, block, output0);
    SetZeroDigits(grid, block, output1);
    SetZeroMetadata(block, output0);
    SetZeroMetadata(block, output1);
}

template <class SharkFloatParams>
__device__ void
SetZeroBatch(cooperative_groups::grid_group &grid,
             cooperative_groups::thread_block &block,
             HpSharkFloat<SharkFloatParams> *SharkRestrict output0,
             HpSharkFloat<SharkFloatParams> *SharkRestrict output1,
             HpSharkFloat<SharkFloatParams> *SharkRestrict output2,
             HpSharkFloat<SharkFloatParams> *SharkRestrict output3)
{
    SetZeroDigits(grid, block, output0);
    SetZeroDigits(grid, block, output1);
    SetZeroDigits(grid, block, output2);
    SetZeroDigits(grid, block, output3);
    SetZeroMetadata(block, output0);
    SetZeroMetadata(block, output1);
    SetZeroMetadata(block, output2);
    SetZeroMetadata(block, output3);
}

template <class SharkFloatParams>
__device__ typename SharkFloatParams::Float
ToNormalizedHDRFloat(const HpSharkFloat<SharkFloatParams> &value)
{
    using SubType = typename SharkFloatParams::SubType;
    using Hdr = typename SharkFloatParams::Float;
    constexpr int TopIndex = SharkFloatParams::GlobalNumUint32 - 1;
    constexpr int MsbInWindow = 63;
    constexpr int32_t MantissaExponent = TopIndex * 32 + 31;

    const uint32_t high = value.Digits[TopIndex];
    if (high == 0u)
        return Hdr{};

    MattsCudaAssert((high & 0x8000'0000u) != 0u);
    const uint32_t low = TopIndex > 0 ? value.Digits[TopIndex - 1] : 0u;
    const uint64_t window = (static_cast<uint64_t>(high) << 32u) | low;
    const int32_t finalExponent = MantissaExponent + value.Exponent;

    if constexpr (std::is_same_v<SubType, CudaDblflt<dblflt>>) {
        double mantissa = static_cast<double>(window) / static_cast<double>(1ull << MsbInWindow);
        if (value.GetNegative())
            mantissa = -mantissa;
        HDRFloat<double> temporary(finalExponent, mantissa);
        HdrReduce(temporary);
        return Hdr{temporary};
    } else {
        SubType mantissa = SubType(window) / std::ldexp(SubType(1), MsbInWindow);
        if (value.GetNegative())
            mantissa = -mantissa;
        Hdr result(finalExponent, mantissa);
        HdrReduce(result);
        return result;
    }
}

template <class SharkFloatParams>
__device__ SharkForceInlineReleaseOnly FusedTerm
MakeLinearTerm(const HpSharkFloat<SharkFloatParams> &a, uint32_t ignoredPrecisionBits)
{
    if (IsZero(a))
        return {true, 0};
    const int64_t exponent =
        static_cast<int64_t>(a.Exponent) + static_cast<int64_t>(ignoredPrecisionBits);
    MattsCudaAssert(exponent >= INT32_MIN && exponent <= INT32_MAX);
    return {false, static_cast<int32_t>(exponent)};
}

template <class SharkFloatParams>
__device__ SharkForceInlineReleaseOnly bool
ResolveAlignedValueExponent(int32_t *SharkRestrict commonExponent,
                            const HpSharkFloat<SharkFloatParams> &value0,
                            const HpSharkFloat<SharkFloatParams> &value1)
{
    const bool value0Zero = IsZero(value0);
    const bool value1Zero = IsZero(value1);
    if (value0Zero && value1Zero) {
        *commonExponent = 0;
        return true;
    }
    if (value0Zero) {
        *commonExponent = value1.Exponent;
        return false;
    }
    if (value1Zero) {
        *commonExponent = value0.Exponent;
        return false;
    }
    *commonExponent = value0.Exponent < value1.Exponent ? value0.Exponent : value1.Exponent;
    return false;
}

static __device__ SharkForceInlineReleaseOnly FusedTerm
MakeAlignedProductTerm(bool isZero, int32_t exponent)
{
    return {isZero, isZero ? 0 : exponent};
}

static __device__ SharkForceInlineReleaseOnly void
IncludeTermInCommonExponent(FusedTerm term, bool &any, int32_t &common)
{
    if (term.IsZero)
        return;
    common = any && common < term.Exponent ? common : term.Exponent;
    any = true;
}

template <class... RemainingTerms>
__device__ SharkForceInlineReleaseOnly bool
ResolveCommonExponent(int32_t *SharkRestrict commonExponent,
                      FusedTerm firstTerm,
                      RemainingTerms... remainingTerms)
{
    bool any = false;
    int32_t common = 0;
    IncludeTermInCommonExponent(firstTerm, any, common);
    (IncludeTermInCommonExponent(remainingTerms, any, common), ...);
    *commonExponent = any ? common : 0;
    return !any;
}

template <class SharkFloatParams>
__device__ uint64_t
ReadBitsSimple(const HpSharkFloat<SharkFloatParams> &value, int64_t bitIndex, int bitCount)
{
    constexpr int TotalBits = SharkFloatParams::GlobalNumUint32 * 32;
    if (bitIndex < 0 || bitIndex >= TotalBits)
        return 0;

    uint64_t result = 0;
    int needed = bitCount;
    int outputBit = 0;
    while (needed > 0 && bitIndex < TotalBits) {
        const int64_t word = bitIndex / 32;
        const int offset = static_cast<int>(bitIndex % 32);
        const uint32_t limb = value.Digits[static_cast<int>(word)];
        const uint32_t chunk = offset == 0 ? limb : limb >> offset;
        const int take = (32 - offset) < needed ? 32 - offset : needed;
        const uint32_t mask = take == 32 ? 0xffffffffu : (1u << take) - 1u;
        result |= static_cast<uint64_t>(chunk & mask) << outputBit;
        outputBit += take;
        needed -= take;
        bitIndex += take;
    }
    return bitCount == 64 ? result : result & ((1ull << bitCount) - 1ull);
}

template <class SharkFloatParams>
__device__ uint64_t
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

template <class SharkFloatParams, bool Inverse, bool ForwardDIF = false>
__device__ SharkForceInlineReleaseOnly void
NTTRadix2Batch(uint64_t *SharkRestrict sharedData,
               cooperative_groups::grid_group &grid,
               cooperative_groups::thread_block &block,
               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
               uint64_t *SharkRestrict value0,
               uint64_t *SharkRestrict value1,
               uint32_t n,
               uint32_t stages,
               SharkNTT::RootTables &roots)
{
    MattsCudaAssert(static_cast<uint32_t>(roots.N) == n);
    MattsCudaAssert(static_cast<uint32_t>(roots.stages) == stages);
    NTT::NTTRadix2GridStride<SharkFloatParams, NTT::Multiway::TwoWay, Inverse, ForwardDIF>(
        sharedData, grid, block, debugCombo, nullptr, value0, value1, nullptr, nullptr, roots);
}

template <class SharkFloatParams, bool Inverse, bool ForwardDIF = false>
__device__ SharkForceInlineReleaseOnly void
NTTRadix2Batch(uint64_t *SharkRestrict sharedData,
               cooperative_groups::grid_group &grid,
               cooperative_groups::thread_block &block,
               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
               uint64_t *SharkRestrict value0,
               uint64_t *SharkRestrict value1,
               uint64_t *SharkRestrict value2,
               uint64_t *SharkRestrict value3,
               uint32_t n,
               uint32_t stages,
               SharkNTT::RootTables &roots)
{
    MattsCudaAssert(static_cast<uint32_t>(roots.N) == n);
    MattsCudaAssert(static_cast<uint32_t>(roots.stages) == stages);
    NTT::NTTRadix2GridStride<SharkFloatParams, NTT::Multiway::FourWay, Inverse, ForwardDIF>(
        sharedData, grid, block, debugCombo, nullptr, value0, value1, value2, value3, roots);
}

template <class SharkFloatParams>
__device__ uint64_t
MontgomeryPowSerial(cooperative_groups::grid_group &grid,
                    cooperative_groups::thread_block &block,
                    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                    uint64_t value,
                    uint64_t exponent)
{
    uint64_t result = NTT::ToMontgomery<SharkFloatParams>(grid, block, debugCombo, 1);
    while (exponent != 0) {
        if ((exponent & 1ull) != 0)
            result = NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, result, value);
        value = NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, value, value);
        exponent >>= 1;
    }
    return result;
}

template <class SharkFloatParams>
__device__ void
GenerateCachedPlan(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint32_t activeN,
                   HpSharkReferenceWorkspace<SharkFloatParams> &workspace)
{
    using Workspace = HpSharkReferenceWorkspace<SharkFloatParams>;
    MattsCudaAssert(activeN >= workspace.ActiveMinFusedN && activeN <= workspace.ActiveMaxFusedN);
    MattsCudaAssert((activeN & (activeN - 1u)) == 0u);
    const uint32_t stages = CountTrailingZeros(activeN);
    MattsCudaAssert(stages >= workspace.ActiveMinFusedStages &&
                    stages <= workspace.ActiveMaxFusedStages);
    const uint32_t slot = stages - Workspace::MinFusedStages;
    MattsCudaAssert(slot < Workspace::PlanCacheEntryCount);
    const uint32_t planBit = 1u << slot;
    if ((workspace.ValidPlanMask & planBit) != 0u)
        return;

    const SharkNTT::Plan &plan = workspace.Plans[slot];
    SharkNTT::RootTables &roots = workspace.PlanRoots[slot];
    MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);
    MattsCudaAssert(static_cast<uint32_t>(roots.N) == activeN);
    const uint32_t rank = GridThreadRank(block);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());

    constexpr uint64_t Generator = SharkNTT::FindGeneratorConstexpr();
    const uint64_t generatorMont =
        NTT::ToMontgomery<SharkFloatParams>(grid, block, debugCombo, Generator);
    const uint64_t omega = MontgomeryPowSerial<SharkFloatParams>(
        grid, block, debugCombo, generatorMont, SharkNTT::PHI / activeN);
    const uint64_t omegaInverse =
        MontgomeryPowSerial<SharkFloatParams>(grid, block, debugCombo, omega, SharkNTT::PHI - 1ull);

    const uint32_t firstMissingStage = workspace.GeneratedStages + 1u;
    for (uint32_t stage = firstMissingStage; stage <= stages; ++stage) {
        const uint32_t width = 1u << stage;
        const uint32_t half = width >> 1u;
        const uint32_t offset = half - 1u;
        if (IsLeader(block)) {
            roots.stage_omegas[stage - 1u] =
                MontgomeryPowSerial<SharkFloatParams>(grid, block, debugCombo, omega, activeN / width);
            roots.stage_omegas_inv[stage - 1u] = MontgomeryPowSerial<SharkFloatParams>(
                grid, block, debugCombo, omegaInverse, activeN / width);
        }
        grid.sync();
        if (rank < half) {
            uint64_t forwardTwiddle = MontgomeryPowSerial<SharkFloatParams>(
                grid, block, debugCombo, roots.stage_omegas[stage - 1u], rank);
            uint64_t inverseTwiddle = MontgomeryPowSerial<SharkFloatParams>(
                grid, block, debugCombo, roots.stage_omegas_inv[stage - 1u], rank);
            const uint64_t forwardStride = MontgomeryPowSerial<SharkFloatParams>(
                grid, block, debugCombo, roots.stage_omegas[stage - 1u], gridSize);
            const uint64_t inverseStride = MontgomeryPowSerial<SharkFloatParams>(
                grid, block, debugCombo, roots.stage_omegas_inv[stage - 1u], gridSize);
            for (uint32_t index = rank; index < half; index += gridSize) {
                roots.stage_twiddles_fwd[offset + index] = forwardTwiddle;
                roots.stage_twiddles_inv[offset + index] = inverseTwiddle;
                if (index + gridSize < half) {
                    forwardTwiddle = NTT::MontgomeryMul<SharkFloatParams>(
                        grid, block, debugCombo, forwardTwiddle, forwardStride);
                    inverseTwiddle = NTT::MontgomeryMul<SharkFloatParams>(
                        grid, block, debugCombo, inverseTwiddle, inverseStride);
                }
            }
        }
    }

    if (IsLeader(block)) {
        if (workspace.GeneratedStages < stages)
            workspace.GeneratedStages = stages;
        const uint64_t inverseTwo = NTT::ToMontgomery<SharkFloatParams>(
            grid, block, debugCombo, (SharkNTT::MagicPrime + 1ull) >> 1u);
        roots.Ninvm_mont =
            MontgomeryPowSerial<SharkFloatParams>(grid, block, debugCombo, inverseTwo, stages);
        roots.Ninv = NTT::FromMontgomery<SharkFloatParams>(grid, block, debugCombo, roots.Ninvm_mont);
        workspace.ValidPlanMask |= planBit;
    }
    grid.sync();
}

static __device__ SharkForceInlineReleaseOnly uint64_t
MultiplyDigitByMontgomeryConstant(uint64_t coefficient, uint64_t scaleR)
{
    MattsCudaAssert(coefficient < (1ull << 20u));

    const uint64_t coefficient32 = static_cast<uint32_t>(coefficient);
    const uint64_t lowProduct = coefficient32 * static_cast<uint32_t>(scaleR);
    const uint64_t highProduct = coefficient32 * static_cast<uint32_t>(scaleR >> 32u);
    const uint64_t low = lowProduct + (highProduct << 32u);
    const uint64_t high = (highProduct >> 32u) + (low < lowProduct ? 1ull : 0ull);

    // The input has at most 20 bits, so the product fits in 84 bits. Fold the upper
    // word with 2^64 == 2^32 - 1 (mod p), including a possible carry from the fold.
    const uint64_t folded = (high << 32u) - high;
    uint64_t result = low + folded;
    if (result < low) {
        const uint64_t beforeCarryFold = result;
        result += SharkNTT::MontgomeryR;
        if (result < beforeCarryFold)
            result += SharkNTT::MontgomeryR;
    }
    if (result >= SharkNTT::MagicPrime)
        result -= SharkNTT::MagicPrime;
    return result;
}

template <class SharkFloatParams>
__device__ uint64_t
PackAlignedForwardCoefficient(cooperative_groups::grid_group &grid,
                              cooperative_groups::thread_block &block,
                              DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                              const HpSharkFloat<SharkFloatParams> *SharkRestrict value,
                              const SharkNTT::Plan &plan,
                              uint32_t outputIndex,
                              uint32_t inputBitOffset,
                              uint32_t coefficientShift,
                              uint32_t residualBitShift,
                              bool negative)
{
    const bool hasCoefficient = outputIndex >= coefficientShift &&
                                outputIndex - coefficientShift <
                                    static_cast<uint32_t>(plan.L) + (residualBitShift != 0u ? 1u : 0u);
    uint64_t packed = 0ull;
    if (hasCoefficient) {
        const uint32_t inputIndex = outputIndex - coefficientShift;
        const int64_t sourceBit = static_cast<int64_t>(inputBitOffset) +
                                  static_cast<int64_t>(inputIndex) * static_cast<int64_t>(plan.b) -
                                  static_cast<int64_t>(residualBitShift);
        const uint64_t coefficient =
            ReadAlignedBits(*value, inputBitOffset, sourceBit, static_cast<int>(plan.b));
        if (plan.b == 16) {
            packed = MultiplyDigitByMontgomeryConstant(coefficient, SharkNTT::MontgomeryR);
        } else {
            packed = NTT::ToMontgomery<SharkFloatParams>(
                grid, block, debugCombo, coefficient % SharkNTT::MagicPrime);
        }
        if (negative && coefficient != 0)
            packed = SubPSerial(0ull, packed);
    }
    return packed;
}

template <class SharkFloatParams>
__device__ uint32_t
ReadAlignedB16Half(const HpSharkFloat<SharkFloatParams> &value,
                   uint32_t inputBitOffset,
                   int64_t halfIndex,
                   uint32_t coefficientCount)
{
    if (halfIndex < 0 || halfIndex >= static_cast<int64_t>(coefficientCount))
        return 0u;

    constexpr uint64_t TotalBits = static_cast<uint64_t>(SharkFloatParams::GlobalNumUint32) * 32ull;
    const uint64_t sourceBit =
        static_cast<uint64_t>(inputBitOffset) + static_cast<uint64_t>(halfIndex) * 16ull;
    if ((inputBitOffset & 31u) != 0u || sourceBit + 16ull > TotalBits)
        return static_cast<uint32_t>(ReadAlignedBits(value, inputBitOffset, sourceBit, 16));

    const uint32_t wordIndex = (inputBitOffset >> 5u) + static_cast<uint32_t>(halfIndex >> 1u);
    const uint32_t word = value.Digits[wordIndex];
    return (halfIndex & 1ll) == 0ll ? word & 0xffffu : word >> 16u;
}

template <class SharkFloatParams>
__device__ uint64_t
ReadAlignedB16Coefficient(const HpSharkFloat<SharkFloatParams> &value,
                          uint32_t inputBitOffset,
                          uint32_t inputIndex,
                          uint32_t coefficientCount,
                          uint32_t residualBitShift)
{
    const uint32_t current =
        ReadAlignedB16Half(value, inputBitOffset, static_cast<int64_t>(inputIndex), coefficientCount);
    if (residualBitShift == 0u)
        return current;

    const uint32_t previous = ReadAlignedB16Half(
        value, inputBitOffset, static_cast<int64_t>(inputIndex) - 1ll, coefficientCount);
    return (static_cast<uint64_t>(previous >> (16u - residualBitShift)) |
            (static_cast<uint64_t>(current) << residualBitShift)) &
           0xffffull;
}

template <class SharkFloatParams>
__device__ uint64_t
PackAlignedForwardCoefficientScaled(cooperative_groups::grid_group &grid,
                                    cooperative_groups::thread_block &block,
                                    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                    const HpSharkFloat<SharkFloatParams> *SharkRestrict value,
                                    const SharkNTT::Plan &plan,
                                    uint64_t inputScaleR,
                                    uint32_t outputIndex,
                                    uint32_t inputBitOffset,
                                    uint32_t coefficientShift,
                                    uint32_t residualBitShift,
                                    bool negative)
{
    MattsCudaAssert(plan.b == 16);
    const bool hasCoefficient = outputIndex >= coefficientShift &&
                                outputIndex - coefficientShift <
                                    static_cast<uint32_t>(plan.L) + (residualBitShift != 0u ? 1u : 0u);
    if (!hasCoefficient)
        return 0ull;

    const uint32_t inputIndex = outputIndex - coefficientShift;
    const uint32_t sourceCoefficientCount =
        static_cast<uint32_t>(plan.L) + (residualBitShift != 0u ? 1u : 0u);
    const uint64_t coefficient = ReadAlignedB16Coefficient(
        *value, inputBitOffset, inputIndex, sourceCoefficientCount, residualBitShift);
    uint64_t packed;
    const uint32_t stageCount = static_cast<uint32_t>(plan.stages);
    if ((stageCount & 1u) == 0u) {
        // For even stages the scale is exactly a power of two in the standard domain.
        // The compile-time table validation in NTTConstexprGenerator.h covers every
        // supported even stage, so this remains valid for non-View5 transform lengths.
        const uint32_t shift = 32u - stageCount / 2u;
        packed = coefficient << shift;
    } else {
        packed = MultiplyDigitByMontgomeryConstant(coefficient, inputScaleR);
    }
    if (negative)
        packed = SubPSerial(0ull, packed);
    return packed;
}

template <class SharkFloatParams>
__device__ void
PackAlignedForwardDIFPairOne(cooperative_groups::grid_group &grid,
                             cooperative_groups::thread_block &block,
                             DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                             const HpSharkFloat<SharkFloatParams> *SharkRestrict value,
                             uint64_t *SharkRestrict output,
                             const SharkNTT::Plan &plan,
                             uint64_t inputScaleR,
                             uint32_t j,
                             uint32_t firstHalfSpan,
                             uint32_t secondHalfSpan,
                             const uint64_t *SharkRestrict firstStageTwiddles,
                             const uint64_t *SharkRestrict secondStageTwiddles,
                             uint32_t inputBitOffset,
                             uint32_t coefficientShift,
                             uint32_t residualBitShift,
                             bool negative)
{
    const uint32_t index0 = j;
    const uint32_t index1 = j + secondHalfSpan;
    const uint32_t index2 = j + firstHalfSpan;
    const uint32_t index3 = index2 + secondHalfSpan;
    const uint64_t value0 = PackAlignedForwardCoefficientScaled(grid,
                                                                block,
                                                                debugCombo,
                                                                value,
                                                                plan,
                                                                inputScaleR,
                                                                index0,
                                                                inputBitOffset,
                                                                coefficientShift,
                                                                residualBitShift,
                                                                negative);
    const uint64_t value1 = PackAlignedForwardCoefficientScaled(grid,
                                                                block,
                                                                debugCombo,
                                                                value,
                                                                plan,
                                                                inputScaleR,
                                                                index1,
                                                                inputBitOffset,
                                                                coefficientShift,
                                                                residualBitShift,
                                                                negative);
    const uint64_t value2 = PackAlignedForwardCoefficientScaled(grid,
                                                                block,
                                                                debugCombo,
                                                                value,
                                                                plan,
                                                                inputScaleR,
                                                                index2,
                                                                inputBitOffset,
                                                                coefficientShift,
                                                                residualBitShift,
                                                                negative);
    const uint64_t value3 = PackAlignedForwardCoefficientScaled(grid,
                                                                block,
                                                                debugCombo,
                                                                value,
                                                                plan,
                                                                inputScaleR,
                                                                index3,
                                                                inputBitOffset,
                                                                coefficientShift,
                                                                residualBitShift,
                                                                negative);
    NTT::StoreRadix4DIFStagePair<SharkFloatParams>(grid,
                                                   block,
                                                   debugCombo,
                                                   output,
                                                   index0,
                                                   index1,
                                                   index2,
                                                   index3,
                                                   value0,
                                                   value1,
                                                   value2,
                                                   value3,
                                                   firstStageTwiddles[j],
                                                   firstStageTwiddles[j + secondHalfSpan],
                                                   secondStageTwiddles[j]);
}

template <class SharkFloatParams>
__device__ void
PackAlignedForwardDIFRadix2One(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                               const HpSharkFloat<SharkFloatParams> *SharkRestrict value,
                               uint64_t *SharkRestrict output,
                               const SharkNTT::Plan &plan,
                               uint64_t inputScaleR,
                               uint32_t j,
                               uint32_t halfSpan,
                               const uint64_t *SharkRestrict stageTwiddles,
                               uint32_t inputBitOffset,
                               uint32_t coefficientShift,
                               uint32_t residualBitShift,
                               bool negative)
{
    const uint32_t lowerIndex = j + halfSpan;
    const uint64_t upper = PackAlignedForwardCoefficientScaled(grid,
                                                               block,
                                                               debugCombo,
                                                               value,
                                                               plan,
                                                               inputScaleR,
                                                               j,
                                                               inputBitOffset,
                                                               coefficientShift,
                                                               residualBitShift,
                                                               negative);
    const uint64_t lower = PackAlignedForwardCoefficientScaled(grid,
                                                               block,
                                                               debugCombo,
                                                               value,
                                                               plan,
                                                               inputScaleR,
                                                               lowerIndex,
                                                               inputBitOffset,
                                                               coefficientShift,
                                                               residualBitShift,
                                                               negative);
    NTT::StoreRadix2DIFButterfly<SharkFloatParams>(
        grid, block, debugCombo, output, j, lowerIndex, upper, lower, stageTwiddles[j]);
}

template <class SharkFloatParams>
__device__ void
PackAlignedForwardDIFLargeStages(cooperative_groups::grid_group &grid,
                                 cooperative_groups::thread_block &block,
                                 DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                 const SharkNTT::Plan &plan,
                                 const SharkNTT::RootTables &roots,
                                 uint64_t inputScaleR,
                                 const HpSharkFloat<SharkFloatParams> *SharkRestrict value0,
                                 uint64_t *SharkRestrict output0,
                                 uint32_t inputBitOffset0,
                                 uint32_t coefficientShift0,
                                 uint32_t residualBitShift0,
                                 bool negative0,
                                 const HpSharkFloat<SharkFloatParams> *SharkRestrict value1,
                                 uint64_t *SharkRestrict output1,
                                 uint32_t inputBitOffset1,
                                 uint32_t coefficientShift1,
                                 uint32_t residualBitShift1,
                                 bool negative1,
                                 const HpSharkFloat<SharkFloatParams> *SharkRestrict value2,
                                 uint64_t *SharkRestrict output2,
                                 uint32_t inputBitOffset2,
                                 uint32_t coefficientShift2,
                                 uint32_t residualBitShift2,
                                 bool negative2,
                                 const HpSharkFloat<SharkFloatParams> *SharkRestrict value3,
                                 uint64_t *SharkRestrict output3,
                                 uint32_t inputBitOffset3,
                                 uint32_t coefficientShift3,
                                 uint32_t residualBitShift3,
                                 bool negative3)
{
    MattsCudaAssert(plan.b == 16);
    MattsCudaAssert(plan.stages > 10);
    const uint32_t firstStageIndex = static_cast<uint32_t>(plan.stages);
    const uint32_t firstHalfSpan = 1u << (firstStageIndex - 1u);
    const uint32_t secondHalfSpan = firstHalfSpan >> 1u;
    const uint64_t *SharkRestrict firstStageTwiddles = roots.stage_twiddles_fwd + firstHalfSpan - 1u;
    const uint64_t *SharkRestrict secondStageTwiddles = roots.stage_twiddles_fwd + secondHalfSpan - 1u;
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t j = GridThreadRank(block); j < secondHalfSpan; j += gridSize) {
        PackAlignedForwardDIFPairOne(grid,
                                     block,
                                     debugCombo,
                                     value0,
                                     output0,
                                     plan,
                                     inputScaleR,
                                     j,
                                     firstHalfSpan,
                                     secondHalfSpan,
                                     firstStageTwiddles,
                                     secondStageTwiddles,
                                     inputBitOffset0,
                                     coefficientShift0,
                                     residualBitShift0,
                                     negative0);
        PackAlignedForwardDIFPairOne(grid,
                                     block,
                                     debugCombo,
                                     value1,
                                     output1,
                                     plan,
                                     inputScaleR,
                                     j,
                                     firstHalfSpan,
                                     secondHalfSpan,
                                     firstStageTwiddles,
                                     secondStageTwiddles,
                                     inputBitOffset1,
                                     coefficientShift1,
                                     residualBitShift1,
                                     negative1);
        if (value2 != nullptr)
            PackAlignedForwardDIFPairOne(grid,
                                         block,
                                         debugCombo,
                                         value2,
                                         output2,
                                         plan,
                                         inputScaleR,
                                         j,
                                         firstHalfSpan,
                                         secondHalfSpan,
                                         firstStageTwiddles,
                                         secondStageTwiddles,
                                         inputBitOffset2,
                                         coefficientShift2,
                                         residualBitShift2,
                                         negative2);
        if (value3 != nullptr)
            PackAlignedForwardDIFPairOne(grid,
                                         block,
                                         debugCombo,
                                         value3,
                                         output3,
                                         plan,
                                         inputScaleR,
                                         j,
                                         firstHalfSpan,
                                         secondHalfSpan,
                                         firstStageTwiddles,
                                         secondStageTwiddles,
                                         inputBitOffset3,
                                         coefficientShift3,
                                         residualBitShift3,
                                         negative3);
    }
    grid.sync();
}

template <class SharkFloatParams>
__device__ void
PackAlignedForwardDIFRadix2(cooperative_groups::grid_group &grid,
                            cooperative_groups::thread_block &block,
                            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                            const SharkNTT::Plan &plan,
                            const SharkNTT::RootTables &roots,
                            uint64_t inputScaleR,
                            const HpSharkFloat<SharkFloatParams> *SharkRestrict value0,
                            uint64_t *SharkRestrict output0,
                            uint32_t inputBitOffset0,
                            uint32_t coefficientShift0,
                            uint32_t residualBitShift0,
                            bool negative0,
                            const HpSharkFloat<SharkFloatParams> *SharkRestrict value1,
                            uint64_t *SharkRestrict output1,
                            uint32_t inputBitOffset1,
                            uint32_t coefficientShift1,
                            uint32_t residualBitShift1,
                            bool negative1,
                            const HpSharkFloat<SharkFloatParams> *SharkRestrict value2,
                            uint64_t *SharkRestrict output2,
                            uint32_t inputBitOffset2,
                            uint32_t coefficientShift2,
                            uint32_t residualBitShift2,
                            bool negative2,
                            const HpSharkFloat<SharkFloatParams> *SharkRestrict value3,
                            uint64_t *SharkRestrict output3,
                            uint32_t inputBitOffset3,
                            uint32_t coefficientShift3,
                            uint32_t residualBitShift3,
                            bool negative3)
{
    MattsCudaAssert(plan.b == 16);
    constexpr uint32_t expectedStages = 11u;
    MattsCudaAssert(plan.stages == expectedStages);
    const uint32_t halfSpan = 1u << (static_cast<uint32_t>(plan.stages) - 1u);
    const uint64_t *SharkRestrict stageTwiddles = roots.stage_twiddles_fwd + halfSpan - 1u;
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t j = GridThreadRank(block); j < halfSpan; j += gridSize) {
        PackAlignedForwardDIFRadix2One(grid,
                                       block,
                                       debugCombo,
                                       value0,
                                       output0,
                                       plan,
                                       inputScaleR,
                                       j,
                                       halfSpan,
                                       stageTwiddles,
                                       inputBitOffset0,
                                       coefficientShift0,
                                       residualBitShift0,
                                       negative0);
        PackAlignedForwardDIFRadix2One(grid,
                                       block,
                                       debugCombo,
                                       value1,
                                       output1,
                                       plan,
                                       inputScaleR,
                                       j,
                                       halfSpan,
                                       stageTwiddles,
                                       inputBitOffset1,
                                       coefficientShift1,
                                       residualBitShift1,
                                       negative1);
        if (value2 != nullptr)
            PackAlignedForwardDIFRadix2One(grid,
                                           block,
                                           debugCombo,
                                           value2,
                                           output2,
                                           plan,
                                           inputScaleR,
                                           j,
                                           halfSpan,
                                           stageTwiddles,
                                           inputBitOffset2,
                                           coefficientShift2,
                                           residualBitShift2,
                                           negative2);
        if (value3 != nullptr)
            PackAlignedForwardDIFRadix2One(grid,
                                           block,
                                           debugCombo,
                                           value3,
                                           output3,
                                           plan,
                                           inputScaleR,
                                           j,
                                           halfSpan,
                                           stageTwiddles,
                                           inputBitOffset3,
                                           coefficientShift3,
                                           residualBitShift3,
                                           negative3);
    }
    grid.sync();
}

template <class SharkFloatParams>
__device__ void
PackAlignedInputsBatch(cooperative_groups::grid_group &grid,
                       cooperative_groups::thread_block &block,
                       DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                       const SharkNTT::Plan &plan,
                       uint64_t inputScaleR,
                       const HpSharkFloat<SharkFloatParams> *SharkRestrict value0,
                       uint64_t *SharkRestrict output0,
                       uint32_t inputBitOffset0,
                       uint32_t coefficientShift0,
                       uint32_t residualBitShift0,
                       bool negative0,
                       const HpSharkFloat<SharkFloatParams> *SharkRestrict value1,
                       uint64_t *SharkRestrict output1,
                       uint32_t inputBitOffset1,
                       uint32_t coefficientShift1,
                       uint32_t residualBitShift1,
                       bool negative1)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t rank = GridThreadRank(block);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t outputIndex = rank; outputIndex < activeN; outputIndex += gridSize) {
        output0[outputIndex] = PackAlignedForwardCoefficientScaled(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   value0,
                                                                   plan,
                                                                   inputScaleR,
                                                                   outputIndex,
                                                                   inputBitOffset0,
                                                                   coefficientShift0,
                                                                   residualBitShift0,
                                                                   negative0);
        output1[outputIndex] = PackAlignedForwardCoefficientScaled(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   value1,
                                                                   plan,
                                                                   inputScaleR,
                                                                   outputIndex,
                                                                   inputBitOffset1,
                                                                   coefficientShift1,
                                                                   residualBitShift1,
                                                                   negative1);
    }
    grid.sync();
}

template <class SharkFloatParams>
__device__ void
PackAlignedInputsBatch(cooperative_groups::grid_group &grid,
                       cooperative_groups::thread_block &block,
                       DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                       const SharkNTT::Plan &plan,
                       uint64_t inputScaleR,
                       const HpSharkFloat<SharkFloatParams> *SharkRestrict value0,
                       uint64_t *SharkRestrict output0,
                       uint32_t inputBitOffset0,
                       uint32_t coefficientShift0,
                       uint32_t residualBitShift0,
                       bool negative0,
                       const HpSharkFloat<SharkFloatParams> *SharkRestrict value1,
                       uint64_t *SharkRestrict output1,
                       uint32_t inputBitOffset1,
                       uint32_t coefficientShift1,
                       uint32_t residualBitShift1,
                       bool negative1,
                       const HpSharkFloat<SharkFloatParams> *SharkRestrict value2,
                       uint64_t *SharkRestrict output2,
                       uint32_t inputBitOffset2,
                       uint32_t coefficientShift2,
                       uint32_t residualBitShift2,
                       bool negative2,
                       const HpSharkFloat<SharkFloatParams> *SharkRestrict value3,
                       uint64_t *SharkRestrict output3,
                       uint32_t inputBitOffset3,
                       uint32_t coefficientShift3,
                       uint32_t residualBitShift3,
                       bool negative3)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t rank = GridThreadRank(block);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t outputIndex = rank; outputIndex < activeN; outputIndex += gridSize) {
        output0[outputIndex] = PackAlignedForwardCoefficientScaled(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   value0,
                                                                   plan,
                                                                   inputScaleR,
                                                                   outputIndex,
                                                                   inputBitOffset0,
                                                                   coefficientShift0,
                                                                   residualBitShift0,
                                                                   negative0);
        output1[outputIndex] = PackAlignedForwardCoefficientScaled(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   value1,
                                                                   plan,
                                                                   inputScaleR,
                                                                   outputIndex,
                                                                   inputBitOffset1,
                                                                   coefficientShift1,
                                                                   residualBitShift1,
                                                                   negative1);
        output2[outputIndex] = PackAlignedForwardCoefficientScaled(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   value2,
                                                                   plan,
                                                                   inputScaleR,
                                                                   outputIndex,
                                                                   inputBitOffset2,
                                                                   coefficientShift2,
                                                                   residualBitShift2,
                                                                   negative2);
        output3[outputIndex] = PackAlignedForwardCoefficientScaled(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   value3,
                                                                   plan,
                                                                   inputScaleR,
                                                                   outputIndex,
                                                                   inputBitOffset3,
                                                                   coefficientShift3,
                                                                   residualBitShift3,
                                                                   negative3);
    }
    grid.sync();
}

template <class SharkFloatParams>
__device__ void
PackAlignedForwardBatch(cooperative_groups::grid_group &grid,
                        cooperative_groups::thread_block &block,
                        uint64_t *SharkRestrict sharedData,
                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                        DebugState<SharkFloatParams> *SharkRestrict debugStates,
                        const SharkNTT::Plan &plan,
                        SharkNTT::RootTables &roots,
                        const HpSharkFloat<SharkFloatParams> *SharkRestrict value0,
                        uint64_t *SharkRestrict output0,
                        uint32_t inputBitOffset0,
                        uint32_t coefficientShift0,
                        uint32_t residualBitShift0,
                        bool negative0,
                        DebugStatePurpose packedPurpose0,
                        DebugStatePurpose forwardPurpose0,
                        const HpSharkFloat<SharkFloatParams> *SharkRestrict value1,
                        uint64_t *SharkRestrict output1,
                        uint32_t inputBitOffset1,
                        uint32_t coefficientShift1,
                        uint32_t residualBitShift1,
                        bool negative1,
                        DebugStatePurpose packedPurpose1,
                        DebugStatePurpose forwardPurpose1)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t rank = GridThreadRank(block);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t outputIndex = rank; outputIndex < activeN; outputIndex += gridSize) {
        output0[outputIndex] = PackAlignedForwardCoefficient(grid,
                                                             block,
                                                             debugCombo,
                                                             value0,
                                                             plan,
                                                             outputIndex,
                                                             inputBitOffset0,
                                                             coefficientShift0,
                                                             residualBitShift0,
                                                             negative0);
        output1[outputIndex] = PackAlignedForwardCoefficient(grid,
                                                             block,
                                                             debugCombo,
                                                             value1,
                                                             plan,
                                                             outputIndex,
                                                             inputBitOffset1,
                                                             coefficientShift1,
                                                             residualBitShift1,
                                                             negative1);
    }
    if constexpr (!HpShark::DebugChecksums)
        grid.sync();
    StoreReferenceDebugStateBatch<SharkFloatParams>(
        debugStates, grid, block, packedPurpose0, output0, packedPurpose1, output1, activeN);
    NTTRadix2Batch<SharkFloatParams, false, true>(
        sharedData, grid, block, debugCombo, output0, output1, activeN, plan.stages, roots);
    StoreReferenceDebugStateBatch<SharkFloatParams>(
        debugStates, grid, block, forwardPurpose0, output0, forwardPurpose1, output1, activeN);
}

template <class SharkFloatParams>
__device__ void
PackAlignedForwardBatch(cooperative_groups::grid_group &grid,
                        cooperative_groups::thread_block &block,
                        uint64_t *SharkRestrict sharedData,
                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                        DebugState<SharkFloatParams> *SharkRestrict debugStates,
                        const SharkNTT::Plan &plan,
                        SharkNTT::RootTables &roots,
                        const HpSharkFloat<SharkFloatParams> *SharkRestrict value0,
                        uint64_t *SharkRestrict output0,
                        uint32_t inputBitOffset0,
                        uint32_t coefficientShift0,
                        uint32_t residualBitShift0,
                        bool negative0,
                        DebugStatePurpose packedPurpose0,
                        DebugStatePurpose forwardPurpose0,
                        const HpSharkFloat<SharkFloatParams> *SharkRestrict value1,
                        uint64_t *SharkRestrict output1,
                        uint32_t inputBitOffset1,
                        uint32_t coefficientShift1,
                        uint32_t residualBitShift1,
                        bool negative1,
                        DebugStatePurpose packedPurpose1,
                        DebugStatePurpose forwardPurpose1,
                        const HpSharkFloat<SharkFloatParams> *SharkRestrict value2,
                        uint64_t *SharkRestrict output2,
                        uint32_t inputBitOffset2,
                        uint32_t coefficientShift2,
                        uint32_t residualBitShift2,
                        bool negative2,
                        DebugStatePurpose packedPurpose2,
                        DebugStatePurpose forwardPurpose2,
                        const HpSharkFloat<SharkFloatParams> *SharkRestrict value3,
                        uint64_t *SharkRestrict output3,
                        uint32_t inputBitOffset3,
                        uint32_t coefficientShift3,
                        uint32_t residualBitShift3,
                        bool negative3,
                        DebugStatePurpose packedPurpose3,
                        DebugStatePurpose forwardPurpose3)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t rank = GridThreadRank(block);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t outputIndex = rank; outputIndex < activeN; outputIndex += gridSize) {
        output0[outputIndex] = PackAlignedForwardCoefficient(grid,
                                                             block,
                                                             debugCombo,
                                                             value0,
                                                             plan,
                                                             outputIndex,
                                                             inputBitOffset0,
                                                             coefficientShift0,
                                                             residualBitShift0,
                                                             negative0);
        output1[outputIndex] = PackAlignedForwardCoefficient(grid,
                                                             block,
                                                             debugCombo,
                                                             value1,
                                                             plan,
                                                             outputIndex,
                                                             inputBitOffset1,
                                                             coefficientShift1,
                                                             residualBitShift1,
                                                             negative1);
        output2[outputIndex] = PackAlignedForwardCoefficient(grid,
                                                             block,
                                                             debugCombo,
                                                             value2,
                                                             plan,
                                                             outputIndex,
                                                             inputBitOffset2,
                                                             coefficientShift2,
                                                             residualBitShift2,
                                                             negative2);
        output3[outputIndex] = PackAlignedForwardCoefficient(grid,
                                                             block,
                                                             debugCombo,
                                                             value3,
                                                             plan,
                                                             outputIndex,
                                                             inputBitOffset3,
                                                             coefficientShift3,
                                                             residualBitShift3,
                                                             negative3);
    }
    if constexpr (!HpShark::DebugChecksums)
        grid.sync();
    StoreReferenceDebugStateBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    packedPurpose0,
                                                    output0,
                                                    packedPurpose1,
                                                    output1,
                                                    packedPurpose2,
                                                    output2,
                                                    packedPurpose3,
                                                    output3,
                                                    activeN);
    NTTRadix2Batch<SharkFloatParams, false, true>(sharedData,
                                                  grid,
                                                  block,
                                                  debugCombo,
                                                  output0,
                                                  output1,
                                                  output2,
                                                  output3,
                                                  activeN,
                                                  plan.stages,
                                                  roots);
    StoreReferenceDebugStateBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    forwardPurpose0,
                                                    output0,
                                                    forwardPurpose1,
                                                    output1,
                                                    forwardPurpose2,
                                                    output2,
                                                    forwardPurpose3,
                                                    output3,
                                                    activeN);
}

template <class SharkFloatParams>
__device__ SharkForceInlineReleaseOnly void
AccumulateAlignedOutputSpectra(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                               DebugState<SharkFloatParams> *SharkRestrict debugStates,
                               const SharkNTT::Plan &plan,
                               HpSharkReferenceWorkspace<SharkFloatParams> &workspace,
                               bool realProductEnabled,
                               bool imagProductEnabled,
                               uint32_t dzdcProductMask)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t i = GridThreadRank(block); i < activeN; i += gridSize) {
        uint64_t real = 0ull;
        if (realProductEnabled) {
            const uint64_t sum = AddPSerial(workspace.ZReal[i], workspace.ZImag[i]);
            const uint64_t difference = SubPSerial(workspace.ZReal[i], workspace.ZImag[i]);
            real = NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
        }
        workspace.RealOutput[i] = real;

        uint64_t imag = 0ull;
        if (imagProductEnabled) {
            const uint64_t product = NTT::MontgomeryMul<SharkFloatParams>(
                grid, block, debugCombo, workspace.ZReal[i], workspace.ZImag[i]);
            imag = AddPSerial(product, product);
        }
        workspace.ImagOutput[i] = imag;

        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            uint64_t dzdcReal = 0ull;
            uint64_t dzdcImag = 0ull;
            if (dzdcProductMask != 0u) {
                const uint64_t p1 =
                    (dzdcProductMask & HpSharkReferencePlanDzdcP1) != 0u
                        ? NTT::MontgomeryMul<SharkFloatParams>(
                              grid, block, debugCombo, workspace.ZReal[i], workspace.DzdcReal[i])
                        : 0ull;
                const uint64_t p2 =
                    (dzdcProductMask & HpSharkReferencePlanDzdcP2) != 0u
                        ? NTT::MontgomeryMul<SharkFloatParams>(
                              grid, block, debugCombo, workspace.ZImag[i], workspace.DzdcImag[i])
                        : 0ull;
                const uint64_t p3 = (dzdcProductMask & HpSharkReferencePlanDzdcP3) != 0u
                                        ? NTT::MontgomeryMul<SharkFloatParams>(
                                              grid,
                                              block,
                                              debugCombo,
                                              AddPSerial(workspace.ZReal[i], workspace.ZImag[i]),
                                              AddPSerial(workspace.DzdcReal[i], workspace.DzdcImag[i]))
                                        : 0ull;
                const uint64_t realDifference = SubPSerial(p1, p2);
                const uint64_t imagDifference = SubPSerial(SubPSerial(p3, p1), p2);
                dzdcReal = AddPSerial(realDifference, realDifference);
                dzdcImag = AddPSerial(imagDifference, imagDifference);
            }
            workspace.DzdcRealOutput[i] = dzdcReal;
            workspace.DzdcImagOutput[i] = dzdcImag;
        }
    }
    if constexpr (!HpShark::DebugChecksums)
        grid.sync();

    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        StoreReferenceDebugStateBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Z2_Perm1,
                                                        workspace.RealOutput,
                                                        DebugStatePurpose::Z2_Perm2,
                                                        workspace.ImagOutput,
                                                        DebugStatePurpose::Z2_PermW0,
                                                        workspace.DzdcRealOutput,
                                                        DebugStatePurpose::Z2_PermW1,
                                                        workspace.DzdcImagOutput,
                                                        activeN);
    } else {
        StoreReferenceDebugStateBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Z2_Perm1,
                                                        workspace.RealOutput,
                                                        DebugStatePurpose::Z2_Perm2,
                                                        workspace.ImagOutput,
                                                        activeN);
    }
}

static __device__ SharkForceInlineReleaseOnly uint64_t
ShuffleXorUint64Width(unsigned mask, uint64_t value, int laneMask, int width)
{
    const uint32_t low = __shfl_xor_sync(mask, static_cast<uint32_t>(value), laneMask, width);
    const uint32_t high = __shfl_xor_sync(mask, static_cast<uint32_t>(value >> 32), laneMask, width);
    return static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
}

static __device__ SharkForceInlineReleaseOnly uint64_t
ShuffleUint64Width(unsigned mask, uint64_t value, int sourceLane, int width)
{
    const uint32_t low = __shfl_sync(mask, static_cast<uint32_t>(value), sourceLane, width);
    const uint32_t high = __shfl_sync(mask, static_cast<uint32_t>(value >> 32), sourceLane, width);
    return static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
}

static __device__ SharkForceInlineReleaseOnly void
RegroupWarpButterfly(uint64_t previousUpper,
                     uint64_t previousLower,
                     uint32_t shuffleDistance,
                     bool ownsLowerInput,
                     uint64_t &upper,
                     uint64_t &lower)
{
    constexpr unsigned FullWarpMask = 0xFFFF'FFFFu;
    constexpr int SubgroupWidth = 16;
    const uint64_t ownValue = ownsLowerInput ? previousLower : previousUpper;
    const uint64_t partnerCandidate = ownsLowerInput ? previousUpper : previousLower;
    const uint64_t partner = ShuffleXorUint64Width(
        FullWarpMask, partnerCandidate, static_cast<int>(shuffleDistance), SubgroupWidth);
    upper = ownsLowerInput ? partner : ownValue;
    lower = ownsLowerInput ? ownValue : partner;
}

static __device__ SharkForceInlineReleaseOnly uint64_t
LoadMatrixWarpStageTwiddle(const uint64_t *SharkRestrict twiddles, uint32_t stage, uint32_t subgroupLane)
{
    const uint32_t halfSpan = 1u << (stage - 1u);
    return twiddles[halfSpan - 1u + (subgroupLane & (halfSpan - 1u))];
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
ApplyWarpDIFButterfly(cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      uint64_t twiddle,
                      uint64_t &upper,
                      uint64_t &lower)
{
    const uint64_t originalUpper = upper;
    const uint64_t originalLower = lower;
    upper = NTT::AddP(originalUpper, originalLower);
    lower = NTT::MontgomeryMul<SharkFloatParams>(
        grid, block, debugCombo, NTT::SubP(originalUpper, originalLower), twiddle);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
ApplyWarpDITButterfly(cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      uint64_t twiddle,
                      uint64_t &upper,
                      uint64_t &lower)
{
    const uint64_t originalUpper = upper;
    const uint64_t product =
        NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, lower, twiddle);
    upper = NTT::AddP(originalUpper, product);
    lower = NTT::SubP(originalUpper, product);
}

// Goldilocks j = 2^48, j² = -1. Split x into 16:32:16 bits. The
// middle and high terms use 2^64 = 2^32 - 1 and 2^96 = -1 modulo p.
// Each argument to the canonical add/subtract fits below p.
static __device__ uint64_t
MultiplyJ(uint64_t x)
{
    const uint64_t mid = (x >> 16u) & 0xffff'ffffull;
    return SubPSerial(AddPSerial(x << 48u, mid << 32u), mid + (x >> 48u));
}

static __device__ uint64_t
HalfResidue(uint64_t x)
{
    return (x >> 1u) + ((x & 1u) ? ((SharkNTT::MagicPrime + 1u) >> 1u) : 0ull);
}

// This bit is private to the matrix pointwise dispatch. Only dense
// FourWay inputs are eligible. Sparse products retain the cheaper masks.
constexpr uint32_t SplitCenterFlag = 1u << 31;

template <class SharkFloatParams>
static __device__ void
SplitCenter(cooperative_groups::grid_group &grid,
            cooperative_groups::thread_block &block,
            DebugGlobalCount<SharkFloatParams> *debugCombo,
            uint64_t &x,
            uint64_t &y,
            uint64_t &u,
            uint64_t &v)
{
    const uint64_t jy = MultiplyJ(y);
    const uint64_t jv = MultiplyJ(v);
    const uint64_t a = AddPSerial(x, jy);
    const uint64_t b = SubPSerial(x, jy);
    const uint64_t p = NTT::MontgomeryMul(grid, block, debugCombo, a, a);
    const uint64_t q = NTT::MontgomeryMul(grid, block, debugCombo, b, b);
    const uint64_t c = NTT::MontgomeryMul(grid, block, debugCombo, a, AddPSerial(u, jv));
    const uint64_t d = NTT::MontgomeryMul(grid, block, debugCombo, b, SubPSerial(u, jv));
    x = HalfResidue(AddPSerial(p, q));
    y = HalfResidue(MultiplyJ(SubPSerial(q, p)));
    u = AddPSerial(c, d);
    v = MultiplyJ(SubPSerial(d, c));
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ApplyReferenceWarpPointwise(cooperative_groups::grid_group &grid,
                            cooperative_groups::thread_block &block,
                            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                            bool realProductEnabled,
                            bool imagProductEnabled,
                            uint32_t dzdcProductMask,
                            uint64_t &zReal,
                            uint64_t &zImag,
                            uint64_t &dzdcReal,
                            uint64_t &dzdcImag)
{
    if constexpr (Mode == NTT::Multiway::FourWay && HpShark::OrbitExecution<SharkFloatParams>::Split) {
        if ((dzdcProductMask & SplitCenterFlag) != 0u) {
            SplitCenter(grid, block, debugCombo, zReal, zImag, dzdcReal, dzdcImag);
            return;
        }
    }
    const uint64_t zRealInput = zReal;
    const uint64_t zImagInput = zImag;
    uint64_t real = 0ull;
    if (realProductEnabled) {
        const uint64_t sum = AddPSerial(zRealInput, zImagInput);
        const uint64_t difference = SubPSerial(zRealInput, zImagInput);
        real = NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
    }

    uint64_t imag = 0ull;
    if (imagProductEnabled) {
        const uint64_t product =
            NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, zRealInput, zImagInput);
        imag = AddPSerial(product, product);
    }

    if constexpr (Mode == NTT::Multiway::FourWay) {
        const uint64_t dzdcRealInput = dzdcReal;
        const uint64_t dzdcImagInput = dzdcImag;
        uint64_t nextDzdcReal = 0ull;
        uint64_t nextDzdcImag = 0ull;
        if (dzdcProductMask != 0u) {
            const uint64_t p1 = (dzdcProductMask & HpSharkReferencePlanDzdcP1) != 0u
                                    ? NTT::MontgomeryMul<SharkFloatParams>(
                                          grid, block, debugCombo, zRealInput, dzdcRealInput)
                                    : 0ull;
            const uint64_t p2 = (dzdcProductMask & HpSharkReferencePlanDzdcP2) != 0u
                                    ? NTT::MontgomeryMul<SharkFloatParams>(
                                          grid, block, debugCombo, zImagInput, dzdcImagInput)
                                    : 0ull;
            const uint64_t p3 =
                (dzdcProductMask & HpSharkReferencePlanDzdcP3) != 0u
                    ? NTT::MontgomeryMul<SharkFloatParams>(grid,
                                                           block,
                                                           debugCombo,
                                                           AddPSerial(zRealInput, zImagInput),
                                                           AddPSerial(dzdcRealInput, dzdcImagInput))
                    : 0ull;
            const uint64_t realDifference = SubPSerial(p1, p2);
            const uint64_t imagDifference = SubPSerial(SubPSerial(p3, p1), p2);
            nextDzdcReal = AddPSerial(realDifference, realDifference);
            nextDzdcImag = AddPSerial(imagDifference, imagDifference);
        }
        dzdcReal = nextDzdcReal;
        dzdcImag = nextDzdcImag;
    }

    zReal = real;
    zImag = imag;
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
ProcessReferenceWarpLocalCenter(cooperative_groups::grid_group &grid,
                                cooperative_groups::thread_block &block,
                                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                uint64_t *SharkRestrict sharedDataA,
                                uint64_t *SharkRestrict sharedDataB,
                                uint64_t *SharkRestrict sharedDataC,
                                uint64_t *SharkRestrict sharedDataD,
                                const uint64_t *SharkRestrict forwardTwiddles,
                                const uint64_t *SharkRestrict inverseTwiddles,
                                uint32_t rowCount,
                                uint32_t rowLength,
                                uint32_t rowPitch,
                                bool realProductEnabled,
                                bool imagProductEnabled,
                                uint32_t dzdcProductMask)
{
    static_assert(Mode == NTT::Multiway::TwoWay || Mode == NTT::Multiway::FourWay);
    constexpr uint32_t WarpSize = 32u;
    constexpr uint32_t SubgroupSize = 16u;
    constexpr uint32_t CoefficientsPerSubgroup = 32u;
    constexpr uint32_t CoefficientsPerWarp = 64u;
    constexpr uint32_t WarpLocalStages = 5u;

    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t laneIndex = threadIndex & (WarpSize - 1u);
    const uint32_t subgroupLane = laneIndex & (SubgroupSize - 1u);
    const uint32_t subgroupIndex = laneIndex / SubgroupSize;
    const uint32_t warpIndex = threadIndex / WarpSize;
    const uint32_t warpsPerBlock = block.size() / WarpSize;

    const uint32_t warpsPerRow = rowLength >> 6u;
    const uint32_t rowBits = CountTrailingZeros(warpsPerRow);
    const uint32_t rowMask = warpsPerRow - 1u;
    const uint32_t totalWarpChunks = rowCount * warpsPerRow;
    for (uint32_t warpChunk = warpIndex; warpChunk < totalWarpChunks; warpChunk += warpsPerBlock) {
        const uint32_t row = warpChunk >> rowBits;
        const uint32_t rowWarp = warpChunk & rowMask;
        const uint32_t warpBase = row * rowPitch + rowWarp * CoefficientsPerWarp;
        const uint32_t groupBase = warpBase + subgroupIndex * CoefficientsPerSubgroup;
        const uint32_t upperIndex = groupBase + subgroupLane;
        const uint32_t lowerIndex = upperIndex + SubgroupSize;

        uint64_t aUpper = sharedDataA[upperIndex];
        uint64_t aLower = sharedDataA[lowerIndex];
        uint64_t bUpper = sharedDataB[upperIndex];
        uint64_t bLower = sharedDataB[lowerIndex];
        uint64_t cUpper = 0ull;
        uint64_t cLower = 0ull;
        uint64_t dUpper = 0ull;
        uint64_t dLower = 0ull;
        if constexpr (Mode == NTT::Multiway::FourWay) {
            cUpper = sharedDataC[upperIndex];
            cLower = sharedDataC[lowerIndex];
            dUpper = sharedDataD[upperIndex];
            dLower = sharedDataD[lowerIndex];
        }

        uint64_t twiddle = LoadMatrixWarpStageTwiddle(forwardTwiddles, WarpLocalStages, subgroupLane);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
        if constexpr (Mode == NTT::Multiway::FourWay) {
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);
        }

        for (uint32_t stage = WarpLocalStages - 1u; stage > 0u; --stage) {
            const uint32_t shuffleDistance = 1u << (stage - 1u);
            const bool ownsLowerInput = (subgroupLane & shuffleDistance) != 0u;
            uint64_t upper = 0ull;
            uint64_t lower = 0ull;

            RegroupWarpButterfly(aUpper, aLower, shuffleDistance, ownsLowerInput, upper, lower);
            aUpper = upper;
            aLower = lower;
            RegroupWarpButterfly(bUpper, bLower, shuffleDistance, ownsLowerInput, upper, lower);
            bUpper = upper;
            bLower = lower;
            if constexpr (Mode == NTT::Multiway::FourWay) {
                RegroupWarpButterfly(cUpper, cLower, shuffleDistance, ownsLowerInput, upper, lower);
                cUpper = upper;
                cLower = lower;
                RegroupWarpButterfly(dUpper, dLower, shuffleDistance, ownsLowerInput, upper, lower);
                dUpper = upper;
                dLower = lower;
            }

            twiddle = LoadMatrixWarpStageTwiddle(forwardTwiddles, stage, subgroupLane);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
            if constexpr (Mode == NTT::Multiway::FourWay) {
                ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
                ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);
            }
        }

        ApplyReferenceWarpPointwise<SharkFloatParams, Mode>(grid,
                                                            block,
                                                            debugCombo,
                                                            realProductEnabled,
                                                            imagProductEnabled,
                                                            dzdcProductMask,
                                                            aUpper,
                                                            bUpper,
                                                            cUpper,
                                                            dUpper);
        ApplyReferenceWarpPointwise<SharkFloatParams, Mode>(grid,
                                                            block,
                                                            debugCombo,
                                                            realProductEnabled,
                                                            imagProductEnabled,
                                                            dzdcProductMask,
                                                            aLower,
                                                            bLower,
                                                            cLower,
                                                            dLower);

        twiddle = LoadMatrixWarpStageTwiddle(inverseTwiddles, 1u, subgroupLane);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
        if constexpr (Mode == NTT::Multiway::FourWay) {
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);
        }

        for (uint32_t stage = 2u; stage <= WarpLocalStages; ++stage) {
            const uint32_t shuffleDistance = 1u << (stage - 2u);
            const bool ownsLowerInput = (subgroupLane & shuffleDistance) != 0u;
            uint64_t upper = 0ull;
            uint64_t lower = 0ull;

            RegroupWarpButterfly(aUpper, aLower, shuffleDistance, ownsLowerInput, upper, lower);
            aUpper = upper;
            aLower = lower;
            RegroupWarpButterfly(bUpper, bLower, shuffleDistance, ownsLowerInput, upper, lower);
            bUpper = upper;
            bLower = lower;
            if constexpr (Mode == NTT::Multiway::FourWay) {
                RegroupWarpButterfly(cUpper, cLower, shuffleDistance, ownsLowerInput, upper, lower);
                cUpper = upper;
                cLower = lower;
                RegroupWarpButterfly(dUpper, dLower, shuffleDistance, ownsLowerInput, upper, lower);
                dUpper = upper;
                dLower = lower;
            }

            twiddle = LoadMatrixWarpStageTwiddle(inverseTwiddles, stage, subgroupLane);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, aUpper, aLower);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, bUpper, bLower);
            if constexpr (Mode == NTT::Multiway::FourWay) {
                ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, cUpper, cLower);
                ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, dUpper, dLower);
            }
        }

        sharedDataA[upperIndex] = aUpper;
        sharedDataA[lowerIndex] = aLower;
        sharedDataB[upperIndex] = bUpper;
        sharedDataB[lowerIndex] = bLower;
        if constexpr (Mode == NTT::Multiway::FourWay) {
            sharedDataC[upperIndex] = cUpper;
            sharedDataC[lowerIndex] = cLower;
            sharedDataD[upperIndex] = dUpper;
            sharedDataD[lowerIndex] = dLower;
        }
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
__device__ SharkForceInlineReleaseOnly void
FusedAlignedPointwiseTransform(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               uint64_t *SharkRestrict sharedData,
                               DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                               const SharkNTT::Plan &plan,
                               const SharkNTT::RootTables &roots,
                               uint64_t *SharkRestrict input0,
                               uint64_t *SharkRestrict input1,
                               uint64_t *SharkRestrict input2,
                               uint64_t *SharkRestrict input3,
                               uint64_t *SharkRestrict output0,
                               uint64_t *SharkRestrict output1,
                               uint64_t *SharkRestrict output2,
                               uint64_t *SharkRestrict output3,
                               bool realProductEnabled,
                               bool imagProductEnabled,
                               uint32_t dzdcProductMask)
{
    static_assert(Mode == NTT::Multiway::TwoWay || Mode == NTT::Multiway::FourWay);
    namespace cg = cooperative_groups;

    constexpr uint32_t TileSizeLog2 = 10u;
    constexpr uint32_t TileSize = 1u << TileSizeLog2;
    constexpr uint32_t MaxCachedStages = 7u;
    constexpr size_t RequiredSharedBytes =
        (4u * TileSize + 2u * (1u << MaxCachedStages)) * sizeof(uint64_t);
    static_assert(RequiredSharedBytes <=
                  HpShark::CalculateReferenceSharedMemorySize<SharkFloatParams>());
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t stages = static_cast<uint32_t>(plan.stages);
    const uint32_t smallStageCount = stages < TileSizeLog2 ? stages : TileSizeLog2;
    const uint32_t remainder = activeN & (TileSize - 1u);
    const uint32_t tailLength = remainder == 0u ? TileSize : remainder;
    const uint32_t tailStageCapacity = remainder == 0u ? TileSizeLog2 : CountTrailingZeros(tailLength);
    const uint32_t S1 = smallStageCount < tailStageCapacity ? smallStageCount : tailStageCapacity;
    const uint32_t cachedStages = S1 < MaxCachedStages ? S1 : MaxCachedStages;
    const uint32_t cachedTwiddleCount = cachedStages > 0u ? (1u << cachedStages) - 1u : 0u;

    auto *SharkRestrict const sharedDataA = sharedData;
    auto *SharkRestrict const sharedDataB = sharedDataA + TileSize;
    auto *SharkRestrict const sharedDataC = sharedDataB + TileSize;
    auto *SharkRestrict const sharedDataD = sharedDataC + TileSize;
    auto *SharkRestrict const forwardTwiddles = sharedDataD + TileSize;
    auto *SharkRestrict const inverseTwiddles = forwardTwiddles + (1u << MaxCachedStages);

    const size_t cachedBytes = static_cast<size_t>(cachedTwiddleCount) * sizeof(uint64_t);
    const size_t alignedCachedBytes = (cachedBytes + 15u) & ~static_cast<size_t>(15u);
    if (cachedBytes != 0u) {
        cg::memcpy_async(block,
                         forwardTwiddles,
                         roots.stage_twiddles_fwd,
                         cuda::aligned_size_t<16>(alignedCachedBytes));
        cg::memcpy_async(block,
                         inverseTwiddles,
                         roots.stage_twiddles_inv,
                         cuda::aligned_size_t<16>(alignedCachedBytes));
    }
    cg::wait(block);

    const uint32_t tileCount = (activeN + TileSize - 1u) / TileSize;
    for (uint32_t tile = blockIdx.x; tile < tileCount; tile += gridDim.x) {
        const bool isLastTile = tile == tileCount - 1u;
        const bool hasNextTile = tile + gridDim.x < tileCount;
        const uint32_t len = isLastTile ? tailLength : TileSize;
        constexpr uint32_t WarpLocalStages = 5u;
        constexpr uint32_t CoefficientsPerWarp = 64u;
        const bool useWarpLocalCenter = S1 > WarpLocalStages &&
                                        (len & (CoefficientsPerWarp - 1u)) == 0u &&
                                        (block.size() & 31u) == 0u;
        NTT::LoadOneTilePhase1SM<SharkFloatParams, Mode>(block,
                                                         sharedDataA,
                                                         sharedDataB,
                                                         sharedDataC,
                                                         sharedDataD,
                                                         input0,
                                                         input1,
                                                         input2,
                                                         input3,
                                                         tile,
                                                         TileSize,
                                                         len);
        cg::wait(block);
        NTT::ProcessLoadedTileDIFInPlace<SharkFloatParams, Mode>(
            block,
            grid,
            debugCombo,
            sharedDataA,
            sharedDataB,
            sharedDataC,
            sharedDataD,
            forwardTwiddles,
            roots.stage_twiddles_fwd,
            len,
            S1,
            cachedStages,
            useWarpLocalCenter ? WarpLocalStages : 0u);
        if (useWarpLocalCenter) {
            ProcessReferenceWarpLocalCenter<SharkFloatParams, Mode>(grid,
                                                                    block,
                                                                    debugCombo,
                                                                    sharedDataA,
                                                                    sharedDataB,
                                                                    sharedDataC,
                                                                    sharedDataD,
                                                                    forwardTwiddles,
                                                                    inverseTwiddles,
                                                                    1u,
                                                                    len,
                                                                    len,
                                                                    realProductEnabled,
                                                                    imagProductEnabled,
                                                                    dzdcProductMask);
            block.sync();

            if (S1 > WarpLocalStages + 1u) {
                NTT::ProcessLoadedTileDITInPlace<SharkFloatParams, Mode>(block,
                                                                         grid,
                                                                         debugCombo,
                                                                         sharedDataA,
                                                                         sharedDataB,
                                                                         sharedDataC,
                                                                         sharedDataD,
                                                                         inverseTwiddles,
                                                                         roots.stage_twiddles_inv,
                                                                         len,
                                                                         WarpLocalStages + 1u,
                                                                         S1 - 1u,
                                                                         cachedStages);
            }

            NTT::ProcessLoadedTileDITFinalStageToGlobal<SharkFloatParams, Mode>(block,
                                                                                grid,
                                                                                debugCombo,
                                                                                sharedDataA,
                                                                                sharedDataB,
                                                                                sharedDataC,
                                                                                sharedDataD,
                                                                                output0,
                                                                                output1,
                                                                                output2,
                                                                                output3,
                                                                                inverseTwiddles,
                                                                                roots.stage_twiddles_inv,
                                                                                tile * TileSize,
                                                                                len,
                                                                                S1,
                                                                                cachedStages);
        } else {
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            for (uint32_t i = rank; i < len; i += blockSize) {
                const uint64_t zReal = sharedDataA[i];
                const uint64_t zImag = sharedDataB[i];
                uint64_t real = 0ull;
                if (realProductEnabled) {
                    const uint64_t sum = AddPSerial(zReal, zImag);
                    const uint64_t difference = SubPSerial(zReal, zImag);
                    real =
                        NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, sum, difference);
                }
                sharedDataA[i] = real;

                uint64_t imag = 0ull;
                if (imagProductEnabled) {
                    const uint64_t product =
                        NTT::MontgomeryMul<SharkFloatParams>(grid, block, debugCombo, zReal, zImag);
                    imag = AddPSerial(product, product);
                }
                sharedDataB[i] = imag;

                if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                    const uint64_t dzdcRealInput = sharedDataC[i];
                    const uint64_t dzdcImagInput = sharedDataD[i];
                    uint64_t dzdcReal = 0ull;
                    uint64_t dzdcImag = 0ull;
                    if (dzdcProductMask != 0u) {
                        const uint64_t p1 = (dzdcProductMask & HpSharkReferencePlanDzdcP1) != 0u
                                                ? NTT::MontgomeryMul<SharkFloatParams>(
                                                      grid, block, debugCombo, zReal, dzdcRealInput)
                                                : 0ull;
                        const uint64_t p2 = (dzdcProductMask & HpSharkReferencePlanDzdcP2) != 0u
                                                ? NTT::MontgomeryMul<SharkFloatParams>(
                                                      grid, block, debugCombo, zImag, dzdcImagInput)
                                                : 0ull;
                        const uint64_t p3 = (dzdcProductMask & HpSharkReferencePlanDzdcP3) != 0u
                                                ? NTT::MontgomeryMul<SharkFloatParams>(
                                                      grid,
                                                      block,
                                                      debugCombo,
                                                      AddPSerial(zReal, zImag),
                                                      AddPSerial(dzdcRealInput, dzdcImagInput))
                                                : 0ull;
                        const uint64_t realDifference = SubPSerial(p1, p2);
                        const uint64_t imagDifference = SubPSerial(SubPSerial(p3, p1), p2);
                        dzdcReal = AddPSerial(realDifference, realDifference);
                        dzdcImag = AddPSerial(imagDifference, imagDifference);
                    }
                    sharedDataC[i] = dzdcReal;
                    sharedDataD[i] = dzdcImag;
                }
            }
            block.sync();

            NTT::ProcessLoadedTileDITInPlace<SharkFloatParams, Mode>(block,
                                                                     grid,
                                                                     debugCombo,
                                                                     sharedDataA,
                                                                     sharedDataB,
                                                                     sharedDataC,
                                                                     sharedDataD,
                                                                     inverseTwiddles,
                                                                     roots.stage_twiddles_inv,
                                                                     len,
                                                                     1u,
                                                                     S1,
                                                                     cachedStages);
            for (uint32_t i = rank; i < len; i += blockSize) {
                output0[tile * TileSize + i] = sharedDataA[i];
                output1[tile * TileSize + i] = sharedDataB[i];
                if constexpr (Mode == NTT::Multiway::FourWay) {
                    output2[tile * TileSize + i] = sharedDataC[i];
                    output3[tile * TileSize + i] = sharedDataD[i];
                }
            }
        }
        if (hasNextTile)
            block.sync();
    }
    grid.sync();
}

template <class IntT>
__device__ uint32_t
FunnelShiftRight(const IntT *SharkRestrict data, int index, int count, int bitOffset)
{
    const int wordOffset = bitOffset / 32;
    const int bit = bitOffset % 32;
    const uint32_t low =
        (index + wordOffset >= count) ? 0u : static_cast<uint32_t>(data[index + wordOffset]);
    if (bit == 0)
        return low;
    const uint32_t high =
        (index + wordOffset + 1 >= count) ? 0u : static_cast<uint32_t>(data[index + wordOffset + 1]);
    return (low >> bit) | (high << (32 - bit));
}

template <class IntT>
__device__ uint32_t
FunnelShiftLeft(const IntT *SharkRestrict data, int index, int count, int bitOffset)
{
    const int wordOffset = bitOffset / 32;
    const int bit = bitOffset % 32;
    const uint32_t low = (index - wordOffset < 0) ? 0u : static_cast<uint32_t>(data[index - wordOffset]);
    if (bit == 0)
        return low;
    const uint32_t high =
        (index - wordOffset - 1 < 0) ? 0u : static_cast<uint32_t>(data[index - wordOffset - 1]);
    return (low << bit) | (high >> (32 - bit));
}

static __device__ SharkForceInlineReleaseOnly int64_t
SignedResidueContribution(uint64_t residue,
                          uint64_t coefficientIndex,
                          uint32_t limbIndex,
                          uint32_t bitsPerCoefficient,
                          uint64_t halfPrime,
                          uint64_t outputBitOffset)
{
    if (residue == 0)
        return 0;

    const bool negative = residue > halfPrime;
    const uint64_t magnitude = negative ? SharkNTT::MagicPrime - residue : residue;
    const uint64_t shiftedBits =
        outputBitOffset + coefficientIndex * static_cast<uint64_t>(bitsPerCoefficient);
    const uint32_t q = static_cast<uint32_t>(shiftedBits >> 5);
    if (q > limbIndex || limbIndex - q > 3)
        return 0;

    const int r = static_cast<int>(shiftedBits & 31);
    const uint64_t lo = r == 0 ? magnitude : magnitude << r;
    const uint64_t hi = r == 0 ? 0ull : magnitude >> (64 - r);
    uint32_t contribution = 0;
    switch (limbIndex - q) {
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
    return negative ? -static_cast<int64_t>(contribution) : static_cast<int64_t>(contribution);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly int64_t
SignedLinearLimbContribution(const HpSharkFloat<SharkFloatParams> *SharkRestrict value,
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

template <class SharkFloatParams, bool Normalize>
__device__ int64_t
UnpackAlignedResidueLimbContribution(cooperative_groups::grid_group &grid,
                                     cooperative_groups::thread_block &block,
                                     DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                     const uint64_t *SharkRestrict spectrum,
                                     const SharkNTT::Plan &plan,
                                     const SharkNTT::RootTables &roots,
                                     uint32_t coefficientCount,
                                     uint64_t productBitOffset,
                                     const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue,
                                     uint32_t linearInputBitOffset,
                                     uint64_t linearBitOffset,
                                     uint32_t limbIndex)
{
    const uint64_t halfPrime = (SharkNTT::MagicPrime - 1ull) >> 1;
    const uint64_t firstBit = limbIndex >= 3 ? static_cast<uint64_t>(limbIndex - 3) * 32ull : 0ull;
    const uint64_t lastBit = (static_cast<uint64_t>(limbIndex) + 1ull) * 32ull - 1ull;
    const uint64_t firstCoefficient = firstBit > productBitOffset
                                          ? (firstBit - productBitOffset) / static_cast<uint64_t>(plan.b)
                                          : 0ull;
    const uint64_t lastCoefficient = lastBit >= productBitOffset
                                         ? (lastBit - productBitOffset) / static_cast<uint64_t>(plan.b)
                                         : 0ull;
    int64_t total = 0;
    if (firstBit >= productBitOffset || productBitOffset <= lastBit) {
        for (uint64_t i = firstCoefficient; i <= lastCoefficient && i < coefficientCount; ++i) {
            uint64_t residue = spectrum[i];
            if constexpr (Normalize)
                residue = NTT::MontgomeryMul<SharkFloatParams>(
                    grid, block, debugCombo, spectrum[i], roots.Ninv);
            total += SignedResidueContribution(
                residue, i, limbIndex, static_cast<uint32_t>(plan.b), halfPrime, productBitOffset);
        }
    }
    return total +
           SignedLinearLimbContribution(linearValue, linearInputBitOffset, linearBitOffset, limbIndex);
}

template <class SharkFloatParams>
__device__ void
GatherLinearToSignedLimbsBatch(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue0,
                               uint32_t linearInputBitOffset0,
                               int64_t *SharkRestrict limbs0,
                               const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue1,
                               uint32_t linearInputBitOffset1,
                               int64_t *SharkRestrict limbs1,
                               uint32_t limbCount)
{
    const uint32_t rank = GridThreadRank(block);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t j = rank; j < limbCount; j += gridSize) {
        limbs0[j] = SignedLinearLimbContribution(linearValue0, linearInputBitOffset0, 0, j);
        limbs1[j] = SignedLinearLimbContribution(linearValue1, linearInputBitOffset1, 0, j);
    }
    grid.sync();
}

template <class SharkFloatParams>
__device__ void
GatherLinearToSignedLimbsBatch(cooperative_groups::grid_group &grid,
                               cooperative_groups::thread_block &block,
                               const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue0,
                               uint32_t linearInputBitOffset0,
                               int64_t *SharkRestrict limbs0,
                               const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue1,
                               uint32_t linearInputBitOffset1,
                               int64_t *SharkRestrict limbs1,
                               const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue2,
                               uint32_t linearInputBitOffset2,
                               int64_t *SharkRestrict limbs2,
                               const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue3,
                               uint32_t linearInputBitOffset3,
                               int64_t *SharkRestrict limbs3,
                               uint32_t limbCount)
{
    const uint32_t rank = GridThreadRank(block);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t j = rank; j < limbCount; j += gridSize) {
        limbs0[j] = SignedLinearLimbContribution(linearValue0, linearInputBitOffset0, 0, j);
        limbs1[j] = SignedLinearLimbContribution(linearValue1, linearInputBitOffset1, 0, j);
        limbs2[j] = SignedLinearLimbContribution(linearValue2, linearInputBitOffset2, 0, j);
        limbs3[j] = SignedLinearLimbContribution(linearValue3, linearInputBitOffset3, 0, j);
    }
    grid.sync();
}

enum class AlignedUnpackMode : uint8_t { NormalizedMontgomery, StandardResidue };

template <class SharkFloatParams, AlignedUnpackMode Mode>
__device__ void UnpackAlignedResiduesToSignedLimbsB16(
    cooperative_groups::grid_group &grid,
    cooperative_groups::thread_block &block,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    const uint64_t *SharkRestrict spectrum,
    const SharkNTT::Plan &plan,
    const SharkNTT::RootTables &roots,
    uint32_t coefficientCount,
    uint64_t productBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue,
    uint32_t linearInputBitOffset,
    uint64_t linearBitOffset,
    int64_t *SharkRestrict limbs,
    uint32_t limbCount);

template <class SharkFloatParams, AlignedUnpackMode Mode>
__device__ void
UnpackAlignedResiduesToSignedLimbsOne(cooperative_groups::grid_group &grid,
                                      cooperative_groups::thread_block &block,
                                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                      const uint64_t *SharkRestrict spectrum,
                                      const SharkNTT::Plan &plan,
                                      const SharkNTT::RootTables &roots,
                                      uint32_t coefficientCount,
                                      uint64_t productBitOffset,
                                      const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue,
                                      uint32_t linearInputBitOffset,
                                      uint64_t linearBitOffset,
                                      int64_t *SharkRestrict limbs,
                                      uint32_t limbCount)
{
    if (plan.b == 16) {
        UnpackAlignedResiduesToSignedLimbsB16<SharkFloatParams, Mode>(grid,
                                                                      block,
                                                                      debugCombo,
                                                                      spectrum,
                                                                      plan,
                                                                      roots,
                                                                      coefficientCount,
                                                                      productBitOffset,
                                                                      linearValue,
                                                                      linearInputBitOffset,
                                                                      linearBitOffset,
                                                                      limbs,
                                                                      limbCount);
        return;
    }

    const uint64_t halfPrime = (SharkNTT::MagicPrime - 1ull) >> 1;
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    for (uint32_t limbIndex = GridThreadRank(block); limbIndex < limbCount; limbIndex += gridSize) {
        limbs[limbIndex] =
            UnpackAlignedResidueLimbContribution<SharkFloatParams,
                                                 Mode == AlignedUnpackMode::NormalizedMontgomery>(
                grid,
                block,
                debugCombo,
                spectrum,
                plan,
                roots,
                coefficientCount,
                productBitOffset,
                linearValue,
                linearInputBitOffset,
                linearBitOffset,
                limbIndex);
    }
}

template <class SharkFloatParams, AlignedUnpackMode Mode>
__device__ void
UnpackAlignedResiduesToSignedLimbsBatch(cooperative_groups::grid_group &grid,
                                        cooperative_groups::thread_block &block,
                                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                        const SharkNTT::Plan &plan,
                                        const SharkNTT::RootTables &roots,
                                        const uint64_t *SharkRestrict spectrum0,
                                        uint32_t coefficientCount0,
                                        uint64_t productBitOffset0,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue0,
                                        uint32_t linearInputBitOffset0,
                                        uint64_t linearBitOffset0,
                                        int64_t *SharkRestrict limbs0,
                                        const uint64_t *SharkRestrict spectrum1,
                                        uint32_t coefficientCount1,
                                        uint64_t productBitOffset1,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue1,
                                        uint32_t linearInputBitOffset1,
                                        uint64_t linearBitOffset1,
                                        int64_t *SharkRestrict limbs1,
                                        uint32_t limbCount)
{
    UnpackAlignedResiduesToSignedLimbsOne<SharkFloatParams, Mode>(grid,
                                                                  block,
                                                                  debugCombo,
                                                                  spectrum0,
                                                                  plan,
                                                                  roots,
                                                                  coefficientCount0,
                                                                  productBitOffset0,
                                                                  linearValue0,
                                                                  linearInputBitOffset0,
                                                                  linearBitOffset0,
                                                                  limbs0,
                                                                  limbCount);
    UnpackAlignedResiduesToSignedLimbsOne<SharkFloatParams, Mode>(grid,
                                                                  block,
                                                                  debugCombo,
                                                                  spectrum1,
                                                                  plan,
                                                                  roots,
                                                                  coefficientCount1,
                                                                  productBitOffset1,
                                                                  linearValue1,
                                                                  linearInputBitOffset1,
                                                                  linearBitOffset1,
                                                                  limbs1,
                                                                  limbCount);
}

template <class SharkFloatParams, AlignedUnpackMode Mode>
__device__ void
UnpackAlignedResiduesToSignedLimbsBatch(cooperative_groups::grid_group &grid,
                                        cooperative_groups::thread_block &block,
                                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                        const SharkNTT::Plan &plan,
                                        const SharkNTT::RootTables &roots,
                                        const uint64_t *SharkRestrict spectrum0,
                                        uint32_t coefficientCount0,
                                        uint64_t productBitOffset0,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue0,
                                        uint32_t linearInputBitOffset0,
                                        uint64_t linearBitOffset0,
                                        int64_t *SharkRestrict limbs0,
                                        const uint64_t *SharkRestrict spectrum1,
                                        uint32_t coefficientCount1,
                                        uint64_t productBitOffset1,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue1,
                                        uint32_t linearInputBitOffset1,
                                        uint64_t linearBitOffset1,
                                        int64_t *SharkRestrict limbs1,
                                        const uint64_t *SharkRestrict spectrum2,
                                        uint32_t coefficientCount2,
                                        uint64_t productBitOffset2,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue2,
                                        uint32_t linearInputBitOffset2,
                                        uint64_t linearBitOffset2,
                                        int64_t *SharkRestrict limbs2,
                                        const uint64_t *SharkRestrict spectrum3,
                                        uint32_t coefficientCount3,
                                        uint64_t productBitOffset3,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue3,
                                        uint32_t linearInputBitOffset3,
                                        uint64_t linearBitOffset3,
                                        int64_t *SharkRestrict limbs3,
                                        uint32_t limbCount)
{
    UnpackAlignedResiduesToSignedLimbsOne<SharkFloatParams, Mode>(grid,
                                                                  block,
                                                                  debugCombo,
                                                                  spectrum0,
                                                                  plan,
                                                                  roots,
                                                                  coefficientCount0,
                                                                  productBitOffset0,
                                                                  linearValue0,
                                                                  linearInputBitOffset0,
                                                                  linearBitOffset0,
                                                                  limbs0,
                                                                  limbCount);
    UnpackAlignedResiduesToSignedLimbsOne<SharkFloatParams, Mode>(grid,
                                                                  block,
                                                                  debugCombo,
                                                                  spectrum1,
                                                                  plan,
                                                                  roots,
                                                                  coefficientCount1,
                                                                  productBitOffset1,
                                                                  linearValue1,
                                                                  linearInputBitOffset1,
                                                                  linearBitOffset1,
                                                                  limbs1,
                                                                  limbCount);
    UnpackAlignedResiduesToSignedLimbsOne<SharkFloatParams, Mode>(grid,
                                                                  block,
                                                                  debugCombo,
                                                                  spectrum2,
                                                                  plan,
                                                                  roots,
                                                                  coefficientCount2,
                                                                  productBitOffset2,
                                                                  linearValue2,
                                                                  linearInputBitOffset2,
                                                                  linearBitOffset2,
                                                                  limbs2,
                                                                  limbCount);
    UnpackAlignedResiduesToSignedLimbsOne<SharkFloatParams, Mode>(grid,
                                                                  block,
                                                                  debugCombo,
                                                                  spectrum3,
                                                                  plan,
                                                                  roots,
                                                                  coefficientCount3,
                                                                  productBitOffset3,
                                                                  linearValue3,
                                                                  linearInputBitOffset3,
                                                                  linearBitOffset3,
                                                                  limbs3,
                                                                  limbCount);
}

static __device__ SharkForceInlineReleaseOnly uint64_t
ShuffleUint64(unsigned mask, uint64_t value, int sourceLane)
{
    const uint32_t low = __shfl_sync(mask, static_cast<uint32_t>(value), sourceLane);
    const uint32_t high = __shfl_sync(mask, static_cast<uint32_t>(value >> 32), sourceLane);
    return (static_cast<uint64_t>(high) << 32) | low;
}

static __device__ SharkForceInlineReleaseOnly uint64_t
ShuffleUpUint64(unsigned mask, uint64_t value, unsigned delta)
{
    const uint32_t low = __shfl_up_sync(mask, static_cast<uint32_t>(value), delta);
    const uint32_t high = __shfl_up_sync(mask, static_cast<uint32_t>(value >> 32), delta);
    return (static_cast<uint64_t>(high) << 32) | low;
}

template <class SharkFloatParams, AlignedUnpackMode Mode>
static __device__ SharkForceInlineReleaseOnly uint64_t
NormalizeB16ResidueForTile(cooperative_groups::grid_group &grid,
                           cooperative_groups::thread_block &block,
                           DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                           const uint64_t *SharkRestrict spectrum,
                           const SharkNTT::RootTables &roots,
                           uint32_t coefficientCount,
                           uint64_t firstCoefficient,
                           uint64_t lastCoefficient,
                           int64_t coefficientIndex)
{
    if (coefficientIndex < 0)
        return 0;
    const uint64_t index = static_cast<uint64_t>(coefficientIndex);
    if (index < firstCoefficient || index > lastCoefficient || index >= coefficientCount)
        return 0;
    if constexpr (Mode == AlignedUnpackMode::NormalizedMontgomery)
        return NTT::MontgomeryMul<SharkFloatParams>(
            grid, block, debugCombo, spectrum[index], roots.Ninv);
    return spectrum[index];
}

static __device__ SharkForceInlineReleaseOnly void
SignedB16ShiftPieces(uint64_t residue,
                     uint32_t shift,
                     uint64_t halfPrime,
                     int64_t &piece0,
                     int64_t &piece1,
                     int64_t &piece2)
{
    if (residue == 0ull) {
        piece0 = 0;
        piece1 = 0;
        piece2 = 0;
        return;
    }

    const bool negative = residue > halfPrime;
    const uint64_t magnitude = negative ? SharkNTT::MagicPrime - residue : residue;
    const uint32_t magnitudeHigh = static_cast<uint32_t>(magnitude >> 32u);
    const uint32_t value0 = static_cast<uint32_t>(magnitude << shift);
    const uint32_t value1 =
        shift == 0u ? magnitudeHigh : static_cast<uint32_t>(magnitude >> (32u - shift));
    const uint32_t value2 = shift == 0u ? 0u : static_cast<uint32_t>(magnitude >> (64u - shift));
    piece0 = negative ? -static_cast<int64_t>(value0) : static_cast<int64_t>(value0);
    piece1 = negative ? -static_cast<int64_t>(value1) : static_cast<int64_t>(value1);
    piece2 = negative ? -static_cast<int64_t>(value2) : static_cast<int64_t>(value2);
}

template <class SharkFloatParams, AlignedUnpackMode Mode>
static __device__ SharkForceInlineReleaseOnly int64_t
ComputeAlignedB16SignedLimb(cooperative_groups::grid_group &grid,
                            cooperative_groups::thread_block &block,
                            DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                            const uint64_t *SharkRestrict spectrum,
                            const SharkNTT::Plan &plan,
                            const SharkNTT::RootTables &roots,
                            uint32_t coefficientCount,
                            uint64_t productBitOffset,
                            const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue,
                            uint32_t linearInputBitOffset,
                            uint64_t linearBitOffset,
                            uint32_t limbBegin,
                            uint32_t tileLimbCount,
                            uint32_t laneIndex)
{
    constexpr unsigned FullWarpMask = 0xFFFF'FFFFu;
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Wide &&
                  Mode == AlignedUnpackMode::StandardResidue) {
        if (plan.b == 20) {
            if (laneIndex >= tileLimbCount)
                return 0;
            const uint32_t index = limbBegin + laneIndex;
            int64_t sum =
                SignedLinearLimbContribution(linearValue, linearInputBitOffset, linearBitOffset, index);
            const uint64_t end = (static_cast<uint64_t>(index) + 1u) * 32u - 1u;
            if (coefficientCount && productBitOffset <= end) {
                // Wide.window: the final five starts below the upper edge
                // cover every contributing piece of a 64-bit signed residue.
                const uint32_t last = static_cast<uint32_t>((end - productBitOffset) / 20u);
#pragma unroll
                for (uint32_t lag = 0; lag < 5u; ++lag) {
                    const uint32_t k = last - lag;
                    if (lag <= last && k < coefficientCount)
                        sum += SignedResidueContribution(spectrum[k],
                                                         k,
                                                         index,
                                                         20u,
                                                         (SharkNTT::MagicPrime - 1u) >> 1u,
                                                         productBitOffset);
                }
            }
            return sum;
        }
    }
    MattsCudaAssert(plan.b == 16);
    const uint32_t limbIndex = limbBegin + laneIndex;
    const bool limbIsValid = laneIndex < tileLimbCount;
    const uint32_t limbEnd = limbBegin + tileLimbCount - 1u;
    const int64_t productLimbOffset = static_cast<int64_t>(productBitOffset >> 5u);
    const uint32_t productResidualBitOffset = static_cast<uint32_t>(productBitOffset & 31ull);
    const uint64_t halfPrime = (SharkNTT::MagicPrime - 1ull) >> 1;

    const uint64_t firstBit = limbBegin >= 3u ? static_cast<uint64_t>(limbBegin - 3u) * 32ull : 0ull;
    const uint64_t lastBit = (static_cast<uint64_t>(limbEnd) + 1ull) * 32ull - 1ull;
    const bool productOverlapsTile = productBitOffset <= lastBit;
    uint64_t firstCoefficient = 0;
    uint64_t lastCoefficient = 0;
    if (productOverlapsTile) {
        firstCoefficient =
            firstBit > productBitOffset ? (firstBit - productBitOffset + 15ull) / 16ull : 0ull;
        lastCoefficient = (lastBit - productBitOffset) / 16ull;
        if (coefficientCount != 0u && lastCoefficient >= coefficientCount)
            lastCoefficient = static_cast<uint64_t>(coefficientCount - 1u);
    }
    const bool hasProduct = productOverlapsTile && coefficientCount != 0u &&
                            firstCoefficient <= lastCoefficient && firstCoefficient < coefficientCount;

    int64_t total = limbIsValid ? SignedLinearLimbContribution(
                                      linearValue, linearInputBitOffset, linearBitOffset, limbIndex)
                                : 0;
    if (!hasProduct)
        return total;

    const int64_t pairIndex = static_cast<int64_t>(limbIndex) - productLimbOffset;
    const int64_t evenCoefficientIndex = pairIndex * 2ll;
    const int64_t oddCoefficientIndex = evenCoefficientIndex + 1ll;
    const uint64_t evenResidue =
        NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                           block,
                                                           debugCombo,
                                                           spectrum,
                                                           roots,
                                                           coefficientCount,
                                                           firstCoefficient,
                                                           lastCoefficient,
                                                           evenCoefficientIndex);
    const uint64_t oddResidue = NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                                   block,
                                                                                   debugCombo,
                                                                                   spectrum,
                                                                                   roots,
                                                                                   coefficientCount,
                                                                                   firstCoefficient,
                                                                                   lastCoefficient,
                                                                                   oddCoefficientIndex);

    uint64_t haloEven1Residue = 0;
    uint64_t haloEven2Residue = 0;
    uint64_t haloOdd1Residue = 0;
    uint64_t haloOdd2Residue = 0;
    uint64_t haloOdd3Residue = 0;
    if (laneIndex == 0u) {
        const int64_t tilePairIndex = static_cast<int64_t>(limbBegin) - productLimbOffset;
        haloEven1Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 1ll) * 2ll);
        haloEven2Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 2ll) * 2ll);
        haloOdd1Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 1ll) * 2ll + 1ll);
        haloOdd2Residue =
            NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                               block,
                                                               debugCombo,
                                                               spectrum,
                                                               roots,
                                                               coefficientCount,
                                                               firstCoefficient,
                                                               lastCoefficient,
                                                               (tilePairIndex - 2ll) * 2ll + 1ll);
        if (productResidualBitOffset >= 16u) {
            haloOdd3Residue =
                NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   spectrum,
                                                                   roots,
                                                                   coefficientCount,
                                                                   firstCoefficient,
                                                                   lastCoefficient,
                                                                   (tilePairIndex - 3ll) * 2ll + 1ll);
        }
    }

    const uint32_t oddShift =
        productResidualBitOffset < 16u ? productResidualBitOffset + 16u : productResidualBitOffset - 16u;
    int64_t evenPiece0 = 0;
    int64_t evenPiece1 = 0;
    int64_t evenPiece2 = 0;
    int64_t oddPiece0 = 0;
    int64_t oddPiece1 = 0;
    int64_t oddPiece2 = 0;
    SignedB16ShiftPieces(
        evenResidue, productResidualBitOffset, halfPrime, evenPiece0, evenPiece1, evenPiece2);
    SignedB16ShiftPieces(oddResidue, oddShift, halfPrime, oddPiece0, oddPiece1, oddPiece2);

    int64_t haloEven1Piece0 = 0;
    int64_t haloEven1Piece1 = 0;
    int64_t haloEven1Piece2 = 0;
    int64_t haloEven2Piece0 = 0;
    int64_t haloEven2Piece1 = 0;
    int64_t haloEven2Piece2 = 0;
    int64_t haloOdd1Piece0 = 0;
    int64_t haloOdd1Piece1 = 0;
    int64_t haloOdd1Piece2 = 0;
    int64_t haloOdd2Piece0 = 0;
    int64_t haloOdd2Piece1 = 0;
    int64_t haloOdd2Piece2 = 0;
    int64_t haloOdd3Piece0 = 0;
    int64_t haloOdd3Piece1 = 0;
    int64_t haloOdd3Piece2 = 0;
    if (laneIndex == 0u) {
        SignedB16ShiftPieces(haloEven1Residue,
                             productResidualBitOffset,
                             halfPrime,
                             haloEven1Piece0,
                             haloEven1Piece1,
                             haloEven1Piece2);
        SignedB16ShiftPieces(haloEven2Residue,
                             productResidualBitOffset,
                             halfPrime,
                             haloEven2Piece0,
                             haloEven2Piece1,
                             haloEven2Piece2);
        SignedB16ShiftPieces(
            haloOdd1Residue, oddShift, halfPrime, haloOdd1Piece0, haloOdd1Piece1, haloOdd1Piece2);
        SignedB16ShiftPieces(
            haloOdd2Residue, oddShift, halfPrime, haloOdd2Piece0, haloOdd2Piece1, haloOdd2Piece2);
        if (productResidualBitOffset >= 16u) {
            SignedB16ShiftPieces(
                haloOdd3Residue, oddShift, halfPrime, haloOdd3Piece0, haloOdd3Piece1, haloOdd3Piece2);
        }
    }

    haloEven1Piece1 =
        static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloEven1Piece1), 0));
    haloEven2Piece2 =
        static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloEven2Piece2), 0));
    haloEven1Piece2 =
        static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloEven1Piece2), 0));
    if (productResidualBitOffset < 16u) {
        haloOdd1Piece1 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece1), 0));
        haloOdd2Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd2Piece2), 0));
        haloOdd1Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece2), 0));
    } else {
        haloOdd1Piece0 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece0), 0));
        haloOdd2Piece1 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd2Piece1), 0));
        haloOdd3Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd3Piece2), 0));
        haloOdd1Piece1 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece1), 0));
        haloOdd2Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd2Piece2), 0));
        haloOdd1Piece2 =
            static_cast<int64_t>(ShuffleUint64(FullWarpMask, static_cast<uint64_t>(haloOdd1Piece2), 0));
    }

    int64_t evenPrevious =
        static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(evenPiece1), 1u));
    int64_t evenTwoBack =
        static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(evenPiece2), 2u));
    if (laneIndex == 0u) {
        evenPrevious = haloEven1Piece1;
        evenTwoBack = haloEven2Piece2;
    } else if (laneIndex == 1u) {
        evenTwoBack = haloEven1Piece2;
    }

    total += evenPiece0 + evenPrevious + evenTwoBack;

    if (productResidualBitOffset < 16u) {
        int64_t oddPrevious =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece1), 1u));
        int64_t oddTwoBack =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece2), 2u));
        if (laneIndex == 0u) {
            oddPrevious = haloOdd1Piece1;
            oddTwoBack = haloOdd2Piece2;
        } else if (laneIndex == 1u) {
            oddTwoBack = haloOdd1Piece2;
        }
        total += oddPiece0 + oddPrevious + oddTwoBack;
    } else {
        int64_t oddPrevious =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece0), 1u));
        int64_t oddTwoBack =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece1), 2u));
        int64_t oddThreeBack =
            static_cast<int64_t>(ShuffleUpUint64(FullWarpMask, static_cast<uint64_t>(oddPiece2), 3u));
        if (laneIndex == 0u) {
            oddPrevious = haloOdd1Piece0;
            oddTwoBack = haloOdd2Piece1;
            oddThreeBack = haloOdd3Piece2;
        } else if (laneIndex == 1u) {
            oddTwoBack = haloOdd1Piece1;
            oddThreeBack = haloOdd2Piece2;
        } else if (laneIndex == 2u) {
            oddThreeBack = haloOdd1Piece2;
        }
        total += oddPrevious + oddTwoBack + oddThreeBack;
    }

    return limbIsValid ? total : 0;
}

template <class SharkFloatParams, AlignedUnpackMode Mode>
__device__ void
UnpackAlignedResiduesToSignedLimbsB16(cooperative_groups::grid_group &grid,
                                      cooperative_groups::thread_block &block,
                                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                      const uint64_t *SharkRestrict spectrum,
                                      const SharkNTT::Plan &plan,
                                      const SharkNTT::RootTables &roots,
                                      uint32_t coefficientCount,
                                      uint64_t productBitOffset,
                                      const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue,
                                      uint32_t linearInputBitOffset,
                                      uint64_t linearBitOffset,
                                      int64_t *SharkRestrict limbs,
                                      uint32_t limbCount)
{
    MattsCudaAssert(plan.b == 16);
    constexpr uint32_t WarpSize = 32u;
    constexpr unsigned FullWarpMask = 0xFFFF'FFFFu;
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t laneIndex = threadIndex & (WarpSize - 1u);
    const uint32_t warpIndexInBlock = threadIndex / WarpSize;
    const uint32_t warpsPerBlock = static_cast<uint32_t>(block.dim_threads().x / WarpSize);
    const uint32_t globalWarpIndex =
        static_cast<uint32_t>(block.group_index().x) * warpsPerBlock + warpIndexInBlock;
    const uint32_t gridWarpCount = static_cast<uint32_t>(grid.size() / WarpSize);
    const uint32_t tileCount = (limbCount + WarpSize - 1u) / WarpSize;
    const int64_t productLimbOffset = static_cast<int64_t>(productBitOffset >> 5u);
    const uint32_t productResidualBitOffset = static_cast<uint32_t>(productBitOffset & 31ull);
    const uint64_t halfPrime = (SharkNTT::MagicPrime - 1ull) >> 1;

    for (uint32_t tileIndex = globalWarpIndex; tileIndex < tileCount; tileIndex += gridWarpCount) {
        const uint32_t limbBegin = tileIndex * WarpSize;
        const uint32_t remainingLimbs = limbCount - limbBegin;
        const uint32_t tileLimbCount = remainingLimbs < WarpSize ? remainingLimbs : WarpSize;
        const uint32_t limbEnd = limbBegin + tileLimbCount - 1u;
        const uint32_t limbIndex = limbBegin + laneIndex;
        const bool limbIsValid = laneIndex < tileLimbCount;

        const uint64_t firstBit = limbBegin >= 3u ? static_cast<uint64_t>(limbBegin - 3u) * 32ull : 0ull;
        const uint64_t lastBit = (static_cast<uint64_t>(limbEnd) + 1ull) * 32ull - 1ull;
        const bool productOverlapsTile = productBitOffset <= lastBit;
        uint64_t firstCoefficient = 0;
        uint64_t lastCoefficient = 0;
        if (productOverlapsTile) {
            firstCoefficient =
                firstBit > productBitOffset ? (firstBit - productBitOffset + 15ull) / 16ull : 0ull;
            lastCoefficient = (lastBit - productBitOffset) / 16ull;
            if (coefficientCount != 0u && lastCoefficient >= coefficientCount)
                lastCoefficient = static_cast<uint64_t>(coefficientCount - 1u);
        }
        const bool hasProduct = productOverlapsTile && coefficientCount != 0u &&
                                firstCoefficient <= lastCoefficient &&
                                firstCoefficient < coefficientCount;

        int64_t total = limbIsValid ? SignedLinearLimbContribution(
                                          linearValue, linearInputBitOffset, linearBitOffset, limbIndex)
                                    : 0;
        if (hasProduct) {
            const int64_t pairIndex = static_cast<int64_t>(limbIndex) - productLimbOffset;
            const int64_t localEvenCoefficient = pairIndex * 2ll;
            const int64_t localOddCoefficient = localEvenCoefficient + 1ll;
            const uint64_t evenResidue =
                NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   spectrum,
                                                                   roots,
                                                                   coefficientCount,
                                                                   firstCoefficient,
                                                                   lastCoefficient,
                                                                   localEvenCoefficient);
            const uint64_t oddResidue =
                NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   spectrum,
                                                                   roots,
                                                                   coefficientCount,
                                                                   firstCoefficient,
                                                                   lastCoefficient,
                                                                   localOddCoefficient);

            uint64_t haloEven1 = 0;
            uint64_t haloEven2 = 0;
            uint64_t haloEven3 = 0;
            uint64_t haloOdd1 = 0;
            uint64_t haloOdd2 = 0;
            uint64_t haloOdd3 = 0;
            uint64_t haloOdd4 = 0;
            if (laneIndex == 0u) {
                const int64_t tilePairIndex = static_cast<int64_t>(limbBegin) - productLimbOffset;
                haloEven1 =
                    NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                       block,
                                                                       debugCombo,
                                                                       spectrum,
                                                                       roots,
                                                                       coefficientCount,
                                                                       firstCoefficient,
                                                                       lastCoefficient,
                                                                       (tilePairIndex - 1ll) * 2ll);
                haloEven2 =
                    NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                       block,
                                                                       debugCombo,
                                                                       spectrum,
                                                                       roots,
                                                                       coefficientCount,
                                                                       firstCoefficient,
                                                                       lastCoefficient,
                                                                       (tilePairIndex - 2ll) * 2ll);
                haloEven3 =
                    NormalizeB16ResidueForTile<SharkFloatParams, Mode>(grid,
                                                                       block,
                                                                       debugCombo,
                                                                       spectrum,
                                                                       roots,
                                                                       coefficientCount,
                                                                       firstCoefficient,
                                                                       lastCoefficient,
                                                                       (tilePairIndex - 3ll) * 2ll);
                haloOdd1 = NormalizeB16ResidueForTile<SharkFloatParams, Mode>(
                    grid,
                    block,
                    debugCombo,
                    spectrum,
                    roots,
                    coefficientCount,
                    firstCoefficient,
                    lastCoefficient,
                    (tilePairIndex - 1ll) * 2ll + 1ll);
                haloOdd2 = NormalizeB16ResidueForTile<SharkFloatParams, Mode>(
                    grid,
                    block,
                    debugCombo,
                    spectrum,
                    roots,
                    coefficientCount,
                    firstCoefficient,
                    lastCoefficient,
                    (tilePairIndex - 2ll) * 2ll + 1ll);
                haloOdd3 = NormalizeB16ResidueForTile<SharkFloatParams, Mode>(
                    grid,
                    block,
                    debugCombo,
                    spectrum,
                    roots,
                    coefficientCount,
                    firstCoefficient,
                    lastCoefficient,
                    (tilePairIndex - 3ll) * 2ll + 1ll);
                haloOdd4 = NormalizeB16ResidueForTile<SharkFloatParams, Mode>(
                    grid,
                    block,
                    debugCombo,
                    spectrum,
                    roots,
                    coefficientCount,
                    firstCoefficient,
                    lastCoefficient,
                    (tilePairIndex - 4ll) * 2ll + 1ll);
            }

            const uint64_t broadcastHaloEven1 = ShuffleUint64(FullWarpMask, haloEven1, 0);
            const uint64_t broadcastHaloEven2 = ShuffleUint64(FullWarpMask, haloEven2, 0);
            const uint64_t broadcastHaloEven3 = ShuffleUint64(FullWarpMask, haloEven3, 0);
            const uint64_t broadcastHaloOdd1 = ShuffleUint64(FullWarpMask, haloOdd1, 0);
            const uint64_t broadcastHaloOdd2 = ShuffleUint64(FullWarpMask, haloOdd2, 0);
            const uint64_t broadcastHaloOdd3 = ShuffleUint64(FullWarpMask, haloOdd3, 0);
            const uint64_t broadcastHaloOdd4 = ShuffleUint64(FullWarpMask, haloOdd4, 0);

            for (uint32_t distance = 0; distance < 4u; ++distance) {
                const int sourceLane = static_cast<int>(laneIndex) - static_cast<int>(distance);
                const int safeSourceLane = sourceLane >= 0 ? sourceLane : 0;
                uint64_t even = ShuffleUint64(FullWarpMask, evenResidue, safeSourceLane);
                uint64_t odd = 0;
                if (sourceLane < 0) {
                    switch (distance) {
                        case 1u:
                            even = broadcastHaloEven1;
                            break;
                        case 2u:
                            even = broadcastHaloEven2;
                            break;
                        default:
                            even = broadcastHaloEven3;
                            break;
                    }
                }

                if (productResidualBitOffset < 16u) {
                    odd = ShuffleUint64(FullWarpMask, oddResidue, safeSourceLane);
                    if (sourceLane < 0) {
                        switch (distance) {
                            case 1u:
                                odd = broadcastHaloOdd1;
                                break;
                            case 2u:
                                odd = broadcastHaloOdd2;
                                break;
                            default:
                                odd = broadcastHaloOdd3;
                                break;
                        }
                    }
                } else {
                    const int oddSourceLane = sourceLane - 1;
                    const int safeOddSourceLane = oddSourceLane >= 0 ? oddSourceLane : 0;
                    odd = ShuffleUint64(FullWarpMask, oddResidue, safeOddSourceLane);
                    if (oddSourceLane < 0) {
                        switch (distance) {
                            case 0u:
                                odd = broadcastHaloOdd1;
                                break;
                            case 1u:
                                odd = broadcastHaloOdd2;
                                break;
                            case 2u:
                                odd = broadcastHaloOdd3;
                                break;
                            default:
                                odd = broadcastHaloOdd4;
                                break;
                        }
                    }
                }

                if (limbIsValid) {
                    const int64_t evenPairIndex = pairIndex - static_cast<int64_t>(distance);
                    if (evenPairIndex >= 0) {
                        const uint64_t evenCoefficientIndex =
                            static_cast<uint64_t>(evenPairIndex) * 2ull;
                        if (evenCoefficientIndex < coefficientCount)
                            total += SignedResidueContribution(
                                even, evenCoefficientIndex, limbIndex, 16u, halfPrime, productBitOffset);

                        const int64_t oddPairIndex =
                            productResidualBitOffset < 16u ? evenPairIndex : evenPairIndex - 1ll;
                        if (oddPairIndex >= 0) {
                            const uint64_t oddCoefficientIndex =
                                static_cast<uint64_t>(oddPairIndex) * 2ull + 1ull;
                            if (oddCoefficientIndex < coefficientCount)
                                total += SignedResidueContribution(odd,
                                                                   oddCoefficientIndex,
                                                                   limbIndex,
                                                                   16u,
                                                                   halfPrime,
                                                                   productBitOffset);
                        }
                    }
                }
            }
        }

        if (limbIsValid)
            limbs[limbIndex] = total;
    }
}

template <class SharkFloatParams>
__device__ void
InverseAlignedSpectraToSignedLimbsBatch(cooperative_groups::grid_group &grid,
                                        cooperative_groups::thread_block &block,
                                        uint64_t *SharkRestrict sharedData,
                                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                        DebugState<SharkFloatParams> *SharkRestrict debugStates,
                                        const SharkNTT::Plan &plan,
                                        SharkNTT::RootTables &roots,
                                        uint32_t limbCount,
                                        uint64_t *SharkRestrict spectrum0,
                                        uint32_t coefficientCount0,
                                        uint64_t productBitOffset0,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue0,
                                        uint32_t linearInputBitOffset0,
                                        uint64_t linearBitOffset0,
                                        int64_t *SharkRestrict limbs0,
                                        DebugStatePurpose limbsPurpose0,
                                        uint64_t *SharkRestrict spectrum1,
                                        uint32_t coefficientCount1,
                                        uint64_t productBitOffset1,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue1,
                                        uint32_t linearInputBitOffset1,
                                        uint64_t linearBitOffset1,
                                        int64_t *SharkRestrict limbs1,
                                        DebugStatePurpose limbsPurpose1)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    NTTRadix2Batch<SharkFloatParams, true>(
        sharedData, grid, block, debugCombo, spectrum0, spectrum1, activeN, plan.stages, roots);
    UnpackAlignedResiduesToSignedLimbsBatch<SharkFloatParams, AlignedUnpackMode::NormalizedMontgomery>(
        grid,
        block,
        debugCombo,
        plan,
        roots,
        spectrum0,
        coefficientCount0,
        productBitOffset0,
        linearValue0,
        linearInputBitOffset0,
        linearBitOffset0,
        limbs0,
        spectrum1,
        coefficientCount1,
        productBitOffset1,
        linearValue1,
        linearInputBitOffset1,
        linearBitOffset1,
        limbs1,
        limbCount);
    if constexpr (!HpShark::DebugChecksums)
        grid.sync();
    StoreReferenceDebugStateBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    limbsPurpose0,
                                                    reinterpret_cast<const uint64_t *>(limbs0),
                                                    limbsPurpose1,
                                                    reinterpret_cast<const uint64_t *>(limbs1),
                                                    limbCount);
}

template <class SharkFloatParams>
__device__ void
InverseAlignedSpectraToSignedLimbsBatch(cooperative_groups::grid_group &grid,
                                        cooperative_groups::thread_block &block,
                                        uint64_t *SharkRestrict sharedData,
                                        DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                        DebugState<SharkFloatParams> *SharkRestrict debugStates,
                                        const SharkNTT::Plan &plan,
                                        SharkNTT::RootTables &roots,
                                        uint32_t limbCount,
                                        uint64_t *SharkRestrict spectrum0,
                                        uint32_t coefficientCount0,
                                        uint64_t productBitOffset0,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue0,
                                        uint32_t linearInputBitOffset0,
                                        uint64_t linearBitOffset0,
                                        int64_t *SharkRestrict limbs0,
                                        DebugStatePurpose limbsPurpose0,
                                        uint64_t *SharkRestrict spectrum1,
                                        uint32_t coefficientCount1,
                                        uint64_t productBitOffset1,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue1,
                                        uint32_t linearInputBitOffset1,
                                        uint64_t linearBitOffset1,
                                        int64_t *SharkRestrict limbs1,
                                        DebugStatePurpose limbsPurpose1,
                                        uint64_t *SharkRestrict spectrum2,
                                        uint32_t coefficientCount2,
                                        uint64_t productBitOffset2,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue2,
                                        uint32_t linearInputBitOffset2,
                                        uint64_t linearBitOffset2,
                                        int64_t *SharkRestrict limbs2,
                                        DebugStatePurpose limbsPurpose2,
                                        uint64_t *SharkRestrict spectrum3,
                                        uint32_t coefficientCount3,
                                        uint64_t productBitOffset3,
                                        const HpSharkFloat<SharkFloatParams> *SharkRestrict linearValue3,
                                        uint32_t linearInputBitOffset3,
                                        uint64_t linearBitOffset3,
                                        int64_t *SharkRestrict limbs3,
                                        DebugStatePurpose limbsPurpose3)
{
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    NTTRadix2Batch<SharkFloatParams, true>(sharedData,
                                           grid,
                                           block,
                                           debugCombo,
                                           spectrum0,
                                           spectrum1,
                                           spectrum2,
                                           spectrum3,
                                           activeN,
                                           plan.stages,
                                           roots);
    UnpackAlignedResiduesToSignedLimbsBatch<SharkFloatParams, AlignedUnpackMode::NormalizedMontgomery>(
        grid,
        block,
        debugCombo,
        plan,
        roots,
        spectrum0,
        coefficientCount0,
        productBitOffset0,
        linearValue0,
        linearInputBitOffset0,
        linearBitOffset0,
        limbs0,
        spectrum1,
        coefficientCount1,
        productBitOffset1,
        linearValue1,
        linearInputBitOffset1,
        linearBitOffset1,
        limbs1,
        spectrum2,
        coefficientCount2,
        productBitOffset2,
        linearValue2,
        linearInputBitOffset2,
        linearBitOffset2,
        limbs2,
        spectrum3,
        coefficientCount3,
        productBitOffset3,
        linearValue3,
        linearInputBitOffset3,
        linearBitOffset3,
        limbs3,
        limbCount);
    if constexpr (!HpShark::DebugChecksums)
        grid.sync();
    StoreReferenceDebugStateBatch<SharkFloatParams>(debugStates,
                                                    grid,
                                                    block,
                                                    limbsPurpose0,
                                                    reinterpret_cast<const uint64_t *>(limbs0),
                                                    limbsPurpose1,
                                                    reinterpret_cast<const uint64_t *>(limbs1),
                                                    limbsPurpose2,
                                                    reinterpret_cast<const uint64_t *>(limbs2),
                                                    limbsPurpose3,
                                                    reinterpret_cast<const uint64_t *>(limbs3),
                                                    limbCount);
}

constexpr uint32_t FinalizationDigitLengthControl = 0;
constexpr uint32_t FinalizationNegativeControl = 1;
constexpr uint32_t FinalizationLowestNonZeroControl = 2;
constexpr uint32_t FinalizationHighestNonZeroControl = 3;
// Kept as an alias for the legacy non-B16 finalization helpers below.
constexpr uint32_t FinalizationNonZeroReductionControl = FinalizationLowestNonZeroControl;

constexpr int32_t CarryPrefixMin = -8;
constexpr int32_t CarryPrefixMax = 7;
constexpr uint32_t CarryPrefixStateCount = CarryPrefixMax - CarryPrefixMin + 1;
constexpr uint32_t CarryPrefixMaxWarps = 32;
constexpr uint32_t CarryPrefixWarpAggregatesOffset = 0u;
constexpr uint32_t CarryPrefixWarpPrefixesOffset = CarryPrefixWarpAggregatesOffset + CarryPrefixMaxWarps;
constexpr uint32_t CarryPrefixLookbackTransformsOffset =
    CarryPrefixWarpPrefixesOffset + CarryPrefixMaxWarps;
constexpr uint32_t CarryPrefixLookbackStatesOffset =
    CarryPrefixLookbackTransformsOffset + CarryPrefixMaxWarps;
constexpr uint32_t CarryPrefixControlSlot = 0u;

template <class SharkFloatParams>
__device__ void
FindLowestNonZero(cooperative_groups::grid_group &grid,
                  cooperative_groups::thread_block &block,
                  uint32_t *SharkRestrict realDigits,
                  uint32_t *SharkRestrict realControl,
                  uint32_t *SharkRestrict imagDigits,
                  uint32_t *SharkRestrict imagControl,
                  uint32_t *SharkRestrict dzdcRealDigits,
                  uint32_t *SharkRestrict dzdcRealControl,
                  uint32_t *SharkRestrict dzdcImagDigits,
                  uint32_t *SharkRestrict dzdcImagControl,
                  uint64_t *SharkRestrict sharedStorage)
{
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    uint32_t *SharkRestrict blockMinimum = reinterpret_cast<uint32_t *>(sharedStorage);
    const uint32_t realCount = realControl[FinalizationDigitLengthControl];
    const uint32_t imagCount = imagControl[FinalizationDigitLengthControl];
    const bool realEnabled = realControl[FinalizationNegativeControl] != 0u;
    const bool imagEnabled = imagControl[FinalizationNegativeControl] != 0u;
    const uint32_t dzdcRealCount =
        SharkFloatParams::EnableNewtonRaphson ? dzdcRealControl[FinalizationDigitLengthControl] : 0u;
    const uint32_t dzdcImagCount =
        SharkFloatParams::EnableNewtonRaphson ? dzdcImagControl[FinalizationDigitLengthControl] : 0u;
    const bool dzdcRealEnabled =
        SharkFloatParams::EnableNewtonRaphson && dzdcRealControl[FinalizationNegativeControl] != 0u;
    const bool dzdcImagEnabled =
        SharkFloatParams::EnableNewtonRaphson && dzdcImagControl[FinalizationNegativeControl] != 0u;

    if (threadIndex == 0u) {
        blockMinimum[0] = realEnabled ? realCount : 0u;
        blockMinimum[1] = imagEnabled ? imagCount : 0u;
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            blockMinimum[2] = dzdcRealEnabled ? dzdcRealCount : 0u;
            blockMinimum[3] = dzdcImagEnabled ? dzdcImagCount : 0u;
        }
    }
    __syncthreads();

    uint32_t maximumCount = realEnabled ? realCount : 0u;
    maximumCount = imagEnabled && imagCount > maximumCount ? imagCount : maximumCount;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        maximumCount = dzdcRealEnabled && dzdcRealCount > maximumCount ? dzdcRealCount : maximumCount;
        maximumCount = dzdcImagEnabled && dzdcImagCount > maximumCount ? dzdcImagCount : maximumCount;
    }

    uint32_t realLocalMinimum = realEnabled ? realCount : 0u;
    uint32_t imagLocalMinimum = imagEnabled ? imagCount : 0u;
    uint32_t dzdcRealLocalMinimum = dzdcRealEnabled ? dzdcRealCount : 0u;
    uint32_t dzdcImagLocalMinimum = dzdcImagEnabled ? dzdcImagCount : 0u;

    for (uint32_t index = GridThreadRank(block); index < maximumCount; index += gridSize) {
        if (realEnabled && index < realCount && realDigits[index] != 0u)
            realLocalMinimum = realLocalMinimum < index ? realLocalMinimum : index;
        if (imagEnabled && index < imagCount && imagDigits[index] != 0u)
            imagLocalMinimum = imagLocalMinimum < index ? imagLocalMinimum : index;
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            if (dzdcRealEnabled && index < dzdcRealCount && dzdcRealDigits[index] != 0u)
                dzdcRealLocalMinimum = dzdcRealLocalMinimum < index ? dzdcRealLocalMinimum : index;
            if (dzdcImagEnabled && index < dzdcImagCount && dzdcImagDigits[index] != 0u)
                dzdcImagLocalMinimum = dzdcImagLocalMinimum < index ? dzdcImagLocalMinimum : index;
        }
    }

    if (realEnabled && realLocalMinimum != realCount)
        atomicMin(&blockMinimum[0], realLocalMinimum);
    if (imagEnabled && imagLocalMinimum != imagCount)
        atomicMin(&blockMinimum[1], imagLocalMinimum);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        if (dzdcRealEnabled && dzdcRealLocalMinimum != dzdcRealCount)
            atomicMin(&blockMinimum[2], dzdcRealLocalMinimum);
        if (dzdcImagEnabled && dzdcImagLocalMinimum != dzdcImagCount)
            atomicMin(&blockMinimum[3], dzdcImagLocalMinimum);
    }
    __syncthreads();

    if (threadIndex == 0u) {
        if (realEnabled && blockMinimum[0] != realCount)
            atomicMin(&realControl[FinalizationNonZeroReductionControl], blockMinimum[0]);
        if (imagEnabled && blockMinimum[1] != imagCount)
            atomicMin(&imagControl[FinalizationNonZeroReductionControl], blockMinimum[1]);
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            if (dzdcRealEnabled && blockMinimum[2] != dzdcRealCount) {
                atomicMin(&dzdcRealControl[FinalizationNonZeroReductionControl], blockMinimum[2]);
            }
            if (dzdcImagEnabled && blockMinimum[3] != dzdcImagCount) {
                atomicMin(&dzdcImagControl[FinalizationNonZeroReductionControl], blockMinimum[3]);
            }
        }
    }
    grid.sync();

    if constexpr (HpShark::Debug) {
        for (uint32_t index = GridThreadRank(block); index < maximumCount; index += gridSize) {
            const uint32_t realLowest = realControl[FinalizationNonZeroReductionControl];
            const uint32_t imagLowest = imagControl[FinalizationNonZeroReductionControl];
            if (realEnabled && index < realCount) {
                if (index < realLowest)
                    MattsCudaAssert(realDigits[index] == 0u);
                if (index == realLowest)
                    MattsCudaAssert(realDigits[index] != 0u);
            }
            if (imagEnabled && index < imagCount) {
                if (index < imagLowest)
                    MattsCudaAssert(imagDigits[index] == 0u);
                if (index == imagLowest)
                    MattsCudaAssert(imagDigits[index] != 0u);
            }
            if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                const uint32_t dzdcRealLowest = dzdcRealControl[FinalizationNonZeroReductionControl];
                const uint32_t dzdcImagLowest = dzdcImagControl[FinalizationNonZeroReductionControl];
                if (dzdcRealEnabled && index < dzdcRealCount) {
                    if (index < dzdcRealLowest)
                        MattsCudaAssert(dzdcRealDigits[index] == 0u);
                    if (index == dzdcRealLowest)
                        MattsCudaAssert(dzdcRealDigits[index] != 0u);
                }
                if (dzdcImagEnabled && index < dzdcImagCount) {
                    if (index < dzdcImagLowest)
                        MattsCudaAssert(dzdcImagDigits[index] == 0u);
                    if (index == dzdcImagLowest)
                        MattsCudaAssert(dzdcImagDigits[index] != 0u);
                }
            }
        }
        grid.sync();
    }
}

enum class CarryPrefixDescriptorState : uint32_t {
    Empty = 0,
    Aggregate = 1,
    Prefix = 2,
};

enum class CarryPrefixLookbackStatus : uint32_t {
    Pending = 0,
    Ready = 1,
    Prefix = 2,
    End = 3,
};

constexpr uint32_t CarryPrefixLookbackStatusMask = 3u;
constexpr uint32_t CarryPrefixLookbackTokenBits = 30u;

static __device__ bool
CarryPrefixLookbackTokensFit(uint32_t limbCount, uint32_t blockSize)
{
    const uint32_t numParts = (limbCount + blockSize - 1u) / blockSize;
    const uint32_t numWarps = blockSize / 32u;
    const uint32_t windowsPerBatch = numWarps * 32u;
    const uint32_t batchCount =
        numWarps == 1u ? 1u : (numParts + windowsPerBatch - 1u) / windowsPerBatch;
    // The low two status bits leave 30 bits for the partition/batch pair.
    return static_cast<uint64_t>(numParts) * batchCount <= (1ull << CarryPrefixLookbackTokenBits);
}

static __device__ uint32_t
MakeCarryPrefixLookbackToken(uint32_t part, uint32_t batch, uint32_t batchCount)
{
    const uint64_t token = static_cast<uint64_t>(part) * batchCount + batch;
    MattsCudaAssert(token < (1ull << CarryPrefixLookbackTokenBits));
    return static_cast<uint32_t>(token);
}

static __device__ uint32_t
PackCarryPrefixLookbackStatus(uint32_t token, CarryPrefixLookbackStatus status)
{
    MattsCudaAssert(token < (1u << CarryPrefixLookbackTokenBits));
    return (token << 2u) | static_cast<uint32_t>(status);
}

static __device__ int32_t
CarryOutForSignedLimb(int64_t limb, int32_t carryIn)
{
    constexpr int64_t Base = 1ll << 32;
    const int64_t sum = limb + carryIn;
    const uint32_t digit = static_cast<uint32_t>(static_cast<uint64_t>(sum));
    return static_cast<int32_t>((sum - static_cast<int64_t>(digit)) / Base);
}

static __device__ uint32_t
MakeSignedCarryPrefixByte(int64_t limb)
{
    constexpr int64_t Base = 1ll << 32;
    const int32_t carryAtMin = CarryOutForSignedLimb(limb, CarryPrefixMin);
    const int32_t carryAtMax = CarryOutForSignedLimb(limb, CarryPrefixMax);
    MattsCudaAssert(carryAtMin >= CarryPrefixMin && carryAtMin <= CarryPrefixMax);
    MattsCudaAssert(carryAtMax >= CarryPrefixMin && carryAtMax <= CarryPrefixMax);

    const uint32_t output = static_cast<uint32_t>(carryAtMin - CarryPrefixMin);
    if (carryAtMin == carryAtMax)
        return output;

    MattsCudaAssert(carryAtMax == carryAtMin + 1);
    const int64_t transitionCarry = (static_cast<int64_t>(carryAtMin) + 1) * Base - limb;
    const uint32_t threshold = static_cast<uint32_t>(transitionCarry - CarryPrefixMin);
    MattsCudaAssert(threshold >= 1u && threshold < CarryPrefixStateCount);
    return output | (threshold << 4u);
}

static __device__ uint32_t
ApplyCarryPrefixByte(uint32_t transform, int32_t carry)
{
    MattsCudaAssert(carry >= CarryPrefixMin && carry <= CarryPrefixMax);
    if (transform == 0xFFu)
        return static_cast<uint32_t>(carry - CarryPrefixMin);

    const uint32_t input = static_cast<uint32_t>(carry - CarryPrefixMin);
    const uint32_t base = transform & 0xFu;
    const uint32_t threshold = transform >> 4u;
    return base + (threshold != 0u && input >= threshold ? 1u : 0u);
}

static __device__ uint32_t
ComposeCarryPrefixBytes(uint32_t earlier, uint32_t later)
{
    if (earlier == 0xFFu)
        return later;
    if (later == 0xFFu)
        return earlier;

    const uint32_t earlierBase = earlier & 0xFu;
    const uint32_t earlierThreshold = earlier >> 4u;
    const uint32_t laterBase = later & 0xFu;
    const uint32_t laterThreshold = later >> 4u;
    if (laterThreshold == 0u)
        return laterBase;
    if (earlierThreshold == 0u)
        return ApplyCarryPrefixByte(later, static_cast<int32_t>(earlierBase) + CarryPrefixMin);

    const uint32_t outputAtBase =
        ApplyCarryPrefixByte(later, static_cast<int32_t>(earlierBase) + CarryPrefixMin);
    const uint32_t outputAfterStep =
        ApplyCarryPrefixByte(later, static_cast<int32_t>(earlierBase + 1u) + CarryPrefixMin);
    return outputAtBase == outputAfterStep ? outputAtBase : outputAtBase | (earlierThreshold << 4u);
}

static __device__ SharkForceInlineReleaseOnly uint32_t
ComposePackedCarryPrefixes(uint32_t earlier, uint32_t later)
{
    uint32_t combined = ComposeCarryPrefixBytes(earlier & 0xFFu, later & 0xFFu);
    combined |= ComposeCarryPrefixBytes((earlier >> 8u) & 0xFFu, (later >> 8u) & 0xFFu) << 8u;
    combined |= ComposeCarryPrefixBytes((earlier >> 16u) & 0xFFu, (later >> 16u) & 0xFFu) << 16u;
    combined |= ComposeCarryPrefixBytes(earlier >> 24u, later >> 24u) << 24u;
    return combined;
}

static __device__ uint32_t
ApplyPackedCarryPrefix(uint32_t transform, int32_t carry)
{
    uint32_t packedStates = ApplyCarryPrefixByte(transform & 0xFFu, carry);
    packedStates |= ApplyCarryPrefixByte((transform >> 8u) & 0xFFu, carry) << 8u;
    packedStates |= ApplyCarryPrefixByte((transform >> 16u) & 0xFFu, carry) << 16u;
    packedStates |= ApplyCarryPrefixByte(transform >> 24u, carry) << 24u;
    return packedStates;
}

static __device__ void
StoreSignedCarryDigit(int64_t signedLimb,
                      int32_t carryIn,
                      uint32_t index,
                      uint32_t limbCount,
                      uint32_t capacity,
                      uint32_t *SharkRestrict digits,
                      uint32_t *SharkRestrict control)
{
    digits[index] = static_cast<uint32_t>(static_cast<uint64_t>(signedLimb + carryIn));
    if (index + 1u != limbCount)
        return;

    int32_t finalCarry = CarryOutForSignedLimb(signedLimb, carryIn);
    uint32_t digitLength = limbCount;
    while (finalCarry != 0 && finalCarry != -1 && digitLength < capacity) {
        digits[digitLength++] = static_cast<uint32_t>(static_cast<uint64_t>(finalCarry));
        finalCarry = CarryOutForSignedLimb(finalCarry, 0);
    }
    control[FinalizationDigitLengthControl] = digitLength;
    control[FinalizationNegativeControl] = finalCarry < 0 ? 1u : 0u;
    control[FinalizationLowestNonZeroControl] = finalCarry < 0 ? digitLength : 0u;
}

static __device__ void
PublishCarryPrefixState(uint32_t *SharkRestrict state, CarryPrefixDescriptorState value)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicState(*state);
    atomicState.store(static_cast<uint32_t>(value), cuda::memory_order_release);
}

static __device__ uint32_t
LoadCarryPrefixState(uint32_t *SharkRestrict state)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicState(*state);
    return atomicState.load(cuda::memory_order_acquire);
}

static __device__ uint32_t
LoadCarryPrefixTransform(uint32_t *SharkRestrict transform)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicTransform(*transform);
    return atomicTransform.load(cuda::memory_order_relaxed);
}

static __device__ uint32_t
LoadCarryPrefixLookbackStatus(uint32_t *SharkRestrict status)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_block> atomicStatus(*status);
    return atomicStatus.load(cuda::memory_order_acquire);
}

static __device__ void
StoreCarryPrefixLookbackStatus(uint32_t *SharkRestrict status, uint32_t value)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_block> atomicStatus(*status);
    atomicStatus.store(value, cuda::memory_order_release);
}

static __device__ bool
IsCarryPrefixLookbackComplete(uint32_t *SharkRestrict control, uint32_t token, uint32_t lane)
{
    if (control == nullptr)
        return false;

    const uint32_t loadedControl = lane == 0u ? LoadCarryPrefixLookbackStatus(control) : 0u;
    const uint32_t controlStatus = __shfl_sync(0xFFFF'FFFFu, loadedControl, 0);
    return controlStatus == PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::Ready);
}

static __device__ void
StoreCarryPrefixTransform(uint32_t *SharkRestrict transform, uint32_t value)
{
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomicTransform(*transform);
    atomicTransform.store(value, cuda::memory_order_relaxed);
}

static __device__ void
PublishCarryPrefixDescriptorAggregate(HpSharkReferencePackedCarryPrefixDescriptor &descriptor,
                                      uint32_t aggregate)
{
    StoreCarryPrefixTransform(&descriptor.AggregateTransform, aggregate);
    PublishCarryPrefixState(&descriptor.State, CarryPrefixDescriptorState::Aggregate);
}

static __device__ void
PublishCarryPrefixDescriptorPrefix(HpSharkReferencePackedCarryPrefixDescriptor &descriptor,
                                   uint32_t prefix)
{
    StoreCarryPrefixTransform(&descriptor.PrefixTransform, prefix);
    PublishCarryPrefixState(&descriptor.State, CarryPrefixDescriptorState::Prefix);
}

static __device__ uint32_t
ResolveCarryPrefixHistory(HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict descriptors,
                          uint32_t part,
                          uint32_t lane)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    uint32_t exclusive = Identity;
    int32_t previousPart = static_cast<int32_t>(part) - 1;
    int spin = 0;

    while (previousPart >= 0) {
        const int32_t descriptorIndex = previousPart - static_cast<int32_t>(lane);
        const bool validDescriptor = descriptorIndex >= 0;
        CarryPrefixDescriptorState state = CarryPrefixDescriptorState::Empty;
        uint32_t descriptorCount = 0;
        uint32_t validDescriptorCount = 0;
        bool foundPrefix = false;

        do {
            if (validDescriptor && state == CarryPrefixDescriptorState::Empty) {
                state = static_cast<CarryPrefixDescriptorState>(
                    LoadCarryPrefixState(&descriptors[descriptorIndex].State));
            }

            const unsigned validMask = __ballot_sync(0xFFFF'FFFFu, validDescriptor);
            const unsigned readyMask = __ballot_sync(
                0xFFFF'FFFFu, !validDescriptor || state != CarryPrefixDescriptorState::Empty);
            const unsigned unresolvedMask = validMask & ~readyMask;
            validDescriptorCount = static_cast<uint32_t>(__popc(validMask));
            const uint32_t contiguousReadyCount = unresolvedMask == 0u
                                                      ? validDescriptorCount
                                                      : static_cast<uint32_t>(__ffs(unresolvedMask) - 1);
            const unsigned contiguousReadyMask =
                contiguousReadyCount == 32u ? 0xFFFF'FFFFu : ((1u << contiguousReadyCount) - 1u);
            const unsigned prefixMask =
                __ballot_sync(0xFFFF'FFFFu,
                              validDescriptor && state == CarryPrefixDescriptorState::Prefix) &
                contiguousReadyMask;

            if (prefixMask != 0u) {
                descriptorCount = static_cast<uint32_t>(__ffs(prefixMask));
                foundPrefix = true;
            } else if (contiguousReadyCount == validDescriptorCount) {
                descriptorCount = validDescriptorCount;
            }

            if (descriptorCount == 0u) {
                if (++spin == 64) {
                    __nanosleep(64);
                    spin = 0;
                }
            }
        } while (descriptorCount == 0u);

        MattsCudaAssert(descriptorCount <= validDescriptorCount);
        MattsCudaAssert(lane >= descriptorCount || state == CarryPrefixDescriptorState::Aggregate ||
                        state == CarryPrefixDescriptorState::Prefix);
        uint32_t transform = Identity;
        if (lane < descriptorCount) {
            transform = state == CarryPrefixDescriptorState::Prefix
                            ? LoadCarryPrefixTransform(&descriptors[descriptorIndex].PrefixTransform)
                            : LoadCarryPrefixTransform(&descriptors[descriptorIndex].AggregateTransform);
        }

        uint32_t windowTransform = transform;
#pragma unroll
        for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
            const uint32_t older = __shfl_down_sync(0xFFFF'FFFFu, windowTransform, offset);
            if (lane + offset < descriptorCount)
                windowTransform = ComposePackedCarryPrefixes(older, windowTransform);
        }

        if (lane == 0u)
            exclusive = ComposePackedCarryPrefixes(windowTransform, exclusive);
        if (foundPrefix)
            break;
        const int32_t nextPreviousPart = previousPart - static_cast<int32_t>(descriptorCount);
        MattsCudaAssert(nextPreviousPart < previousPart);
        previousPart = nextPreviousPart;
    }

    return __shfl_sync(0xFFFF'FFFFu, exclusive, 0);
}

static __device__ uint32_t
ResolveCarryPrefixWindow(HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict descriptors,
                         uint32_t part,
                         uint32_t window,
                         uint32_t lane,
                         uint32_t controlToken,
                         uint32_t *SharkRestrict lookbackControl,
                         uint32_t *SharkRestrict windowStatus,
                         bool *SharkRestrict cancelled)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const int32_t windowStart = static_cast<int32_t>(part) - 1 - static_cast<int32_t>(window * 32u);
    *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Pending);
    *cancelled = false;

    if (windowStart < 0) {
        if (IsCarryPrefixLookbackComplete(lookbackControl, controlToken, lane)) {
            *cancelled = true;
            return Identity;
        }
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::End);
        return Identity;
    }

    const int32_t descriptorIndex = windowStart - static_cast<int32_t>(lane);
    const bool validDescriptor = descriptorIndex >= 0;
    CarryPrefixDescriptorState state = CarryPrefixDescriptorState::Empty;
    uint32_t descriptorCount = 0u;
    uint32_t validDescriptorCount = 0u;
    bool foundPrefix = false;
    int spin = 0;

    do {
        if (IsCarryPrefixLookbackComplete(lookbackControl, controlToken, lane)) {
            *cancelled = true;
            return Identity;
        }

        if (validDescriptor && state == CarryPrefixDescriptorState::Empty) {
            state = static_cast<CarryPrefixDescriptorState>(
                LoadCarryPrefixState(&descriptors[descriptorIndex].State));
        }

        const unsigned validMask = __ballot_sync(0xFFFF'FFFFu, validDescriptor);
        const unsigned readyMask =
            __ballot_sync(0xFFFF'FFFFu, !validDescriptor || state != CarryPrefixDescriptorState::Empty);
        const unsigned unresolvedMask = validMask & ~readyMask;
        validDescriptorCount = static_cast<uint32_t>(__popc(validMask));
        const uint32_t contiguousReadyCount = unresolvedMask == 0u
                                                  ? validDescriptorCount
                                                  : static_cast<uint32_t>(__ffs(unresolvedMask) - 1);
        const unsigned contiguousReadyMask =
            contiguousReadyCount == 32u ? 0xFFFF'FFFFu : ((1u << contiguousReadyCount) - 1u);
        const unsigned prefixMask =
            __ballot_sync(0xFFFF'FFFFu, validDescriptor && state == CarryPrefixDescriptorState::Prefix) &
            contiguousReadyMask;

        if (prefixMask != 0u) {
            descriptorCount = static_cast<uint32_t>(__ffs(prefixMask));
            foundPrefix = true;
        } else if (contiguousReadyCount == validDescriptorCount) {
            descriptorCount = validDescriptorCount;
        }

        if (descriptorCount == 0u) {
            if (++spin == 64) {
                __nanosleep(64);
                spin = 0;
            }
        }
    } while (descriptorCount == 0u);

    MattsCudaAssert(descriptorCount <= validDescriptorCount);
    MattsCudaAssert(lane >= descriptorCount || state == CarryPrefixDescriptorState::Aggregate ||
                    state == CarryPrefixDescriptorState::Prefix);
    uint32_t transform = Identity;
    if (lane < descriptorCount) {
        transform = state == CarryPrefixDescriptorState::Prefix
                        ? LoadCarryPrefixTransform(&descriptors[descriptorIndex].PrefixTransform)
                        : LoadCarryPrefixTransform(&descriptors[descriptorIndex].AggregateTransform);
    }

    uint32_t windowTransform = transform;
#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        const uint32_t older = __shfl_down_sync(0xFFFF'FFFFu, windowTransform, offset);
        if (lane + offset < descriptorCount)
            windowTransform = ComposePackedCarryPrefixes(older, windowTransform);
    }

    if (foundPrefix)
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Prefix);
    else if (windowStart < 32)
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::End);
    else
        *windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Ready);

    return __shfl_sync(0xFFFF'FFFFu, windowTransform, 0);
}

static __device__ void
ResolveCarryPrefixBlockExclusive(HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict descriptors,
                                 uint32_t part,
                                 uint32_t lane,
                                 uint32_t warp,
                                 uint32_t numWarps,
                                 uint32_t lookbackBatchCount,
                                 uint32_t *SharkRestrict packedLookbackTransforms,
                                 uint32_t *SharkRestrict packedLookbackStates)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t initialToken = MakeCarryPrefixLookbackToken(part, 0u, lookbackBatchCount);

    if (warp == 0u && lane == 0u)
        StoreCarryPrefixLookbackStatus(
            &packedLookbackStates[CarryPrefixControlSlot],
            PackCarryPrefixLookbackStatus(initialToken, CarryPrefixLookbackStatus::Pending));

    if (numWarps == 1u) {
        const uint32_t packedBlockExclusive = ResolveCarryPrefixHistory(descriptors, part, lane);
        if (warp == 0u && lane == 0u) {
            packedLookbackTransforms[CarryPrefixControlSlot] = packedBlockExclusive;
            StoreCarryPrefixLookbackStatus(
                &packedLookbackStates[CarryPrefixControlSlot],
                PackCarryPrefixLookbackStatus(initialToken, CarryPrefixLookbackStatus::Ready));
        }
        return;
    }

    if (warp == 0u) {
        // Warp zero consumes the per-warp windows in order and owns the control slot.
        uint32_t batch = 0u;
        uint32_t accumulated = Identity;
        bool done = false;
        while (!done) {
            const uint32_t token = MakeCarryPrefixLookbackToken(part, batch, lookbackBatchCount);
            uint32_t windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Pending);
            bool cancelled = false;
            const uint32_t windowTransform = ResolveCarryPrefixWindow(
                descriptors, part, batch * numWarps, lane, token, nullptr, &windowStatus, &cancelled);
            MattsCudaAssert(!cancelled);

            uint32_t lane0Done = 0u;
            uint32_t nextBatch = batch;
            if (lane == 0u) {
                uint32_t batchTransform = windowTransform;
                bool batchDone =
                    windowStatus == static_cast<uint32_t>(CarryPrefixLookbackStatus::Prefix) ||
                    windowStatus == static_cast<uint32_t>(CarryPrefixLookbackStatus::End);

                if (!batchDone) {
                    for (uint32_t windowWarp = 1u; windowWarp < numWarps; ++windowWarp) {
                        uint32_t slotStatus = 0u;
                        int spin = 0;
                        do {
                            slotStatus =
                                LoadCarryPrefixLookbackStatus(&packedLookbackStates[windowWarp]);
                            if (slotStatus == PackCarryPrefixLookbackStatus(
                                                  token, CarryPrefixLookbackStatus::Ready) ||
                                slotStatus == PackCarryPrefixLookbackStatus(
                                                  token, CarryPrefixLookbackStatus::Prefix) ||
                                slotStatus ==
                                    PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::End))
                                break;
                            if (++spin == 64) {
                                __nanosleep(64);
                                spin = 0;
                            }
                        } while (true);

                        const CarryPrefixLookbackStatus status = static_cast<CarryPrefixLookbackStatus>(
                            slotStatus & CarryPrefixLookbackStatusMask);
                        batchTransform = ComposePackedCarryPrefixes(packedLookbackTransforms[windowWarp],
                                                                    batchTransform);
                        if (status == CarryPrefixLookbackStatus::Prefix ||
                            status == CarryPrefixLookbackStatus::End) {
                            batchDone = true;
                            break;
                        }
                    }
                }

                accumulated = ComposePackedCarryPrefixes(batchTransform, accumulated);
                if (batchDone) {
                    packedLookbackTransforms[CarryPrefixControlSlot] = accumulated;
                    StoreCarryPrefixLookbackStatus(
                        &packedLookbackStates[CarryPrefixControlSlot],
                        PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::Ready));
                    lane0Done = 1u;
                } else {
                    nextBatch = batch + 1u;
                    const uint32_t nextToken =
                        MakeCarryPrefixLookbackToken(part, nextBatch, lookbackBatchCount);
                    StoreCarryPrefixLookbackStatus(
                        &packedLookbackStates[CarryPrefixControlSlot],
                        PackCarryPrefixLookbackStatus(nextToken, CarryPrefixLookbackStatus::Pending));
                }
            }

            done = __shfl_sync(0xFFFF'FFFFu, lane0Done, 0) != 0u;
            if (!done)
                batch = __shfl_sync(0xFFFF'FFFFu, nextBatch, 0);
        }
    } else {
        // Other warps resolve one window, then follow the coordinator command.
        for (uint32_t batch = 0u; batch < lookbackBatchCount; ++batch) {
            const uint32_t token = MakeCarryPrefixLookbackToken(part, batch, lookbackBatchCount);
            uint32_t windowStatus = static_cast<uint32_t>(CarryPrefixLookbackStatus::Pending);
            bool cancelled = false;
            const uint32_t windowTransform = ResolveCarryPrefixWindow(descriptors,
                                                                      part,
                                                                      batch * numWarps + warp,
                                                                      lane,
                                                                      token,
                                                                      packedLookbackStates,
                                                                      &windowStatus,
                                                                      &cancelled);
            if (cancelled)
                break;

            if (lane == 0u) {
                packedLookbackTransforms[warp] = windowTransform;
                StoreCarryPrefixLookbackStatus(
                    &packedLookbackStates[warp],
                    PackCarryPrefixLookbackStatus(token,
                                                  static_cast<CarryPrefixLookbackStatus>(windowStatus)));
            }

            bool complete = false;
            bool advance = false;
            do {
                const uint32_t controlStatus =
                    lane == 0u
                        ? LoadCarryPrefixLookbackStatus(&packedLookbackStates[CarryPrefixControlSlot])
                        : 0u;
                const uint32_t command = __shfl_sync(0xFFFF'FFFFu, controlStatus, 0);
                const uint32_t nextToken =
                    batch + 1u < lookbackBatchCount
                        ? MakeCarryPrefixLookbackToken(part, batch + 1u, lookbackBatchCount)
                        : 0u;
                if (command == PackCarryPrefixLookbackStatus(token, CarryPrefixLookbackStatus::Ready)) {
                    complete = true;
                } else if (batch + 1u < lookbackBatchCount &&
                           command == PackCarryPrefixLookbackStatus(nextToken,
                                                                    CarryPrefixLookbackStatus::Ready)) {
                    complete = true;
                } else if (batch + 1u < lookbackBatchCount &&
                           command == PackCarryPrefixLookbackStatus(
                                          nextToken, CarryPrefixLookbackStatus::Pending)) {
                    advance = true;
                } else if (lane == 0u) {
                    __nanosleep(64);
                }
            } while (!complete && !advance);

            if (complete)
                break;
        }
    }
}

template <class SharkFloatParams>
static __device__ void
EmitPackedCarryPrefixDigits(uint32_t packedInclusive,
                            uint32_t packedBlockExclusive,
                            uint32_t packedWarpPrefix,
                            uint32_t lane,
                            bool hasValue,
                            uint32_t index,
                            uint32_t count,
                            uint32_t capacity,
                            const int64_t *SharkRestrict realLimbs,
                            uint32_t *SharkRestrict realDigits,
                            uint32_t *SharkRestrict realControl,
                            const int64_t *SharkRestrict imagLimbs,
                            uint32_t *SharkRestrict imagDigits,
                            uint32_t *SharkRestrict imagControl,
                            const int64_t *SharkRestrict dzdcRealLimbs,
                            uint32_t *SharkRestrict dzdcRealDigits,
                            uint32_t *SharkRestrict dzdcRealControl,
                            const int64_t *SharkRestrict dzdcImagLimbs,
                            uint32_t *SharkRestrict dzdcImagDigits,
                            uint32_t *SharkRestrict dzdcImagControl)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, 1);
    const uint32_t packedLocalExclusive = lane == 0u ? Identity : previous;
    if (!hasValue)
        return;

    const uint32_t packedExclusive = ComposePackedCarryPrefixes(
        packedBlockExclusive, ComposePackedCarryPrefixes(packedWarpPrefix, packedLocalExclusive));
    const uint32_t packedCarries = ApplyPackedCarryPrefix(packedExclusive, 0);

    StoreSignedCarryDigit(realLimbs[index],
                          static_cast<int32_t>(packedCarries & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          realDigits,
                          realControl);
    StoreSignedCarryDigit(imagLimbs[index],
                          static_cast<int32_t>((packedCarries >> 8u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          imagDigits,
                          imagControl);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        StoreSignedCarryDigit(dzdcRealLimbs[index],
                              static_cast<int32_t>((packedCarries >> 16u) & 0xFFu) + CarryPrefixMin,
                              index,
                              count,
                              capacity,
                              dzdcRealDigits,
                              dzdcRealControl);
        StoreSignedCarryDigit(dzdcImagLimbs[index],
                              static_cast<int32_t>((packedCarries >> 24u) & 0xFFu) + CarryPrefixMin,
                              index,
                              count,
                              capacity,
                              dzdcImagDigits,
                              dzdcImagControl);
    }
}

template <class SharkFloatParams>
static __device__ void
EmitPackedCarryPrefixDigitValues(uint32_t packedInclusive,
                                 uint32_t packedBlockExclusive,
                                 uint32_t packedWarpPrefix,
                                 uint32_t lane,
                                 bool hasValue,
                                 uint32_t index,
                                 uint32_t count,
                                 uint32_t capacity,
                                 int64_t realLimb,
                                 uint32_t *SharkRestrict realDigits,
                                 uint32_t *SharkRestrict realControl,
                                 int64_t imagLimb,
                                 uint32_t *SharkRestrict imagDigits,
                                 uint32_t *SharkRestrict imagControl,
                                 int64_t dzdcRealLimb,
                                 uint32_t *SharkRestrict dzdcRealDigits,
                                 uint32_t *SharkRestrict dzdcRealControl,
                                 int64_t dzdcImagLimb,
                                 uint32_t *SharkRestrict dzdcImagDigits,
                                 uint32_t *SharkRestrict dzdcImagControl)
{
    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, 1);
    const uint32_t packedLocalExclusive = lane == 0u ? Identity : previous;
    if (!hasValue)
        return;

    const uint32_t packedExclusive = ComposePackedCarryPrefixes(
        packedBlockExclusive, ComposePackedCarryPrefixes(packedWarpPrefix, packedLocalExclusive));
    const uint32_t packedCarries = ApplyPackedCarryPrefix(packedExclusive, 0);

    StoreSignedCarryDigit(realLimb,
                          static_cast<int32_t>(packedCarries & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          realDigits,
                          realControl);
    StoreSignedCarryDigit(imagLimb,
                          static_cast<int32_t>((packedCarries >> 8u) & 0xFFu) + CarryPrefixMin,
                          index,
                          count,
                          capacity,
                          imagDigits,
                          imagControl);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        StoreSignedCarryDigit(dzdcRealLimb,
                              static_cast<int32_t>((packedCarries >> 16u) & 0xFFu) + CarryPrefixMin,
                              index,
                              count,
                              capacity,
                              dzdcRealDigits,
                              dzdcRealControl);
        StoreSignedCarryDigit(dzdcImagLimb,
                              static_cast<int32_t>((packedCarries >> 24u) & 0xFFu) + CarryPrefixMin,
                              index,
                              count,
                              capacity,
                              dzdcImagDigits,
                              dzdcImagControl);
    }
}

template <class SharkFloatParams>
__device__ void
InitializeCarryPrefixTransformsDLB(cooperative_groups::grid_group &grid,
                                   cooperative_groups::thread_block &block,
                                   uint32_t count,
                                   uint32_t capacity,
                                   HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict
                                       descriptors,
                                   uint64_t *SharkRestrict sharedStorage)
{
    if (count == 0u)
        return;

    const uint32_t blockSize = block.dim_threads().x;
    const uint32_t numParts = (count + blockSize - 1u) / blockSize;
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t lane = threadIndex & 31u;
    const uint32_t warp = threadIndex >> 5u;
    const uint32_t numWarps = (blockSize + 31u) >> 5u;
    uint32_t *SharkRestrict packedCarryPrefixShared = reinterpret_cast<uint32_t *>(sharedStorage);
    uint32_t *SharkRestrict packedLookbackStates =
        packedCarryPrefixShared + CarryPrefixLookbackStatesOffset;

    MattsCudaAssert(blockSize >= 32u && (blockSize & 31u) == 0u);
    MattsCudaAssert(numWarps <= CarryPrefixMaxWarps);
    MattsCudaAssert(capacity >= count);

    const uint32_t lookbackWindowsPerBatch = numWarps * 32u;
    const uint32_t lookbackBatchCount =
        numWarps == 1u ? 1u : (numParts + lookbackWindowsPerBatch - 1u) / lookbackWindowsPerBatch;
    MattsCudaAssert(lookbackBatchCount != 0u);
    MattsCudaAssert(numParts <= (1u << 30u) / lookbackBatchCount);

    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    const uint32_t processorId = block.group_index().x;
    const uint32_t firstPart = processorId < numParts ? processorId : 0u;
    const uint32_t firstToken = MakeCarryPrefixLookbackToken(firstPart, 0u, lookbackBatchCount);
    for (uint32_t part = GridThreadRank(block); part < numParts; part += gridSize)
        PublishCarryPrefixState(&descriptors[part].State, CarryPrefixDescriptorState::Empty);
    if (lane == 0u)
        StoreCarryPrefixLookbackStatus(
            &packedLookbackStates[warp],
            PackCarryPrefixLookbackStatus(firstToken, CarryPrefixLookbackStatus::Pending));
    // The caller must grid-sync before PrefixCarryTransformsDLB consumes these states.
}

// Build the four active stream transfers, resolve one packed DLB prefix, and emit
// the corresponding digits. Newton-Raphson uses all four packed bytes so the
// reference orbit and both derivative streams share this complete carry path.
template <class SharkFloatParams>
__device__ void
PrefixCarryTransformsDLB(cooperative_groups::grid_group &grid,
                         cooperative_groups::thread_block &block,
                         uint32_t count,
                         uint32_t capacity,
                         const int64_t *SharkRestrict realLimbs,
                         uint32_t *SharkRestrict realDigits,
                         uint32_t *SharkRestrict realControl,
                         const int64_t *SharkRestrict imagLimbs,
                         uint32_t *SharkRestrict imagDigits,
                         uint32_t *SharkRestrict imagControl,
                         const int64_t *SharkRestrict dzdcRealLimbs,
                         uint32_t *SharkRestrict dzdcRealDigits,
                         uint32_t *SharkRestrict dzdcRealControl,
                         const int64_t *SharkRestrict dzdcImagLimbs,
                         uint32_t *SharkRestrict dzdcImagDigits,
                         uint32_t *SharkRestrict dzdcImagControl,
                         HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict descriptors,
                         uint64_t *SharkRestrict sharedStorage)
{
    if (count == 0u)
        return;

    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    const uint32_t blockSize = block.dim_threads().x;
    const uint32_t numParts = (count + blockSize - 1u) / blockSize;
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t lane = threadIndex & 31u;
    const uint32_t warp = threadIndex >> 5u;
    const uint32_t numWarps = (blockSize + 31u) >> 5u;
    // Shared scratch is partitioned into warp aggregates, warp prefixes, lookback transforms, and
    // per-warp lookback states. Slot zero is the coordinator's control/transform slot.
    uint32_t *SharkRestrict packedCarryPrefixShared = reinterpret_cast<uint32_t *>(sharedStorage);
    uint32_t *SharkRestrict packedWarpAggregates =
        packedCarryPrefixShared + CarryPrefixWarpAggregatesOffset;
    uint32_t *SharkRestrict packedWarpPrefixes = packedCarryPrefixShared + CarryPrefixWarpPrefixesOffset;
    uint32_t *SharkRestrict packedLookbackTransforms =
        packedCarryPrefixShared + CarryPrefixLookbackTransformsOffset;
    uint32_t *SharkRestrict packedLookbackStates =
        packedCarryPrefixShared + CarryPrefixLookbackStatesOffset;

    MattsCudaAssert(blockSize >= 32u && (blockSize & 31u) == 0u);
    MattsCudaAssert(numWarps <= CarryPrefixMaxWarps);
    MattsCudaAssert(capacity >= count);
    // Descriptors and lookback states were initialized before the preceding publication barrier,
    // which publishes them before this DLB pass begins.

    const uint32_t lookbackWindowsPerBatch = numWarps * 32u;
    const uint32_t lookbackBatchCount =
        numWarps == 1u ? 1u : (numParts + lookbackWindowsPerBatch - 1u) / lookbackWindowsPerBatch;
    MattsCudaAssert(lookbackBatchCount != 0u);
    MattsCudaAssert(numParts <= (1u << 30u) / lookbackBatchCount);

    const uint32_t processorId = block.group_index().x;
    const uint32_t activeProcessors = gridDim.x;

    for (uint32_t part = processorId; part < numParts; part += activeProcessors) {
        // Form the inclusive transform for this thread, then reduce the block to one aggregate.
        const uint32_t base = part * blockSize;
        const uint32_t index = base + threadIndex;
        const bool hasValue = index < count;

        uint32_t packedInclusive = Identity;
        if (hasValue) {
            packedInclusive = MakeSignedCarryPrefixByte(realLimbs[index]);
            packedInclusive |= MakeSignedCarryPrefixByte(imagLimbs[index]) << 8u;
            if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                packedInclusive |= MakeSignedCarryPrefixByte(dzdcRealLimbs[index]) << 16u;
                packedInclusive |= MakeSignedCarryPrefixByte(dzdcImagLimbs[index]) << 24u;
            }
        }

#pragma unroll
        for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, offset);
            if (lane >= offset)
                packedInclusive = ComposePackedCarryPrefixes(previous, packedInclusive);
        }

        const uint32_t warpEnd = (warp + 1u) * 32u;
        const uint32_t warpLastThread = (warpEnd < blockSize ? warpEnd : blockSize) - 1u;
        if (threadIndex == warpLastThread)
            packedWarpAggregates[warp] = packedInclusive;
        __syncthreads();

        uint32_t packedAggregate = Identity;
        if (threadIndex < 32u) {
            uint32_t packedWarpInclusive = lane < numWarps ? packedWarpAggregates[lane] : Identity;
#pragma unroll
            for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
                const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, offset);
                if (lane >= offset && lane < numWarps)
                    packedWarpInclusive = ComposePackedCarryPrefixes(previous, packedWarpInclusive);
            }

            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, 1);
            if (lane < numWarps)
                packedWarpPrefixes[lane] = lane == 0u ? Identity : previous;
            packedAggregate =
                __shfl_sync(0xFFFF'FFFFu, packedWarpInclusive, static_cast<int>(numWarps - 1u));
        }

        if (threadIndex == 0u)
            PublishCarryPrefixDescriptorAggregate(descriptors[part], packedAggregate);

        // Resolve all earlier descriptor aggregates and publish this block's exclusive prefix.
        ResolveCarryPrefixBlockExclusive(descriptors,
                                         part,
                                         lane,
                                         warp,
                                         numWarps,
                                         lookbackBatchCount,
                                         packedLookbackTransforms,
                                         packedLookbackStates);

        if (threadIndex == 0u) {
            // Only the publishing lane may read the shared result before the block barrier.
            const uint32_t resolvedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
            PublishCarryPrefixDescriptorPrefix(
                descriptors[part], ComposePackedCarryPrefixes(resolvedBlockExclusive, packedAggregate));
        }
        __syncthreads();

        // Apply the block, warp, and local prefixes to each active stream.
        const uint32_t packedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
        EmitPackedCarryPrefixDigits<SharkFloatParams>(packedInclusive,
                                                      packedBlockExclusive,
                                                      packedWarpPrefixes[warp],
                                                      lane,
                                                      hasValue,
                                                      index,
                                                      count,
                                                      capacity,
                                                      realLimbs,
                                                      realDigits,
                                                      realControl,
                                                      imagLimbs,
                                                      imagDigits,
                                                      imagControl,
                                                      dzdcRealLimbs,
                                                      dzdcRealDigits,
                                                      dzdcRealControl,
                                                      dzdcImagLimbs,
                                                      dzdcImagDigits,
                                                      dzdcImagControl);
        // The next partition's aggregate barrier protects shared scratch reuse.
    }
    grid.sync();
}

// B16 path: compute the signed limb contributions in the same warp that builds the carry
// transform.  This keeps the normal/release path from materializing and then rereading four
// limb arrays, while MaterializeLimbs preserves the exact Debug checksum buffers.
// Every lane participates, even in the last partial warp. The terminal
// lane owns any sign-extension words and folds them in before publication.
static __device__ void
SummarizeDigits(HpSharkDigitSummary &summary,
                const uint32_t *digits,
                const uint32_t *control,
                uint32_t index,
                uint32_t count,
                uint32_t lane)
{
    const uint32_t word = index < count ? digits[index] : 0u;
    const uint32_t nonzero = __ballot_sync(0xffffffffu, word != 0u);
    const uint32_t different = __ballot_sync(0xffffffffu, index < count && word != UINT32_MAX);
    const uint32_t begin = index - lane;
    if (lane == 0u) {
        if (nonzero) {
            atomicMin(&summary.Low, begin + __ffs(nonzero) - 1u);
            atomicMax(&summary.High, begin + 32u - __clz(nonzero));
        }
        if (different)
            atomicMax(&summary.HighNotOnes, begin + 32u - __clz(different));
    }
    if (index + 1u == count) {
        for (uint32_t i = count; i < control[FinalizationDigitLengthControl]; ++i) {
            if (digits[i] != 0u) {
                atomicMin(&summary.Low, i);
                atomicMax(&summary.High, i + 1u);
            }
            if (digits[i] != UINT32_MAX)
                atomicMax(&summary.HighNotOnes, i + 1u);
        }
    }
}

template <class SharkFloatParams, AlignedUnpackMode Mode, bool MaterializeLimbs>
__device__ void
PrefixAlignedB16CarryTransformsDLB(
    HpSharkCarrySummaries *summaries,
    cooperative_groups::grid_group &grid,
    cooperative_groups::thread_block &block,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    uint32_t count,
    uint32_t capacity,
    const SharkNTT::Plan &plan,
    const SharkNTT::RootTables &roots,
    const uint64_t *SharkRestrict realSpectrum,
    uint32_t realCoefficientCount,
    uint64_t realProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict realLinearValue,
    uint32_t realLinearInputBitOffset,
    uint64_t realLinearBitOffset,
    int64_t *SharkRestrict realLimbs,
    uint32_t *SharkRestrict realDigits,
    uint32_t *SharkRestrict realControl,
    const uint64_t *SharkRestrict imagSpectrum,
    uint32_t imagCoefficientCount,
    uint64_t imagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict imagLinearValue,
    uint32_t imagLinearInputBitOffset,
    uint64_t imagLinearBitOffset,
    int64_t *SharkRestrict imagLimbs,
    uint32_t *SharkRestrict imagDigits,
    uint32_t *SharkRestrict imagControl,
    const uint64_t *SharkRestrict dzdcRealSpectrum,
    uint32_t dzdcRealCoefficientCount,
    uint64_t dzdcRealProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcRealLinearValue,
    uint32_t dzdcRealLinearInputBitOffset,
    uint64_t dzdcRealLinearBitOffset,
    int64_t *SharkRestrict dzdcRealLimbs,
    uint32_t *SharkRestrict dzdcRealDigits,
    uint32_t *SharkRestrict dzdcRealControl,
    const uint64_t *SharkRestrict dzdcImagSpectrum,
    uint32_t dzdcImagCoefficientCount,
    uint64_t dzdcImagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcImagLinearValue,
    uint32_t dzdcImagLinearInputBitOffset,
    uint64_t dzdcImagLinearBitOffset,
    int64_t *SharkRestrict dzdcImagLimbs,
    uint32_t *SharkRestrict dzdcImagDigits,
    uint32_t *SharkRestrict dzdcImagControl,
    HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict descriptors,
    uint64_t *SharkRestrict sharedStorage)
{
    if (count == 0u)
        return;

    constexpr uint32_t Identity = 0xFFFF'FFFFu;
    constexpr uint32_t WarpSize = 32u;
    const uint32_t blockSize = block.dim_threads().x;
    const uint32_t numParts = (count + blockSize - 1u) / blockSize;
    const uint32_t threadIndex = block.thread_index().x;
    const uint32_t lane = threadIndex & (WarpSize - 1u);
    const uint32_t warp = threadIndex >> 5u;
    const uint32_t numWarps = (blockSize + 31u) >> 5u;
    uint32_t *SharkRestrict packedCarryPrefixShared = reinterpret_cast<uint32_t *>(sharedStorage);
    uint32_t *SharkRestrict packedWarpAggregates =
        packedCarryPrefixShared + CarryPrefixWarpAggregatesOffset;
    uint32_t *SharkRestrict packedWarpPrefixes = packedCarryPrefixShared + CarryPrefixWarpPrefixesOffset;
    uint32_t *SharkRestrict packedLookbackTransforms =
        packedCarryPrefixShared + CarryPrefixLookbackTransformsOffset;
    uint32_t *SharkRestrict packedLookbackStates =
        packedCarryPrefixShared + CarryPrefixLookbackStatesOffset;

    MattsCudaAssert(plan.b == 16 || (plan.b == 20 && Mode == AlignedUnpackMode::StandardResidue));
    MattsCudaAssert(blockSize >= WarpSize && (blockSize & (WarpSize - 1u)) == 0u);
    MattsCudaAssert(numWarps <= CarryPrefixMaxWarps);
    MattsCudaAssert(capacity >= count);

    // Finalization consumes this control after the carry pass.  Initialize it before
    // the pass so the carry pass's completion barrier publishes both the digits and
    // the control state.
    if (IsLeader(block)) {
        realControl[FinalizationHighestNonZeroControl] = 0u;
        imagControl[FinalizationHighestNonZeroControl] = 0u;
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            dzdcRealControl[FinalizationHighestNonZeroControl] = 0u;
            dzdcImagControl[FinalizationHighestNonZeroControl] = 0u;
        }
    }

    const uint32_t lookbackWindowsPerBatch = numWarps * WarpSize;
    const uint32_t lookbackBatchCount =
        numWarps == 1u ? 1u : (numParts + lookbackWindowsPerBatch - 1u) / lookbackWindowsPerBatch;
    MattsCudaAssert(lookbackBatchCount != 0u);
    MattsCudaAssert(numParts <= (1u << 30u) / lookbackBatchCount);

    const uint32_t processorId = block.group_index().x;
    const uint32_t activeProcessors = gridDim.x;

    for (uint32_t part = processorId; part < numParts; part += activeProcessors) {
        const uint32_t base = part * blockSize;
        const uint32_t index = base + threadIndex;
        const bool hasValue = index < count;
        const uint32_t limbBegin = base + (threadIndex & ~(WarpSize - 1u));
        const uint32_t remainingLimbs = limbBegin < count ? count - limbBegin : 0u;
        const uint32_t tileLimbCount = remainingLimbs < WarpSize ? remainingLimbs : WarpSize;

        int64_t realLimb = 0;
        int64_t imagLimb = 0;
        int64_t dzdcRealLimb = 0;
        int64_t dzdcImagLimb = 0;
        if (tileLimbCount != 0u) {
            realLimb = ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                           block,
                                                                           debugCombo,
                                                                           realSpectrum,
                                                                           plan,
                                                                           roots,
                                                                           realCoefficientCount,
                                                                           realProductBitOffset,
                                                                           realLinearValue,
                                                                           realLinearInputBitOffset,
                                                                           realLinearBitOffset,
                                                                           limbBegin,
                                                                           tileLimbCount,
                                                                           lane);
            imagLimb = ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                           block,
                                                                           debugCombo,
                                                                           imagSpectrum,
                                                                           plan,
                                                                           roots,
                                                                           imagCoefficientCount,
                                                                           imagProductBitOffset,
                                                                           imagLinearValue,
                                                                           imagLinearInputBitOffset,
                                                                           imagLinearBitOffset,
                                                                           limbBegin,
                                                                           tileLimbCount,
                                                                           lane);
            if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                dzdcRealLimb =
                    ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                        block,
                                                                        debugCombo,
                                                                        dzdcRealSpectrum,
                                                                        plan,
                                                                        roots,
                                                                        dzdcRealCoefficientCount,
                                                                        dzdcRealProductBitOffset,
                                                                        dzdcRealLinearValue,
                                                                        dzdcRealLinearInputBitOffset,
                                                                        dzdcRealLinearBitOffset,
                                                                        limbBegin,
                                                                        tileLimbCount,
                                                                        lane);
                dzdcImagLimb =
                    ComputeAlignedB16SignedLimb<SharkFloatParams, Mode>(grid,
                                                                        block,
                                                                        debugCombo,
                                                                        dzdcImagSpectrum,
                                                                        plan,
                                                                        roots,
                                                                        dzdcImagCoefficientCount,
                                                                        dzdcImagProductBitOffset,
                                                                        dzdcImagLinearValue,
                                                                        dzdcImagLinearInputBitOffset,
                                                                        dzdcImagLinearBitOffset,
                                                                        limbBegin,
                                                                        tileLimbCount,
                                                                        lane);
            }
        }

        if constexpr (MaterializeLimbs) {
            if (hasValue) {
                realLimbs[index] = realLimb;
                imagLimbs[index] = imagLimb;
                if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                    dzdcRealLimbs[index] = dzdcRealLimb;
                    dzdcImagLimbs[index] = dzdcImagLimb;
                }
            }
        }

        uint32_t packedInclusive = Identity;
        if (hasValue) {
            packedInclusive = MakeSignedCarryPrefixByte(realLimb);
            packedInclusive |= MakeSignedCarryPrefixByte(imagLimb) << 8u;
            if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                packedInclusive |= MakeSignedCarryPrefixByte(dzdcRealLimb) << 16u;
                packedInclusive |= MakeSignedCarryPrefixByte(dzdcImagLimb) << 24u;
            }
        }

#pragma unroll
        for (uint32_t offset = 1u; offset < WarpSize; offset <<= 1u) {
            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedInclusive, offset);
            if (lane >= offset)
                packedInclusive = ComposePackedCarryPrefixes(previous, packedInclusive);
        }

        const uint32_t warpEnd = (warp + 1u) * WarpSize;
        const uint32_t warpLastThread = (warpEnd < blockSize ? warpEnd : blockSize) - 1u;
        if (threadIndex == warpLastThread)
            packedWarpAggregates[warp] = packedInclusive;
        __syncthreads();

        uint32_t packedAggregate = Identity;
        if (threadIndex < WarpSize) {
            uint32_t packedWarpInclusive = lane < numWarps ? packedWarpAggregates[lane] : Identity;
#pragma unroll
            for (uint32_t offset = 1u; offset < WarpSize; offset <<= 1u) {
                const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, offset);
                if (lane >= offset && lane < numWarps)
                    packedWarpInclusive = ComposePackedCarryPrefixes(previous, packedWarpInclusive);
            }

            const uint32_t previous = __shfl_up_sync(0xFFFF'FFFFu, packedWarpInclusive, 1);
            if (lane < numWarps)
                packedWarpPrefixes[lane] = lane == 0u ? Identity : previous;
            packedAggregate =
                __shfl_sync(0xFFFF'FFFFu, packedWarpInclusive, static_cast<int>(numWarps - 1u));
        }

        // A zero threshold in every active byte makes this transform
        // independent of any earlier carry. Publish it before resolving our
        // own input. A descriptor reaches Prefix only once per generation.
        // Only matrix calls supply summaries. The small and checksum
        // paths retain the original prefix publication protocol.
        const bool shortcut = HpShark::OrbitExecution<SharkFloatParams>::Shortcut && summaries;
        constexpr uint32_t thresholdMask =
            SharkFloatParams::EnableNewtonRaphson ? 0xf0f0f0f0u : 0x0000f0f0u;
        const bool independent = shortcut && (packedAggregate & thresholdMask) == 0u;
        bool ready = false;
        if (threadIndex == 0u) {
            if (independent)
                PublishCarryPrefixDescriptorPrefix(descriptors[part], packedAggregate);
            else
                PublishCarryPrefixDescriptorAggregate(descriptors[part], packedAggregate);
            if (shortcut) {
                if (part == 0u) {
                    packedLookbackTransforms[CarryPrefixControlSlot] = Identity;
                    ready = true;
                } else if (static_cast<CarryPrefixDescriptorState>(LoadCarryPrefixState(
                               &descriptors[part - 1u].State)) == CarryPrefixDescriptorState::Prefix) {
                    packedLookbackTransforms[CarryPrefixControlSlot] =
                        LoadCarryPrefixTransform(&descriptors[part - 1u].PrefixTransform);
                    ready = true;
                }
            }
        }

        // The vote broadcasts a uniform decision and orders the shared slot.
        // A miss goes straight to the original ordered lookback, without spin.
        if (!shortcut || !__syncthreads_or(ready)) {
            ResolveCarryPrefixBlockExclusive(descriptors,
                                             part,
                                             lane,
                                             warp,
                                             numWarps,
                                             lookbackBatchCount,
                                             packedLookbackTransforms,
                                             packedLookbackStates);
        }
        if (threadIndex == 0u && !independent) {
            const uint32_t resolvedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
            PublishCarryPrefixDescriptorPrefix(
                descriptors[part], ComposePackedCarryPrefixes(resolvedBlockExclusive, packedAggregate));
        }
        __syncthreads();

        const uint32_t packedBlockExclusive = packedLookbackTransforms[CarryPrefixControlSlot];
        EmitPackedCarryPrefixDigitValues<SharkFloatParams>(packedInclusive,
                                                           packedBlockExclusive,
                                                           packedWarpPrefixes[warp],
                                                           lane,
                                                           hasValue,
                                                           index,
                                                           count,
                                                           capacity,
                                                           realLimb,
                                                           realDigits,
                                                           realControl,
                                                           imagLimb,
                                                           imagDigits,
                                                           imagControl,
                                                           dzdcRealLimb,
                                                           dzdcRealDigits,
                                                           dzdcRealControl,
                                                           dzdcImagLimb,
                                                           dzdcImagDigits,
                                                           dzdcImagControl);
        if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Fuse) {
            if (summaries) {
                SummarizeDigits(summaries->Real, realDigits, realControl, index, count, lane);
                SummarizeDigits(summaries->Imag, imagDigits, imagControl, index, count, lane);
                if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                    SummarizeDigits(
                        summaries->DzdcReal, dzdcRealDigits, dzdcRealControl, index, count, lane);
                    SummarizeDigits(
                        summaries->DzdcImag, dzdcImagDigits, dzdcImagControl, index, count, lane);
                }
            }
        }
    }
    grid.sync();
}

template <class SharkFloatParams, AlignedUnpackMode Mode, bool MaterializeLimbs>
__device__ void
PrefixAlignedB16CarryTransformsTwoWay(
    HpSharkCarrySummaries *summaries,
    cooperative_groups::grid_group &grid,
    cooperative_groups::thread_block &block,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    uint32_t count,
    uint32_t capacity,
    const SharkNTT::Plan &plan,
    const SharkNTT::RootTables &roots,
    const uint64_t *SharkRestrict realSpectrum,
    uint32_t realCoefficientCount,
    uint64_t realProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict realLinearValue,
    uint32_t realLinearInputBitOffset,
    uint64_t realLinearBitOffset,
    int64_t *SharkRestrict realLimbs,
    uint32_t *SharkRestrict realDigits,
    uint32_t *SharkRestrict realControl,
    const uint64_t *SharkRestrict imagSpectrum,
    uint32_t imagCoefficientCount,
    uint64_t imagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict imagLinearValue,
    uint32_t imagLinearInputBitOffset,
    uint64_t imagLinearBitOffset,
    int64_t *SharkRestrict imagLimbs,
    uint32_t *SharkRestrict imagDigits,
    uint32_t *SharkRestrict imagControl,
    HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict descriptors,
    uint64_t *SharkRestrict sharedStorage)
{
    PrefixAlignedB16CarryTransformsDLB<SharkFloatParams, Mode, MaterializeLimbs>(
        summaries,
        grid,
        block,
        debugCombo,
        count,
        capacity,
        plan,
        roots,
        realSpectrum,
        realCoefficientCount,
        realProductBitOffset,
        realLinearValue,
        realLinearInputBitOffset,
        realLinearBitOffset,
        realLimbs,
        realDigits,
        realControl,
        imagSpectrum,
        imagCoefficientCount,
        imagProductBitOffset,
        imagLinearValue,
        imagLinearInputBitOffset,
        imagLinearBitOffset,
        imagLimbs,
        imagDigits,
        imagControl,
        nullptr,
        0u,
        0ull,
        nullptr,
        0u,
        0ull,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0u,
        0ull,
        nullptr,
        0u,
        0ull,
        nullptr,
        nullptr,
        nullptr,
        descriptors,
        sharedStorage);
}

template <class SharkFloatParams, AlignedUnpackMode Mode, bool MaterializeLimbs>
__device__ void
PrefixAlignedB16CarryTransformsFourWay(
    HpSharkCarrySummaries *summaries,
    cooperative_groups::grid_group &grid,
    cooperative_groups::thread_block &block,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    uint32_t count,
    uint32_t capacity,
    const SharkNTT::Plan &plan,
    const SharkNTT::RootTables &roots,
    const uint64_t *SharkRestrict realSpectrum,
    uint32_t realCoefficientCount,
    uint64_t realProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict realLinearValue,
    uint32_t realLinearInputBitOffset,
    uint64_t realLinearBitOffset,
    int64_t *SharkRestrict realLimbs,
    uint32_t *SharkRestrict realDigits,
    uint32_t *SharkRestrict realControl,
    const uint64_t *SharkRestrict imagSpectrum,
    uint32_t imagCoefficientCount,
    uint64_t imagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict imagLinearValue,
    uint32_t imagLinearInputBitOffset,
    uint64_t imagLinearBitOffset,
    int64_t *SharkRestrict imagLimbs,
    uint32_t *SharkRestrict imagDigits,
    uint32_t *SharkRestrict imagControl,
    const uint64_t *SharkRestrict dzdcRealSpectrum,
    uint32_t dzdcRealCoefficientCount,
    uint64_t dzdcRealProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcRealLinearValue,
    uint32_t dzdcRealLinearInputBitOffset,
    uint64_t dzdcRealLinearBitOffset,
    int64_t *SharkRestrict dzdcRealLimbs,
    uint32_t *SharkRestrict dzdcRealDigits,
    uint32_t *SharkRestrict dzdcRealControl,
    const uint64_t *SharkRestrict dzdcImagSpectrum,
    uint32_t dzdcImagCoefficientCount,
    uint64_t dzdcImagProductBitOffset,
    const HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcImagLinearValue,
    uint32_t dzdcImagLinearInputBitOffset,
    uint64_t dzdcImagLinearBitOffset,
    int64_t *SharkRestrict dzdcImagLimbs,
    uint32_t *SharkRestrict dzdcImagDigits,
    uint32_t *SharkRestrict dzdcImagControl,
    HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict descriptors,
    uint64_t *SharkRestrict sharedStorage)
{
    PrefixAlignedB16CarryTransformsDLB<SharkFloatParams, Mode, MaterializeLimbs>(
        summaries,
        grid,
        block,
        debugCombo,
        count,
        capacity,
        plan,
        roots,
        realSpectrum,
        realCoefficientCount,
        realProductBitOffset,
        realLinearValue,
        realLinearInputBitOffset,
        realLinearBitOffset,
        realLimbs,
        realDigits,
        realControl,
        imagSpectrum,
        imagCoefficientCount,
        imagProductBitOffset,
        imagLinearValue,
        imagLinearInputBitOffset,
        imagLinearBitOffset,
        imagLimbs,
        imagDigits,
        imagControl,
        dzdcRealSpectrum,
        dzdcRealCoefficientCount,
        dzdcRealProductBitOffset,
        dzdcRealLinearValue,
        dzdcRealLinearInputBitOffset,
        dzdcRealLinearBitOffset,
        dzdcRealLimbs,
        dzdcRealDigits,
        dzdcRealControl,
        dzdcImagSpectrum,
        dzdcImagCoefficientCount,
        dzdcImagProductBitOffset,
        dzdcImagLinearValue,
        dzdcImagLinearInputBitOffset,
        dzdcImagLinearBitOffset,
        dzdcImagLimbs,
        dzdcImagDigits,
        dzdcImagControl,
        descriptors,
        sharedStorage);
}

template <class SharkFloatParams>
__device__ void
FinalizeSignedStream(cooperative_groups::grid_group &grid,
                     cooperative_groups::thread_block &block,
                     DebugState<SharkFloatParams> *SharkRestrict debugStates,
                     uint64_t *SharkRestrict carryPrefixShared,
                     HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict carryPrefixDescriptors,
                     HpSharkReferenceWorkspace<SharkFloatParams> &workspace,
                     uint32_t limbCount,
                     int32_t realExponent,
                     int32_t imagExponent,
                     int32_t dzdcRealExponent,
                     int32_t dzdcImagExponent,
                     bool carryPrefixReady,
                     HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo)
{
    using Workspace = HpSharkReferenceWorkspace<SharkFloatParams>;
    using Descriptor = HpSharkReferencePackedCarryPrefixDescriptor;
    constexpr uint32_t MaxCapacity = Workspace::MaxFusedLimbs;
    constexpr uint32_t MaxDescriptorWords =
        (Workspace::MaxCarryPrefixParts * sizeof(Descriptor) + sizeof(uint64_t) - 1u) / sizeof(uint64_t);
    constexpr uint32_t MaxControlWords =
        (Workspace::CarryPrefixControlCount * sizeof(uint32_t) + sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    static_assert((MaxCapacity * sizeof(uint64_t)) % alignof(Descriptor) == 0u);
    static_assert(MaxCapacity + MaxDescriptorWords + MaxControlWords <= Workspace::MaxFusedN);
    const uint32_t capacity = workspace.ActiveMaxFusedLimbs;
    const uint32_t descriptorWords =
        (workspace.ActiveMaxCarryPrefixParts * sizeof(Descriptor) + sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    const uint32_t controlWords =
        (Workspace::CarryPrefixControlCount * sizeof(uint32_t) + sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    MattsCudaAssert(capacity <= MaxCapacity);
    MattsCudaAssert(capacity + descriptorWords + controlWords <= workspace.ActiveMaxFusedN);

    // Fused B16 carries remain in the dead Z arenas; avoid copying the full workspace capacity.
    uint64_t *SharkRestrict realOutputArena =
        carryPrefixReady ? workspace.ZReal + descriptorWords : workspace.RealOutput;
    int64_t *SharkRestrict realLimbs = workspace.RealLimbs;
    uint32_t *SharkRestrict realDigits = reinterpret_cast<uint32_t *>(realOutputArena);
    uint32_t *SharkRestrict realControl = reinterpret_cast<uint32_t *>(
        realOutputArena + capacity + (carryPrefixReady ? 0u : descriptorWords));
    HpSharkFloat<SharkFloatParams> *SharkRestrict realOutput = &combo->ZReal;

    uint64_t *SharkRestrict imagOutputArena =
        carryPrefixReady ? workspace.ZImag + descriptorWords : workspace.ImagOutput;
    int64_t *SharkRestrict imagLimbs = workspace.ImagLimbs;
    uint32_t *SharkRestrict imagDigits = reinterpret_cast<uint32_t *>(imagOutputArena);
    uint32_t *SharkRestrict imagControl = reinterpret_cast<uint32_t *>(
        imagOutputArena + capacity + (carryPrefixReady ? 0u : descriptorWords));
    HpSharkFloat<SharkFloatParams> *SharkRestrict imagOutput = &combo->ZImag;

    int64_t *SharkRestrict dzdcRealLimbs = nullptr;
    uint32_t *SharkRestrict dzdcRealDigits = nullptr;
    uint32_t *SharkRestrict dzdcRealControl = nullptr;
    HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcRealOutput = nullptr;
    int64_t *SharkRestrict dzdcImagLimbs = nullptr;
    uint32_t *SharkRestrict dzdcImagDigits = nullptr;
    uint32_t *SharkRestrict dzdcImagControl = nullptr;
    HpSharkFloat<SharkFloatParams> *SharkRestrict dzdcImagOutput = nullptr;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        dzdcRealLimbs = workspace.DzdcRealLimbs;
        uint64_t *SharkRestrict dzdcRealOutputArena =
            carryPrefixReady ? workspace.DzdcReal + descriptorWords : workspace.DzdcRealOutput;
        dzdcRealDigits = reinterpret_cast<uint32_t *>(dzdcRealOutputArena);
        dzdcRealControl = reinterpret_cast<uint32_t *>(dzdcRealOutputArena + capacity +
                                                       (carryPrefixReady ? 0u : descriptorWords));
        dzdcRealOutput = &combo->DzdcReal;
        dzdcImagLimbs = workspace.DzdcImagLimbs;
        uint64_t *SharkRestrict dzdcImagOutputArena =
            carryPrefixReady ? workspace.DzdcImag + descriptorWords : workspace.DzdcImagOutput;
        dzdcImagDigits = reinterpret_cast<uint32_t *>(dzdcImagOutputArena);
        dzdcImagControl = reinterpret_cast<uint32_t *>(dzdcImagOutputArena + capacity +
                                                       (carryPrefixReady ? 0u : descriptorWords));
        dzdcImagOutput = &combo->DzdcImag;
    }

    MattsCudaAssert(limbCount > 0u && limbCount <= capacity);
    const uint32_t gridSize = static_cast<uint32_t>(grid.size());
    const uint32_t threadIndex = block.thread_index().x;

    if (!carryPrefixReady) {
        if (IsLeader(block)) {
            realControl[FinalizationHighestNonZeroControl] = 0u;
            imagControl[FinalizationHighestNonZeroControl] = 0u;
            if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                dzdcRealControl[FinalizationHighestNonZeroControl] = 0u;
                dzdcImagControl[FinalizationHighestNonZeroControl] = 0u;
            }
        }
        PrefixCarryTransformsDLB<SharkFloatParams>(grid,
                                                   block,
                                                   limbCount,
                                                   capacity,
                                                   realLimbs,
                                                   realDigits,
                                                   realControl,
                                                   imagLimbs,
                                                   imagDigits,
                                                   imagControl,
                                                   dzdcRealLimbs,
                                                   dzdcRealDigits,
                                                   dzdcRealControl,
                                                   dzdcImagLimbs,
                                                   dzdcImagDigits,
                                                   dzdcImagControl,
                                                   carryPrefixDescriptors,
                                                   carryPrefixShared);
    }

    const uint32_t realDigitLength = realControl[FinalizationDigitLengthControl];
    const uint32_t imagDigitLength = imagControl[FinalizationDigitLengthControl];
    uint32_t maximumDigitLength = realDigitLength > imagDigitLength ? realDigitLength : imagDigitLength;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        const uint32_t dzdcRealDigitLength = dzdcRealControl[FinalizationDigitLengthControl];
        const uint32_t dzdcImagDigitLength = dzdcImagControl[FinalizationDigitLengthControl];
        maximumDigitLength =
            maximumDigitLength > dzdcRealDigitLength ? maximumDigitLength : dzdcRealDigitLength;
        maximumDigitLength =
            maximumDigitLength > dzdcImagDigitLength ? maximumDigitLength : dzdcImagDigitLength;
    }

    if constexpr (HpShark::DebugChecksums) {
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::SignedCarry1,
                                 realDigits,
                                 realControl[FinalizationDigitLengthControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::SignedCarry2,
                                 imagDigits,
                                 imagControl[FinalizationDigitLengthControl]);
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            StoreReferenceDebugState(debugStates,
                                     grid,
                                     block,
                                     DebugStatePurpose::SignedCarryDzdc1,
                                     dzdcRealDigits,
                                     dzdcRealControl[FinalizationDigitLengthControl]);
            StoreReferenceDebugState(debugStates,
                                     grid,
                                     block,
                                     DebugStatePurpose::SignedCarryDzdc2,
                                     dzdcImagDigits,
                                     dzdcImagControl[FinalizationDigitLengthControl]);
        }
    }

    // In (~digits) + 1, the carry reaches the lowest nonzero digit and stops there.
    // Locating that digit avoids a second cross-block carry-prefix scan.
    FindLowestNonZero<SharkFloatParams>(grid,
                                        block,
                                        realDigits,
                                        realControl,
                                        imagDigits,
                                        imagControl,
                                        dzdcRealDigits,
                                        dzdcRealControl,
                                        dzdcImagDigits,
                                        dzdcImagControl,
                                        carryPrefixShared);

    uint32_t realLocalHighest = 0u;
    uint32_t imagLocalHighest = 0u;
    uint32_t dzdcRealLocalHighest = 0u;
    uint32_t dzdcImagLocalHighest = 0u;
    for (uint32_t index = GridThreadRank(block); index < maximumDigitLength; index += gridSize) {
        if (realControl[FinalizationNegativeControl] != 0u && index < realDigitLength) {
            const uint32_t lowestNonZero = realControl[FinalizationLowestNonZeroControl];
            if (index < lowestNonZero)
                realDigits[index] = 0u;
            else if (index == lowestNonZero)
                realDigits[index] = 0u - realDigits[index];
            else
                realDigits[index] = ~realDigits[index];
        }
        if (imagControl[FinalizationNegativeControl] != 0u && index < imagDigitLength) {
            const uint32_t lowestNonZero = imagControl[FinalizationLowestNonZeroControl];
            if (index < lowestNonZero)
                imagDigits[index] = 0u;
            else if (index == lowestNonZero)
                imagDigits[index] = 0u - imagDigits[index];
            else
                imagDigits[index] = ~imagDigits[index];
        }
        if (index < realDigitLength && realDigits[index] != 0u)
            realLocalHighest = index + 1u;
        if (index < imagDigitLength && imagDigits[index] != 0u)
            imagLocalHighest = index + 1u;
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            const uint32_t dzdcRealDigitLength = dzdcRealControl[FinalizationDigitLengthControl];
            if (dzdcRealControl[FinalizationNegativeControl] != 0u && index < dzdcRealDigitLength) {
                const uint32_t lowestNonZero = dzdcRealControl[FinalizationLowestNonZeroControl];
                if (index < lowestNonZero)
                    dzdcRealDigits[index] = 0u;
                else if (index == lowestNonZero)
                    dzdcRealDigits[index] = 0u - dzdcRealDigits[index];
                else
                    dzdcRealDigits[index] = ~dzdcRealDigits[index];
            }

            const uint32_t dzdcImagDigitLength = dzdcImagControl[FinalizationDigitLengthControl];
            if (dzdcImagControl[FinalizationNegativeControl] != 0u && index < dzdcImagDigitLength) {
                const uint32_t lowestNonZero = dzdcImagControl[FinalizationLowestNonZeroControl];
                if (index < lowestNonZero)
                    dzdcImagDigits[index] = 0u;
                else if (index == lowestNonZero)
                    dzdcImagDigits[index] = 0u - dzdcImagDigits[index];
                else
                    dzdcImagDigits[index] = ~dzdcImagDigits[index];
            }
            if (index < dzdcRealDigitLength && dzdcRealDigits[index] != 0u)
                dzdcRealLocalHighest = index + 1u;
            if (index < dzdcImagDigitLength && dzdcImagDigits[index] != 0u)
                dzdcImagLocalHighest = index + 1u;
        }
    }

    if (IsLeader(block)) {
        uint32_t currentRealDigitLength = realControl[FinalizationDigitLengthControl];
        if (realControl[FinalizationNegativeControl] != 0u &&
            realControl[FinalizationLowestNonZeroControl] == currentRealDigitLength) {
            MattsCudaAssert(currentRealDigitLength < capacity);
            if (currentRealDigitLength < capacity) {
                realDigits[currentRealDigitLength++] = 1u;
                realLocalHighest = currentRealDigitLength;
            }
        }
        realControl[FinalizationDigitLengthControl] = currentRealDigitLength;

        uint32_t currentImagDigitLength = imagControl[FinalizationDigitLengthControl];
        if (imagControl[FinalizationNegativeControl] != 0u &&
            imagControl[FinalizationLowestNonZeroControl] == currentImagDigitLength) {
            MattsCudaAssert(currentImagDigitLength < capacity);
            if (currentImagDigitLength < capacity) {
                imagDigits[currentImagDigitLength++] = 1u;
                imagLocalHighest = currentImagDigitLength;
            }
        }
        imagControl[FinalizationDigitLengthControl] = currentImagDigitLength;

        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            uint32_t currentDzdcRealDigitLength = dzdcRealControl[FinalizationDigitLengthControl];
            if (dzdcRealControl[FinalizationNegativeControl] != 0u &&
                dzdcRealControl[FinalizationLowestNonZeroControl] == currentDzdcRealDigitLength) {
                MattsCudaAssert(currentDzdcRealDigitLength < capacity);
                if (currentDzdcRealDigitLength < capacity) {
                    dzdcRealDigits[currentDzdcRealDigitLength++] = 1u;
                    dzdcRealLocalHighest = currentDzdcRealDigitLength;
                }
            }
            dzdcRealControl[FinalizationDigitLengthControl] = currentDzdcRealDigitLength;

            uint32_t currentDzdcImagDigitLength = dzdcImagControl[FinalizationDigitLengthControl];
            if (dzdcImagControl[FinalizationNegativeControl] != 0u &&
                dzdcImagControl[FinalizationLowestNonZeroControl] == currentDzdcImagDigitLength) {
                MattsCudaAssert(currentDzdcImagDigitLength < capacity);
                if (currentDzdcImagDigitLength < capacity) {
                    dzdcImagDigits[currentDzdcImagDigitLength++] = 1u;
                    dzdcImagLocalHighest = currentDzdcImagDigitLength;
                }
            }
            dzdcImagControl[FinalizationDigitLengthControl] = currentDzdcImagDigitLength;
        }
    }

    uint32_t *SharkRestrict blockMaximum = reinterpret_cast<uint32_t *>(carryPrefixShared);
    if (threadIndex == 0u) {
        blockMaximum[0] = 0u;
        blockMaximum[1] = 0u;
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            blockMaximum[2] = 0u;
            blockMaximum[3] = 0u;
        }
    }
    __syncthreads();
    if (realLocalHighest != 0u)
        atomicMax(&blockMaximum[0], realLocalHighest);
    if (imagLocalHighest != 0u)
        atomicMax(&blockMaximum[1], imagLocalHighest);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        if (dzdcRealLocalHighest != 0u)
            atomicMax(&blockMaximum[2], dzdcRealLocalHighest);
        if (dzdcImagLocalHighest != 0u)
            atomicMax(&blockMaximum[3], dzdcImagLocalHighest);
    }
    __syncthreads();
    if (threadIndex == 0u) {
        atomicMax(&realControl[FinalizationHighestNonZeroControl], blockMaximum[0]);
        atomicMax(&imagControl[FinalizationHighestNonZeroControl], blockMaximum[1]);
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            atomicMax(&dzdcRealControl[FinalizationHighestNonZeroControl], blockMaximum[2]);
            atomicMax(&dzdcImagControl[FinalizationHighestNonZeroControl], blockMaximum[3]);
        }
    }
    grid.sync();

    if constexpr (HpShark::DebugChecksums) {
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::FinalAdd1,
                                 realDigits,
                                 realControl[FinalizationHighestNonZeroControl]);
        StoreReferenceDebugState(debugStates,
                                 grid,
                                 block,
                                 DebugStatePurpose::FinalAdd2,
                                 imagDigits,
                                 imagControl[FinalizationHighestNonZeroControl]);
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            StoreReferenceDebugState(debugStates,
                                     grid,
                                     block,
                                     DebugStatePurpose::FinalAddDzdc1,
                                     dzdcRealDigits,
                                     dzdcRealControl[FinalizationHighestNonZeroControl]);
            StoreReferenceDebugState(debugStates,
                                     grid,
                                     block,
                                     DebugStatePurpose::FinalAddDzdc2,
                                     dzdcImagDigits,
                                     dzdcImagControl[FinalizationHighestNonZeroControl]);
        }
    }

    constexpr uint32_t ActualDigits = SharkFloatParams::GlobalNumUint32;
    constexpr int DesiredBit = (static_cast<int>(ActualDigits) - 1) * 32 + 31;
    if (IsLeader(block)) {
        const uint32_t realHighestNonZeroPlusOne = realControl[FinalizationHighestNonZeroControl];
        if (realHighestNonZeroPlusOne == 0u) {
            realOutput->Exponent = -100'000'000;
            realOutput->SetNegative(false);
        } else {
            const uint32_t highestNonZero = realHighestNonZeroPlusOne - 1u;
            const int currentBit =
                static_cast<int>(highestNonZero) * 32 + 31 - __clz(realDigits[highestNonZero]);
            realOutput->Exponent = realExponent + currentBit - DesiredBit;
            realOutput->SetNegative(realControl[FinalizationNegativeControl] != 0u);
        }

        const uint32_t imagHighestNonZeroPlusOne = imagControl[FinalizationHighestNonZeroControl];
        if (imagHighestNonZeroPlusOne == 0u) {
            imagOutput->Exponent = -100'000'000;
            imagOutput->SetNegative(false);
        } else {
            const uint32_t highestNonZero = imagHighestNonZeroPlusOne - 1u;
            const int currentBit =
                static_cast<int>(highestNonZero) * 32 + 31 - __clz(imagDigits[highestNonZero]);
            imagOutput->Exponent = imagExponent + currentBit - DesiredBit;
            imagOutput->SetNegative(imagControl[FinalizationNegativeControl] != 0u);
        }

        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            const uint32_t dzdcRealHighestNonZeroPlusOne =
                dzdcRealControl[FinalizationHighestNonZeroControl];
            if (dzdcRealHighestNonZeroPlusOne == 0u) {
                dzdcRealOutput->Exponent = -100'000'000;
                dzdcRealOutput->SetNegative(false);
            } else {
                const uint32_t highestNonZero = dzdcRealHighestNonZeroPlusOne - 1u;
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(dzdcRealDigits[highestNonZero]);
                dzdcRealOutput->Exponent = dzdcRealExponent + currentBit - DesiredBit;
                dzdcRealOutput->SetNegative(dzdcRealControl[FinalizationNegativeControl] != 0u);
            }

            const uint32_t dzdcImagHighestNonZeroPlusOne =
                dzdcImagControl[FinalizationHighestNonZeroControl];
            if (dzdcImagHighestNonZeroPlusOne == 0u) {
                dzdcImagOutput->Exponent = -100'000'000;
                dzdcImagOutput->SetNegative(false);
            } else {
                const uint32_t highestNonZero = dzdcImagHighestNonZeroPlusOne - 1u;
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(dzdcImagDigits[highestNonZero]);
                dzdcImagOutput->Exponent = dzdcImagExponent + currentBit - DesiredBit;
                dzdcImagOutput->SetNegative(dzdcImagControl[FinalizationNegativeControl] != 0u);
            }
        }
    }

    for (uint32_t digit = GridThreadRank(block); digit < ActualDigits; digit += gridSize) {
        const int digitIndex = static_cast<int>(digit);
        {
            const uint32_t highestNonZeroPlusOne = realControl[FinalizationHighestNonZeroControl];
            if (highestNonZeroPlusOne == 0u) {
                realOutput->Digits[digitIndex] = 0u;
            } else {
                const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(realDigits[highestNonZero]);
                const int shift = currentBit - DesiredBit;
                realOutput->Digits[digitIndex] =
                    shift > 0 ? FunnelShiftRight(realDigits, digitIndex, magnitudeLength, shift)
                              : FunnelShiftLeft(realDigits, digitIndex, magnitudeLength, -shift);
            }
        }

        {
            const uint32_t highestNonZeroPlusOne = imagControl[FinalizationHighestNonZeroControl];
            if (highestNonZeroPlusOne == 0u) {
                imagOutput->Digits[digitIndex] = 0u;
            } else {
                const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                const int currentBit =
                    static_cast<int>(highestNonZero) * 32 + 31 - __clz(imagDigits[highestNonZero]);
                const int shift = currentBit - DesiredBit;
                imagOutput->Digits[digitIndex] =
                    shift > 0 ? FunnelShiftRight(imagDigits, digitIndex, magnitudeLength, shift)
                              : FunnelShiftLeft(imagDigits, digitIndex, magnitudeLength, -shift);
            }
        }

        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            {
                const uint32_t highestNonZeroPlusOne =
                    dzdcRealControl[FinalizationHighestNonZeroControl];
                if (highestNonZeroPlusOne == 0u) {
                    dzdcRealOutput->Digits[digitIndex] = 0u;
                } else {
                    const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                    const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                    const int currentBit = static_cast<int>(highestNonZero) * 32 + 31 -
                                           __clz(dzdcRealDigits[highestNonZero]);
                    const int shift = currentBit - DesiredBit;
                    dzdcRealOutput->Digits[digitIndex] =
                        shift > 0 ? FunnelShiftRight(dzdcRealDigits, digitIndex, magnitudeLength, shift)
                                  : FunnelShiftLeft(dzdcRealDigits, digitIndex, magnitudeLength, -shift);
                }
            }

            {
                const uint32_t highestNonZeroPlusOne =
                    dzdcImagControl[FinalizationHighestNonZeroControl];
                if (highestNonZeroPlusOne == 0u) {
                    dzdcImagOutput->Digits[digitIndex] = 0u;
                } else {
                    const uint32_t highestNonZero = highestNonZeroPlusOne - 1u;
                    const int magnitudeLength = static_cast<int>(highestNonZeroPlusOne);
                    const int currentBit = static_cast<int>(highestNonZero) * 32 + 31 -
                                           __clz(dzdcImagDigits[highestNonZero]);
                    const int shift = currentBit - DesiredBit;
                    dzdcImagOutput->Digits[digitIndex] =
                        shift > 0 ? FunnelShiftRight(dzdcImagDigits, digitIndex, magnitudeLength, shift)
                                  : FunnelShiftLeft(dzdcImagDigits, digitIndex, magnitudeLength, -shift);
                }
            }
        }
    }

    if constexpr (HpShark::Debug) {
        grid.sync();
        if (IsLeader(block)) {
            if (realControl[FinalizationHighestNonZeroControl] != 0u) {
                MattsCudaAssert((realOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
            }
            if (imagControl[FinalizationHighestNonZeroControl] != 0u) {
                MattsCudaAssert((imagOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
            }
            if constexpr (SharkFloatParams::EnableNewtonRaphson) {
                if (dzdcRealControl[FinalizationHighestNonZeroControl] != 0u) {
                    MattsCudaAssert((dzdcRealOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
                }
                if (dzdcImagControl[FinalizationHighestNonZeroControl] != 0u) {
                    MattsCudaAssert((dzdcImagOutput->Digits[ActualDigits - 1u] & 0x8000'0000u) != 0u);
                }
            }
        }
    }
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly uint64_t
PackMatrixCoefficient(cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      const HpSharkFloat<SharkFloatParams> *SharkRestrict value,
                      const SharkNTT::Plan &plan,
                      uint64_t inputScaleR,
                      uint32_t outputIndex,
                      uint32_t inputBitOffset,
                      uint32_t coefficientShift,
                      uint32_t residualBitShift,
                      bool negative)
{
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Wide) {
        if (plan.b == 20) {
            // Aligned bit reads clip both ends to the active precision, including
            // a short high coefficient and a partial low word after a shift.
            const int64_t bit = static_cast<int64_t>(inputBitOffset) +
                                (static_cast<int64_t>(outputIndex) - coefficientShift) * 20ll -
                                residualBitShift;
            const auto digit = ReadAlignedBits(*value, inputBitOffset, bit, 20);
            const auto scaled = MultiplyDigitByMontgomeryConstant(digit, inputScaleR);
            return negative ? SubPSerial(0ull, scaled) : scaled;
        }
    }
    if (plan.b == 16) {
        return PackAlignedForwardCoefficientScaled(grid,
                                                   block,
                                                   debugCombo,
                                                   value,
                                                   plan,
                                                   inputScaleR,
                                                   outputIndex,
                                                   inputBitOffset,
                                                   coefficientShift,
                                                   residualBitShift,
                                                   negative);
    }
    return PackAlignedForwardCoefficient(grid,
                                         block,
                                         debugCombo,
                                         value,
                                         plan,
                                         outputIndex,
                                         inputBitOffset,
                                         coefficientShift,
                                         residualBitShift,
                                         negative);
}

constexpr uint32_t MatrixScratchWords = 2u * 2u * (1024u + 8u);
constexpr uint32_t MatrixScratchWords96 = 4u * (2048u + 8u);
constexpr uint32_t MatrixRootFactorEntries = 256u;
constexpr uint32_t MatrixRootFactorWords = 3u * MatrixRootFactorEntries;
constexpr uint32_t MatrixCachedTwiddleStages = 7u;
constexpr uint32_t MatrixLocalTwiddleWords = (1u << MatrixCachedTwiddleStages) - 1u;
constexpr uint32_t MatrixRootCacheTagOffset = 0u;
constexpr uint64_t MatrixRootCacheDiagonalEligibleBit = 1ull << 63u;
constexpr uint32_t MatrixRootCacheForwardFactorsOffset = 1u;
constexpr uint32_t MatrixRootCacheInverseFactorsOffset =
    MatrixRootCacheForwardFactorsOffset + MatrixRootFactorWords;
constexpr uint32_t MatrixRootCacheForwardLocalOffset =
    MatrixRootCacheInverseFactorsOffset + MatrixRootFactorWords;
constexpr uint32_t MatrixRootCacheInverseLocalOffset =
    MatrixRootCacheForwardLocalOffset + MatrixLocalTwiddleWords;
constexpr uint32_t MatrixRootCacheWords = MatrixRootCacheInverseLocalOffset + MatrixLocalTwiddleWords;
constexpr uint32_t MatrixRootCacheOffsetWords = MatrixScratchWords;
constexpr uint32_t MatrixRootCacheOffsetWords96 = MatrixScratchWords96;

constexpr uint32_t MatrixDiagonalCacheEntriesTwoWay = 2048u;
constexpr uint32_t MatrixDiagonalCacheEntriesFourWay = 1024u;
constexpr uint32_t MatrixDiagonalCacheForwardOffsetWordsTwoWay = 8192u;
constexpr uint32_t MatrixDiagonalCacheInverseOffsetWordsTwoWay =
    MatrixDiagonalCacheForwardOffsetWordsTwoWay + MatrixDiagonalCacheEntriesTwoWay;
constexpr uint32_t MatrixDiagonalCacheForwardOffsetWordsFourWay = 10240u;
constexpr uint32_t MatrixDiagonalCacheInverseOffsetWordsFourWay =
    MatrixDiagonalCacheForwardOffsetWordsFourWay + MatrixDiagonalCacheEntriesFourWay;

template <NTT::Multiway Mode>
constexpr uint32_t
MatrixDiagonalCacheEntries()
{
    if constexpr (Mode == NTT::Multiway::FourWay)
        return MatrixDiagonalCacheEntriesFourWay;
    return MatrixDiagonalCacheEntriesTwoWay;
}

template <NTT::Multiway Mode>
constexpr uint32_t
MatrixDiagonalCacheForwardOffsetWords()
{
    if constexpr (Mode == NTT::Multiway::FourWay)
        return MatrixDiagonalCacheForwardOffsetWordsFourWay;
    return MatrixDiagonalCacheForwardOffsetWordsTwoWay;
}

template <NTT::Multiway Mode>
constexpr uint32_t
MatrixDiagonalCacheInverseOffsetWords()
{
    if constexpr (Mode == NTT::Multiway::FourWay)
        return MatrixDiagonalCacheInverseOffsetWordsFourWay;
    return MatrixDiagonalCacheInverseOffsetWordsTwoWay;
}

static_assert((MatrixRootCacheOffsetWords + MatrixRootCacheWords) * sizeof(uint64_t) <=
              HpShark::ReferenceMinimumSharedMemory);
static_assert((MatrixRootCacheOffsetWords96 + MatrixRootCacheWords) * sizeof(uint64_t) <= 96u * 1024u);
static_assert(2u * (2048u + 8u) <= MatrixScratchWords);
static_assert((MatrixRootCacheOffsetWords + MatrixRootCacheWords) <=
              MatrixDiagonalCacheForwardOffsetWordsTwoWay);
static_assert((MatrixDiagonalCacheInverseOffsetWordsTwoWay + MatrixDiagonalCacheEntriesTwoWay) *
                  sizeof(uint64_t) <=
              96u * 1024u);
static_assert((MatrixRootCacheOffsetWords96 + MatrixRootCacheWords) <=
              MatrixDiagonalCacheForwardOffsetWordsFourWay);
static_assert((MatrixDiagonalCacheInverseOffsetWordsFourWay + MatrixDiagonalCacheEntriesFourWay) *
                  sizeof(uint64_t) <=
              96u * 1024u);

template <NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixRootCacheOffsetForSharedMemory(uint32_t sharedMemoryBytes)
{
    static_assert(Mode == NTT::Multiway::TwoWay || Mode == NTT::Multiway::FourWay);
    // Two streams fit below the original cache offset even for a 2048-coefficient row.
    // Keep their cache address constant; only the four-stream layout needs relocation.
    if constexpr (Mode == NTT::Multiway::TwoWay)
        return MatrixRootCacheOffsetWords;
    else
        return sharedMemoryBytes >= 96u * 1024u ? MatrixRootCacheOffsetWords96
                                                : MatrixRootCacheOffsetWords;
}

static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixRootCacheIndex(uint32_t factor, uint32_t index)
{
    return factor == 0u ? index ^ (index >> 4u) : index;
}

static __device__ SharkForceInlineReleaseOnly void
InitializeMatrixRootCache(cooperative_groups::thread_block &block,
                          uint64_t *SharkRestrict sharedData,
                          uint32_t rootCacheOffsetWords)
{
    if (block.thread_index().x == 0u)
        sharedData[rootCacheOffsetWords + MatrixRootCacheTagOffset] = 0ull;
    block.sync();
}

static __device__ SharkForceInlineReleaseOnly uint64_t
LoadMatrixRootFactor(const uint64_t *SharkRestrict twiddles, int32_t stage, uint32_t index, uint64_t one)
{
    if (stage <= 0)
        return one;
    const uint32_t halfSpan = 1u << (static_cast<uint32_t>(stage) - 1u);
    uint64_t result = twiddles[halfSpan - 1u + (index & (halfSpan - 1u))];
    if ((index & halfSpan) != 0u)
        result = NTT::SubP(0ull, result);
    return result;
}

static __device__ SharkForceInlineReleaseOnly uint64_t
PrepareMatrixRootCache(cooperative_groups::thread_block &block,
                       uint64_t *SharkRestrict sharedData,
                       uint32_t rootCacheOffsetWords,
                       const SharkNTT::RootTables &roots,
                       uint32_t planSlot)
{
    uint64_t *SharkRestrict const cache = sharedData + rootCacheOffsetWords;
    const uint64_t expectedTag = static_cast<uint64_t>(planSlot) + 1ull;
    const uint64_t observedTag = cache[MatrixRootCacheTagOffset];
    if ((observedTag & ~MatrixRootCacheDiagonalEligibleBit) == expectedTag)
        return observedTag;

    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    const uint64_t oneForward = roots.stage_twiddles_fwd[0];
    const uint64_t oneInverse = roots.stage_twiddles_inv[0];
    const int32_t stages = roots.stages;
    for (uint32_t linear = rank; linear < MatrixRootFactorWords; linear += blockSize) {
        const uint32_t factor = linear / MatrixRootFactorEntries;
        const uint32_t index = linear - factor * MatrixRootFactorEntries;
        const uint32_t cacheIndex = MatrixRootCacheIndex(factor, index);
        const int32_t sourceStage = stages - static_cast<int32_t>(factor * 8u);
        cache[MatrixRootCacheForwardFactorsOffset + factor * MatrixRootFactorEntries + cacheIndex] =
            LoadMatrixRootFactor(roots.stage_twiddles_fwd, sourceStage, index, oneForward);
        cache[MatrixRootCacheInverseFactorsOffset + factor * MatrixRootFactorEntries + cacheIndex] =
            LoadMatrixRootFactor(roots.stage_twiddles_inv, sourceStage, index, oneInverse);
    }
    for (uint32_t linear = rank; linear < MatrixLocalTwiddleWords; linear += blockSize) {
        cache[MatrixRootCacheForwardLocalOffset + linear] = roots.stage_twiddles_fwd[linear];
        cache[MatrixRootCacheInverseLocalOffset + linear] = roots.stage_twiddles_inv[linear];
    }
    return 0ull;
}

static __device__ SharkForceInlineReleaseOnly void
StoreWarpAdjacentPair(uint64_t *SharkRestrict base, uint32_t lane, uint64_t upper, uint64_t lower)
{
    const uint4 packed = {static_cast<uint32_t>(upper),
                          static_cast<uint32_t>(upper >> 32u),
                          static_cast<uint32_t>(lower),
                          static_cast<uint32_t>(lower >> 32u)};
    reinterpret_cast<uint4 *>(base)[lane] = packed;
}

static __device__ SharkForceInlineReleaseOnly void
LoadWarpAdjacentPair(const uint64_t *SharkRestrict base, uint32_t lane, uint64_t &upper, uint64_t &lower)
{
    const uint4 packed = reinterpret_cast<const uint4 *>(base)[lane];
    upper = static_cast<uint64_t>(packed.x) | (static_cast<uint64_t>(packed.y) << 32u);
    lower = static_cast<uint64_t>(packed.z) | (static_cast<uint64_t>(packed.w) << 32u);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixForwardSharedButterfly(cooperative_groups::grid_group &grid,
                             cooperative_groups::thread_block &block,
                             DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                             uint64_t *SharkRestrict real,
                             uint64_t *SharkRestrict imag,
                             uint32_t offset0,
                             uint32_t offset1,
                             uint64_t twiddle)
{
    const uint64_t upperReal = real[offset0];
    const uint64_t lowerReal = real[offset1];
    const uint64_t upperImag = imag[offset0];
    const uint64_t lowerImag = imag[offset1];
    real[offset0] = NTT::AddP(upperReal, lowerReal);
    real[offset1] =
        NTT::MontgomeryMul(grid, block, debugCombo, NTT::SubP(upperReal, lowerReal), twiddle);
    imag[offset0] = NTT::AddP(upperImag, lowerImag);
    imag[offset1] =
        NTT::MontgomeryMul(grid, block, debugCombo, NTT::SubP(upperImag, lowerImag), twiddle);
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
MatrixInverseSharedButterfly(cooperative_groups::grid_group &grid,
                             cooperative_groups::thread_block &block,
                             DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                             uint64_t *SharkRestrict real,
                             uint64_t *SharkRestrict imag,
                             uint32_t offset0,
                             uint32_t offset1,
                             uint64_t twiddle)
{
    const uint64_t upperReal = real[offset0];
    const uint64_t realProduct = NTT::MontgomeryMul(grid, block, debugCombo, real[offset1], twiddle);
    const uint64_t upperImag = imag[offset0];
    const uint64_t imagProduct = NTT::MontgomeryMul(grid, block, debugCombo, imag[offset1], twiddle);
    real[offset0] = NTT::AddP(upperReal, realProduct);
    real[offset1] = NTT::SubP(upperReal, realProduct);
    imag[offset0] = NTT::AddP(upperImag, imagProduct);
    imag[offset1] = NTT::SubP(upperImag, imagProduct);
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixForwardSharedStages(cooperative_groups::grid_group &grid,
                          cooperative_groups::thread_block &block,
                          DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                          uint64_t *SharkRestrict real,
                          uint64_t *SharkRestrict imag,
                          uint64_t *SharkRestrict derivativeReal,
                          uint64_t *SharkRestrict derivativeImag,
                          uint32_t rowCount,
                          uint32_t rowPitch,
                          uint32_t length,
                          uint32_t stages,
                          uint32_t lowestStageExclusive,
                          const uint64_t *SharkRestrict cachedTwiddles,
                          const SharkNTT::RootTables &roots)
{
    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    const uint32_t pairsPerRow = length >> 1u;
    const uint32_t pairBits = pairsPerRow != 0u ? CountTrailingZeros(pairsPerRow) : 0u;
    const uint32_t pairMask = pairsPerRow != 0u ? pairsPerRow - 1u : 0u;
    const uint32_t totalPairs = rowCount * pairsPerRow;
    for (uint32_t stage = stages; stage > lowestStageExclusive; --stage) {
        const uint32_t butterflySpan = 1u << stage;
        const uint32_t halfSpan = butterflySpan >> 1u;
        const uint32_t halfSpanMask = halfSpan - 1u;
        const uint32_t twiddleOffset = halfSpan - 1u;
        const uint64_t *SharkRestrict stageTwiddles =
            stage <= MatrixCachedTwiddleStages ? cachedTwiddles : roots.stage_twiddles_fwd;
        for (uint32_t pair = rank; pair < totalPairs; pair += blockSize) {
            const uint32_t row = pair >> pairBits;
            const uint32_t rowPair = pair & pairMask;
            const uint32_t group = rowPair >> (stage - 1u);
            const uint32_t j = rowPair & halfSpanMask;
            const uint32_t index0 = (group << stage) + j;
            const uint32_t index1 = index0 + halfSpan;
            const uint64_t twiddle = stageTwiddles[twiddleOffset + j];
            const uint32_t rowBase = row * rowPitch;
            MatrixForwardSharedButterfly<SharkFloatParams>(
                grid, block, debugCombo, real, imag, rowBase + index0, rowBase + index1, twiddle);
            if constexpr (Mode == NTT::Multiway::FourWay) {
                MatrixForwardSharedButterfly<SharkFloatParams>(grid,
                                                               block,
                                                               debugCombo,
                                                               derivativeReal,
                                                               derivativeImag,
                                                               rowBase + index0,
                                                               rowBase + index1,
                                                               twiddle);
            }
        }
        block.sync();
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixForwardWarpLocalPair(cooperative_groups::grid_group &grid,
                           cooperative_groups::thread_block &block,
                           DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                           uint64_t *SharkRestrict dataA,
                           uint64_t *SharkRestrict dataB,
                           uint64_t *SharkRestrict dataC,
                           uint64_t *SharkRestrict dataD,
                           uint32_t rowCount,
                           uint32_t rowLength,
                           uint32_t rowPitch,
                           const uint64_t *SharkRestrict warpTwiddles)
{
    constexpr uint32_t WarpSize = 32u;
    constexpr uint32_t SubgroupSize = 16u;
    constexpr uint32_t CoefficientsPerSubgroup = 32u;
    constexpr uint32_t CoefficientsPerWarp = 64u;
    constexpr uint32_t WarpLocalStages = 5u;
    const uint32_t lane = block.thread_index().x & (WarpSize - 1u);
    const uint32_t subgroupLane = lane & (SubgroupSize - 1u);
    const uint32_t subgroupIndex = lane / SubgroupSize;
    const uint32_t warp = block.thread_index().x / WarpSize;
    const uint32_t warpsPerBlock = block.size() / WarpSize;
    const uint32_t warpsPerRow = rowLength >> 6u;
    const uint32_t rowBits = CountTrailingZeros(warpsPerRow);
    const uint32_t rowMask = warpsPerRow - 1u;
    const uint32_t chunkCount = rowCount * warpsPerRow;
    constexpr uint32_t streamPairCount = Mode == NTT::Multiway::FourWay ? 2u : 1u;
    const uint32_t totalChunks = chunkCount * streamPairCount;
    for (uint32_t chunk = warp; chunk < totalChunks; chunk += warpsPerBlock) {
        uint32_t streamPair = 0u;
        uint32_t streamChunk = chunk;
        if constexpr (Mode == NTT::Multiway::FourWay) {
            streamPair = chunk & 1u;
            streamChunk = chunk >> 1u;
        }
        const uint32_t row = streamChunk >> rowBits;
        const uint32_t rowWarp = streamChunk & rowMask;
        const uint32_t groupBase =
            row * rowPitch + rowWarp * CoefficientsPerWarp + subgroupIndex * CoefficientsPerSubgroup;
        const uint32_t upperIndex = groupBase + subgroupLane;
        const uint32_t lowerIndex = upperIndex + SubgroupSize;
        uint64_t *SharkRestrict streamA = dataA;
        uint64_t *SharkRestrict streamB = dataB;
        if constexpr (Mode == NTT::Multiway::FourWay) {
            if (streamPair != 0u) {
                streamA = dataC;
                streamB = dataD;
            }
        }
        uint64_t upperA = streamA[upperIndex];
        uint64_t lowerA = streamA[lowerIndex];
        uint64_t upperB = streamB[upperIndex];
        uint64_t lowerB = streamB[lowerIndex];
        uint64_t twiddle = LoadMatrixWarpStageTwiddle(warpTwiddles, WarpLocalStages, subgroupLane);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, upperA, lowerA);
        ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, upperB, lowerB);
        for (uint32_t stage = WarpLocalStages - 1u; stage > 0u; --stage) {
            const uint32_t shuffleDistance = 1u << (stage - 1u);
            const bool ownsLowerInput = (subgroupLane & shuffleDistance) != 0u;
            uint64_t upper = 0u;
            uint64_t lower = 0u;
            RegroupWarpButterfly(upperA, lowerA, shuffleDistance, ownsLowerInput, upper, lower);
            upperA = upper;
            lowerA = lower;
            RegroupWarpButterfly(upperB, lowerB, shuffleDistance, ownsLowerInput, upper, lower);
            upperB = upper;
            lowerB = lower;
            twiddle = LoadMatrixWarpStageTwiddle(warpTwiddles, stage, subgroupLane);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, upperA, lowerA);
            ApplyWarpDIFButterfly(grid, block, debugCombo, twiddle, upperB, lowerB);
        }
        // The DIF regrouping changes each lane's ownership from the input
        // half-group pair to two adjacent output coefficients.
        StoreWarpAdjacentPair(streamA + groupBase, subgroupLane, upperA, lowerA);
        StoreWarpAdjacentPair(streamB + groupBase, subgroupLane, upperB, lowerB);
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixInverseWarpLocalPair(cooperative_groups::grid_group &grid,
                           cooperative_groups::thread_block &block,
                           DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                           uint64_t *SharkRestrict dataA,
                           uint64_t *SharkRestrict dataB,
                           uint64_t *SharkRestrict dataC,
                           uint64_t *SharkRestrict dataD,
                           uint32_t rowCount,
                           uint32_t rowLength,
                           uint32_t rowPitch,
                           const uint64_t *SharkRestrict warpTwiddles)
{
    constexpr uint32_t WarpSize = 32u;
    constexpr uint32_t SubgroupSize = 16u;
    constexpr uint32_t CoefficientsPerSubgroup = 32u;
    constexpr uint32_t CoefficientsPerWarp = 64u;
    constexpr uint32_t WarpLocalStages = 5u;
    const uint32_t lane = block.thread_index().x & (WarpSize - 1u);
    const uint32_t subgroupLane = lane & (SubgroupSize - 1u);
    const uint32_t subgroupIndex = lane / SubgroupSize;
    const uint32_t warp = block.thread_index().x / WarpSize;
    const uint32_t warpsPerBlock = block.size() / WarpSize;
    const uint32_t warpsPerRow = rowLength >> 6u;
    const uint32_t rowBits = CountTrailingZeros(warpsPerRow);
    const uint32_t rowMask = warpsPerRow - 1u;
    const uint32_t chunkCount = rowCount * warpsPerRow;
    constexpr uint32_t streamPairCount = Mode == NTT::Multiway::FourWay ? 2u : 1u;
    const uint32_t totalChunks = chunkCount * streamPairCount;
    for (uint32_t chunk = warp; chunk < totalChunks; chunk += warpsPerBlock) {
        uint32_t streamPair = 0u;
        uint32_t streamChunk = chunk;
        if constexpr (Mode == NTT::Multiway::FourWay) {
            streamPair = chunk & 1u;
            streamChunk = chunk >> 1u;
        }
        const uint32_t row = streamChunk >> rowBits;
        const uint32_t rowWarp = streamChunk & rowMask;
        const uint32_t groupBase =
            row * rowPitch + rowWarp * CoefficientsPerWarp + subgroupIndex * CoefficientsPerSubgroup;
        const uint32_t upperIndex = groupBase + subgroupLane;
        const uint32_t lowerIndex = upperIndex + SubgroupSize;
        const uint64_t *SharkRestrict streamA = dataA;
        const uint64_t *SharkRestrict streamB = dataB;
        uint64_t *SharkRestrict outputA = dataA;
        uint64_t *SharkRestrict outputB = dataB;
        if constexpr (Mode == NTT::Multiway::FourWay) {
            if (streamPair != 0u) {
                streamA = dataC;
                streamB = dataD;
                outputA = dataC;
                outputB = dataD;
            }
        }
        // The DIT sequence starts with adjacent coefficients produced by the
        // forward DIF regrouping, then restores the half-group ownership.
        uint64_t upper;
        uint64_t lower;
        uint64_t upperB;
        uint64_t lowerB;
        LoadWarpAdjacentPair(streamA + groupBase, subgroupLane, upper, lower);
        LoadWarpAdjacentPair(streamB + groupBase, subgroupLane, upperB, lowerB);
        uint64_t twiddle = LoadMatrixWarpStageTwiddle(warpTwiddles, 1u, subgroupLane);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, upper, lower);
        ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, upperB, lowerB);
        for (uint32_t stage = 2u; stage <= WarpLocalStages; ++stage) {
            const uint32_t shuffleDistance = 1u << (stage - 2u);
            const bool ownsLowerInput = (subgroupLane & shuffleDistance) != 0u;
            uint64_t regroupedUpper = 0u;
            uint64_t regroupedLower = 0u;
            RegroupWarpButterfly(
                upper, lower, shuffleDistance, ownsLowerInput, regroupedUpper, regroupedLower);
            upper = regroupedUpper;
            lower = regroupedLower;
            RegroupWarpButterfly(
                upperB, lowerB, shuffleDistance, ownsLowerInput, regroupedUpper, regroupedLower);
            upperB = regroupedUpper;
            lowerB = regroupedLower;
            twiddle = LoadMatrixWarpStageTwiddle(warpTwiddles, stage, subgroupLane);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, upper, lower);
            ApplyWarpDITButterfly(grid, block, debugCombo, twiddle, upperB, lowerB);
        }
        outputA[upperIndex] = upper;
        outputA[lowerIndex] = lower;
        outputB[upperIndex] = upperB;
        outputB[lowerIndex] = lowerB;
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixForwardLocal(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict real,
                   uint64_t *SharkRestrict imag,
                   uint64_t *SharkRestrict derivativeReal,
                   uint64_t *SharkRestrict derivativeImag,
                   uint32_t rowCount,
                   uint32_t rowPitch,
                   uint32_t length,
                   uint32_t stages,
                   const uint64_t *SharkRestrict rootCache,
                   const SharkNTT::RootTables &roots)
{
    const bool useWarpLocal = length >= 64u && stages > 5u;
    const uint32_t lowestStageExclusive = useWarpLocal ? 5u : 0u;
    MatrixForwardSharedStages<SharkFloatParams, Mode>(grid,
                                                      block,
                                                      debugCombo,
                                                      real,
                                                      imag,
                                                      derivativeReal,
                                                      derivativeImag,
                                                      rowCount,
                                                      rowPitch,
                                                      length,
                                                      stages,
                                                      lowestStageExclusive,
                                                      rootCache + MatrixRootCacheForwardLocalOffset,
                                                      roots);
    if (useWarpLocal) {
        MatrixForwardWarpLocalPair<SharkFloatParams, Mode>(
            grid,
            block,
            debugCombo,
            real,
            imag,
            derivativeReal,
            derivativeImag,
            rowCount,
            length,
            rowPitch,
            rootCache + MatrixRootCacheForwardLocalOffset);
        block.sync();
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixInverseSharedStages(cooperative_groups::grid_group &grid,
                          cooperative_groups::thread_block &block,
                          DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                          uint64_t *SharkRestrict real,
                          uint64_t *SharkRestrict imag,
                          uint64_t *SharkRestrict derivativeReal,
                          uint64_t *SharkRestrict derivativeImag,
                          uint32_t rowCount,
                          uint32_t rowPitch,
                          uint32_t length,
                          uint32_t stages,
                          uint32_t firstStage,
                          const uint64_t *SharkRestrict cachedTwiddles,
                          const SharkNTT::RootTables &roots)
{
    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    const uint32_t pairsPerRow = length >> 1u;
    const uint32_t pairBits = pairsPerRow != 0u ? CountTrailingZeros(pairsPerRow) : 0u;
    const uint32_t pairMask = pairsPerRow != 0u ? pairsPerRow - 1u : 0u;
    const uint32_t totalPairs = rowCount * pairsPerRow;
    for (uint32_t stage = firstStage; stage <= stages; ++stage) {
        const uint32_t butterflySpan = 1u << stage;
        const uint32_t halfSpan = butterflySpan >> 1u;
        const uint32_t halfSpanMask = halfSpan - 1u;
        const uint32_t twiddleOffset = halfSpan - 1u;
        const uint64_t *SharkRestrict stageTwiddles =
            stage <= MatrixCachedTwiddleStages ? cachedTwiddles : roots.stage_twiddles_inv;
        for (uint32_t pair = rank; pair < totalPairs; pair += blockSize) {
            const uint32_t row = pair >> pairBits;
            const uint32_t rowPair = pair & pairMask;
            const uint32_t group = rowPair >> (stage - 1u);
            const uint32_t j = rowPair & halfSpanMask;
            const uint32_t index0 = (group << stage) + j;
            const uint32_t index1 = index0 + halfSpan;
            const uint32_t rowBase = row * rowPitch;
            const uint64_t twiddle = stageTwiddles[twiddleOffset + j];
            MatrixInverseSharedButterfly<SharkFloatParams>(
                grid, block, debugCombo, real, imag, rowBase + index0, rowBase + index1, twiddle);
            if constexpr (Mode == NTT::Multiway::FourWay) {
                MatrixInverseSharedButterfly<SharkFloatParams>(grid,
                                                               block,
                                                               debugCombo,
                                                               derivativeReal,
                                                               derivativeImag,
                                                               rowBase + index0,
                                                               rowBase + index1,
                                                               twiddle);
            }
        }
        block.sync();
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixInverseLocal(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict real,
                   uint64_t *SharkRestrict imag,
                   uint64_t *SharkRestrict derivativeReal,
                   uint64_t *SharkRestrict derivativeImag,
                   uint32_t rowCount,
                   uint32_t rowPitch,
                   uint32_t length,
                   uint32_t stages,
                   const uint64_t *SharkRestrict rootCache,
                   const SharkNTT::RootTables &roots)
{
    const bool useWarpLocal = length >= 64u && stages > 5u;
    if (useWarpLocal) {
        MatrixInverseWarpLocalPair<SharkFloatParams, Mode>(
            grid,
            block,
            debugCombo,
            real,
            imag,
            derivativeReal,
            derivativeImag,
            rowCount,
            length,
            rowPitch,
            rootCache + MatrixRootCacheInverseLocalOffset);
        block.sync();
        MatrixInverseSharedStages<SharkFloatParams, Mode>(grid,
                                                          block,
                                                          debugCombo,
                                                          real,
                                                          imag,
                                                          derivativeReal,
                                                          derivativeImag,
                                                          rowCount,
                                                          rowPitch,
                                                          length,
                                                          stages,
                                                          6u,
                                                          rootCache + MatrixRootCacheInverseLocalOffset,
                                                          roots);
    } else {
        MatrixInverseSharedStages<SharkFloatParams, Mode>(grid,
                                                          block,
                                                          debugCombo,
                                                          real,
                                                          imag,
                                                          derivativeReal,
                                                          derivativeImag,
                                                          rowCount,
                                                          rowPitch,
                                                          length,
                                                          stages,
                                                          1u,
                                                          rootCache + MatrixRootCacheInverseLocalOffset,
                                                          roots);
    }
}

template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly uint64_t
MatrixDiagonalTwiddle(cooperative_groups::grid_group &grid,
                      cooperative_groups::thread_block &block,
                      DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                      const uint64_t *SharkRestrict rootCache,
                      uint32_t activeStage,
                      uint32_t spanStage,
                      uint64_t exponent,
                      bool inverse)
{
    const uint32_t scaledExponent = static_cast<uint32_t>(exponent & ((1ull << spanStage) - 1ull))
                                    << (activeStage - spanStage);
    const uint32_t factorOffset =
        inverse ? MatrixRootCacheInverseFactorsOffset : MatrixRootCacheForwardFactorsOffset;
    const uint64_t *SharkRestrict factors = rootCache + factorOffset;
    const uint32_t factor0Index = scaledExponent & (MatrixRootFactorEntries - 1u);
    uint64_t twiddle = factors[MatrixRootCacheIndex(0u, factor0Index)];
    if (activeStage > 8u) {
        twiddle = NTT::MontgomeryMul(grid,
                                     block,
                                     debugCombo,
                                     twiddle,
                                     factors[MatrixRootFactorEntries +
                                             ((scaledExponent >> 8u) & (MatrixRootFactorEntries - 1u))]);
    }
    if (activeStage > 16u) {
        twiddle =
            NTT::MontgomeryMul(grid,
                               block,
                               debugCombo,
                               twiddle,
                               factors[2u * MatrixRootFactorEntries +
                                       ((scaledExponent >> 16u) & (MatrixRootFactorEntries - 1u))]);
    }
    // LoadMatrixRootFactor extends each half-circle stage table to the full root
    // circle, so the upper (sign) half of the exponent is already encoded above;
    // an additional negation of the top exponent bit would be a double negation.
    return twiddle;
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixApplyDiagonal(cooperative_groups::grid_group &grid,
                    cooperative_groups::thread_block &block,
                    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                    const uint64_t *SharkRestrict rootCache,
                    uint32_t activeN,
                    uint64_t *SharkRestrict real,
                    uint64_t *SharkRestrict imag,
                    uint64_t *SharkRestrict derivativeReal,
                    uint64_t *SharkRestrict derivativeImag,
                    uint32_t length,
                    uint32_t span,
                    uint32_t fixedIndex,
                    uint32_t coordinateBits,
                    uint32_t coordinateStride,
                    uint32_t coordinateOffset,
                    bool reverseCoordinate,
                    bool inverse,
                    const SharkNTT::RootTables &roots)
{
    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    const uint32_t activeStage = CountTrailingZeros(activeN);
    const uint32_t spanStage = CountTrailingZeros(span);
    (void)roots;
    for (uint32_t index = rank; index < length; index += blockSize) {
        uint32_t coordinate = index * coordinateStride + coordinateOffset;
        if (reverseCoordinate) {
            coordinate = 0u;
            uint32_t remaining = index;
            for (uint32_t bit = 0u; bit < coordinateBits; ++bit) {
                coordinate = (coordinate << 1u) | (remaining & 1u);
                remaining >>= 1u;
            }
        }
        const uint64_t exponent = static_cast<uint64_t>(fixedIndex) * coordinate;
        const uint64_t twiddle = MatrixDiagonalTwiddle(
            grid, block, debugCombo, rootCache, activeStage, spanStage, exponent, inverse);
        real[index] = NTT::MontgomeryMul(grid, block, debugCombo, real[index], twiddle);
        imag[index] = NTT::MontgomeryMul(grid, block, debugCombo, imag[index], twiddle);
        if constexpr (Mode == NTT::Multiway::FourWay) {
            derivativeReal[index] =
                NTT::MontgomeryMul(grid, block, debugCombo, derivativeReal[index], twiddle);
            derivativeImag[index] =
                NTT::MontgomeryMul(grid, block, debugCombo, derivativeImag[index], twiddle);
        }
    }
    block.sync();
}

static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixReverseBits(uint32_t value, uint32_t bits)
{
    return bits == 0u ? 0u : __brev(value) >> (32u - bits);
}

template <NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixRowsPerTile(uint32_t length)
{
    if constexpr (Mode == NTT::Multiway::FourWay)
        return length <= 256u ? 2u : 1u;
    return length <= 1024u ? 2u : 1u;
}

template <NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixDimensionCount(uint32_t stages, uint32_t bitsPerDimension)
{
    (void)Mode;
    return stages == 0u ? 1u : (stages + bitsPerDimension - 1u) / bitsPerDimension;
}

template <NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixDimensionBitsPerDimension(uint32_t sharedMemoryBytes)
{
    if constexpr (Mode == NTT::Multiway::FourWay)
        return sharedMemoryBytes >= 96u * 1024u ? 11u : 10u;
    return 11u;
}

static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixDimensionBits(uint32_t stages, uint32_t dimensionCount, uint32_t dimension)
{
    const uint32_t baseBits = stages / dimensionCount;
    const uint32_t extraBits = stages % dimensionCount;
    const uint32_t smallDimensions = dimensionCount - extraBits;
    return baseBits + (dimension >= smallDimensions ? 1u : 0u);
}

static __device__ SharkForceInlineReleaseOnly uint32_t
MatrixDimensionPrefixBits(uint32_t stages, uint32_t dimensionCount, uint32_t dimension)
{
    const uint32_t baseBits = stages / dimensionCount;
    const uint32_t extraBits = stages % dimensionCount;
    const uint32_t smallDimensions = dimensionCount - extraBits;
    return dimension * baseBits + (dimension > smallDimensions ? dimension - smallDimensions : 0u);
}

template <NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly bool
MatrixDiagonalCacheEligible(uint32_t sharedMemoryBytes,
                            uint32_t activeN,
                            uint32_t stages,
                            uint32_t dimensionCount)
{
    if (sharedMemoryBytes < 96u * 1024u || dimensionCount != 2u)
        return false;

    const uint32_t forwardBits = MatrixDimensionBits(stages, dimensionCount, 0u);
    const uint32_t centerBits = MatrixDimensionBits(stages, dimensionCount, 1u);
    if (forwardBits < 6u || centerBits < 6u)
        return false;

    const uint32_t forwardF = 1u << forwardBits;
    const uint32_t forwardRowsPerTile = MatrixRowsPerTile<Mode>(forwardF);
    const uint32_t forwardRowCount = activeN / forwardF;

    const uint32_t centerF = 1u << centerBits;
    const uint32_t centerRowsPerTile = MatrixRowsPerTile<Mode>(centerF);
    const uint32_t centerRowCount = activeN / centerF;

    const uint64_t capacity = MatrixDiagonalCacheEntries<Mode>();
    const uint64_t gridRows = static_cast<uint64_t>(gridDim.x);
    return static_cast<uint64_t>(forwardRowCount) <= gridRows * forwardRowsPerTile &&
           static_cast<uint64_t>(forwardRowsPerTile) * forwardF <= capacity &&
           static_cast<uint64_t>(centerRowCount) <= gridRows * centerRowsPerTile &&
           static_cast<uint64_t>(centerRowsPerTile) * centerF <= capacity;
}

template <NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
PrepareMatrixDiagonalCache(cooperative_groups::thread_block &block,
                           uint64_t *SharkRestrict sharedData,
                           uint32_t activeN,
                           uint32_t stages,
                           uint32_t dimensionCount,
                           const SharkNTT::RootTables &roots)
{
    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    const uint64_t oneForward = roots.stage_twiddles_fwd[0];
    const uint64_t oneInverse = roots.stage_twiddles_inv[0];

    const uint32_t forwardBits = MatrixDimensionBits(stages, dimensionCount, 0u);
    const uint32_t forwardF = 1u << forwardBits;
    const uint32_t forwardS = activeN / forwardF;
    const uint32_t forwardRowsPerTile = MatrixRowsPerTile<Mode>(forwardF);
    const uint32_t forwardRowCount = forwardS;
    const uint32_t forwardFirstRow = blockIdx.x * forwardRowsPerTile;
    const uint32_t forwardActiveRows = forwardFirstRow < forwardRowCount
                                           ? min(forwardRowsPerTile, forwardRowCount - forwardFirstRow)
                                           : 0u;
    uint64_t *SharkRestrict const forwardCache =
        sharedData + MatrixDiagonalCacheForwardOffsetWords<Mode>();
    for (uint32_t linear = rank; linear < forwardActiveRows * forwardF; linear += blockSize) {
        const bool interleaveRows = forwardActiveRows == 2u;
        const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
        const uint32_t q = interleaveRows ? (linear >> 1u) : linear;
        const uint32_t row = forwardFirstRow + localRow;
        const uint32_t Q = row / forwardS;
        const uint32_t j = row - Q * forwardS;
        const uint32_t coordinate = MatrixReverseBits(q, forwardBits);
        const uint32_t exponent = static_cast<uint32_t>(static_cast<uint64_t>(j) * coordinate);
        forwardCache[linear] = LoadMatrixRootFactor(
            roots.stage_twiddles_fwd, static_cast<int32_t>(stages), exponent, oneForward);
    }

    const uint32_t centerBits = MatrixDimensionBits(stages, dimensionCount, 1u);
    const uint32_t centerF = 1u << centerBits;
    const uint32_t centerRowCount = activeN / centerF;
    const uint32_t centerRowsPerTile = MatrixRowsPerTile<Mode>(centerF);
    const uint32_t centerFirstRow = blockIdx.x * centerRowsPerTile;
    const uint32_t centerActiveRows =
        centerFirstRow < centerRowCount ? min(centerRowsPerTile, centerRowCount - centerFirstRow) : 0u;
    const uint32_t previousF = forwardF;
    uint64_t *SharkRestrict const inverseCache =
        sharedData + MatrixDiagonalCacheInverseOffsetWords<Mode>();
    for (uint32_t linear = rank; linear < centerActiveRows * centerF; linear += blockSize) {
        const bool interleaveRows = centerActiveRows == 2u;
        const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
        const uint32_t i = interleaveRows ? (linear >> 1u) : linear;
        const uint32_t row = centerFirstRow + localRow;
        const uint32_t previousQ = row % previousF;
        const uint32_t previousK = MatrixReverseBits(previousQ, forwardBits);
        const uint32_t exponent = static_cast<uint32_t>(static_cast<uint64_t>(previousK) * i);
        inverseCache[linear] = LoadMatrixRootFactor(
            roots.stage_twiddles_inv, static_cast<int32_t>(stages), exponent, oneInverse);
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixForwardPhase(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict sharedData,
                   const SharkNTT::Plan &plan,
                   const SharkNTT::RootTables &roots,
                   const HpSharkFloat<SharkFloatParams> &zReal,
                   const HpSharkFloat<SharkFloatParams> &zImag,
                   const HpSharkFloat<SharkFloatParams> &dzdcReal,
                   const HpSharkFloat<SharkFloatParams> &dzdcImag,
                   const HpSharkReferenceIterationPlan &iterationPlan,
                   uint64_t *SharkRestrict inputReal,
                   uint64_t *SharkRestrict inputImag,
                   uint64_t *SharkRestrict inputDzdcReal,
                   uint64_t *SharkRestrict inputDzdcImag,
                   uint64_t *SharkRestrict outputReal,
                   uint64_t *SharkRestrict outputImag,
                   uint64_t *SharkRestrict outputDzdcReal,
                   uint64_t *SharkRestrict outputDzdcImag,
                   uint32_t activeN,
                   uint32_t F,
                   uint32_t P,
                   uint32_t S,
                   uint32_t ignoredPrecisionBits,
                   bool canonicalInput,
                   const uint64_t *SharkRestrict rootCache,
                   bool diagonalCacheEnabled)
{
    const uint32_t rowCount = P * S;
    const uint32_t rowsPerTile = MatrixRowsPerTile<Mode>(F);
    const uint32_t rowPitch = F + 8u;
    uint64_t *SharkRestrict sharedReal = sharedData;
    uint64_t *SharkRestrict sharedImag = sharedReal + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcReal = sharedImag + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcImag = sharedDzdcReal + rowsPerTile * rowPitch;
    const uint32_t blockRows = rowsPerTile;
    const uint32_t gridRows = static_cast<uint32_t>(gridDim.x) * blockRows;
    const uint32_t firstRow = blockIdx.x * blockRows;

    const uint32_t stageCount = CountTrailingZeros(F);
    const uint32_t activeStage = CountTrailingZeros(activeN);
    const uint32_t diagonalSpanStage = CountTrailingZeros(S) + stageCount;
    if (F >= 64u && stageCount > 5u) {
        for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
            const uint32_t activeRows = min(rowsPerTile, rowCount - rowBase);
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t i = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
                uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t M = F * S;
                const uint32_t inputIndex = Q * M + i * S + j;
                if (canonicalInput) {
                    rowReal[i] = PackMatrixCoefficient(grid,
                                                       block,
                                                       debugCombo,
                                                       &zReal,
                                                       plan,
                                                       roots.InputScaleR,
                                                       inputIndex,
                                                       ignoredPrecisionBits,
                                                       iterationPlan.ZRealCoefficientShift,
                                                       iterationPlan.ZRealResidualBitShift,
                                                       zReal.GetNegative());
                    rowImag[i] = PackMatrixCoefficient(grid,
                                                       block,
                                                       debugCombo,
                                                       &zImag,
                                                       plan,
                                                       roots.InputScaleR,
                                                       inputIndex,
                                                       ignoredPrecisionBits,
                                                       iterationPlan.ZImagCoefficientShift,
                                                       iterationPlan.ZImagResidualBitShift,
                                                       zImag.GetNegative());
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        rowDzdcReal[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcReal,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcRealCoefficientShift,
                                                               iterationPlan.DzdcRealResidualBitShift,
                                                               dzdcReal.GetNegative());
                        rowDzdcImag[i] = PackMatrixCoefficient(grid,
                                                               block,
                                                               debugCombo,
                                                               &dzdcImag,
                                                               plan,
                                                               roots.InputScaleR,
                                                               inputIndex,
                                                               ignoredPrecisionBits,
                                                               iterationPlan.DzdcImagCoefficientShift,
                                                               iterationPlan.DzdcImagResidualBitShift,
                                                               dzdcImag.GetNegative());
                    }
                } else {
                    rowReal[i] = inputReal[inputIndex];
                    rowImag[i] = inputImag[inputIndex];
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        rowDzdcReal[i] = inputDzdcReal[inputIndex];
                        rowDzdcImag[i] = inputDzdcImag[inputIndex];
                    }
                }
            }
            block.sync();
            MatrixForwardLocal<SharkFloatParams, Mode>(grid,
                                                       block,
                                                       debugCombo,
                                                       sharedReal,
                                                       sharedImag,
                                                       sharedDzdcReal,
                                                       sharedDzdcImag,
                                                       activeRows,
                                                       rowPitch,
                                                       F,
                                                       stageCount,
                                                       rootCache,
                                                       roots);
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t q = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t outputIndex = Q * F * S + q * S + j;
                const uint64_t twiddle =
                    diagonalCacheEnabled
                        ? sharedData[MatrixDiagonalCacheForwardOffsetWords<Mode>() + linear]
                        : MatrixDiagonalTwiddle(
                              grid,
                              block,
                              debugCombo,
                              rootCache,
                              activeStage,
                              diagonalSpanStage,
                              static_cast<uint64_t>(j) * MatrixReverseBits(q, stageCount),
                              false);
                outputReal[outputIndex] = NTT::MontgomeryMul(
                    grid, block, debugCombo, sharedReal[localRow * rowPitch + q], twiddle);
                outputImag[outputIndex] = NTT::MontgomeryMul(
                    grid, block, debugCombo, sharedImag[localRow * rowPitch + q], twiddle);
                if constexpr (Mode == NTT::Multiway::FourWay) {
                    outputDzdcReal[outputIndex] = NTT::MontgomeryMul(
                        grid, block, debugCombo, sharedDzdcReal[localRow * rowPitch + q], twiddle);
                    outputDzdcImag[outputIndex] = NTT::MontgomeryMul(
                        grid, block, debugCombo, sharedDzdcImag[localRow * rowPitch + q], twiddle);
                }
            }
            block.sync();
        }
        grid.sync();
        return;
    }

    for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
        for (uint32_t localRow = 0u; localRow < rowsPerTile; ++localRow) {
            const uint32_t row = rowBase + localRow;
            uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
            const bool active = row < rowCount;
            if (active) {
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t M = F * S;
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                for (uint32_t i = rank; i < F; i += blockSize) {
                    const uint32_t inputIndex = Q * M + i * S + j;
                    if (canonicalInput) {
                        rowReal[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &zReal,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.ZRealCoefficientShift,
                                                           iterationPlan.ZRealResidualBitShift,
                                                           zReal.GetNegative());
                        rowImag[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &zImag,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.ZImagCoefficientShift,
                                                           iterationPlan.ZImagResidualBitShift,
                                                           zImag.GetNegative());
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            rowDzdcReal[i] =
                                PackMatrixCoefficient(grid,
                                                      block,
                                                      debugCombo,
                                                      &dzdcReal,
                                                      plan,
                                                      roots.InputScaleR,
                                                      inputIndex,
                                                      ignoredPrecisionBits,
                                                      iterationPlan.DzdcRealCoefficientShift,
                                                      iterationPlan.DzdcRealResidualBitShift,
                                                      dzdcReal.GetNegative());
                            rowDzdcImag[i] =
                                PackMatrixCoefficient(grid,
                                                      block,
                                                      debugCombo,
                                                      &dzdcImag,
                                                      plan,
                                                      roots.InputScaleR,
                                                      inputIndex,
                                                      ignoredPrecisionBits,
                                                      iterationPlan.DzdcImagCoefficientShift,
                                                      iterationPlan.DzdcImagResidualBitShift,
                                                      dzdcImag.GetNegative());
                        }
                    } else {
                        rowReal[i] = inputReal[inputIndex];
                        rowImag[i] = inputImag[inputIndex];
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            rowDzdcReal[i] = inputDzdcReal[inputIndex];
                            rowDzdcImag[i] = inputDzdcImag[inputIndex];
                        }
                    }
                }
            }
            block.sync();
            if (active) {
                MatrixForwardLocal<SharkFloatParams, Mode>(grid,
                                                           block,
                                                           debugCombo,
                                                           rowReal,
                                                           rowImag,
                                                           rowDzdcReal,
                                                           rowDzdcImag,
                                                           1u,
                                                           rowPitch,
                                                           F,
                                                           stageCount,
                                                           rootCache,
                                                           roots);
                const uint32_t Q = row / S;
                const uint32_t j = row - Q * S;
                const uint32_t M = F * S;
                MatrixApplyDiagonal<SharkFloatParams, Mode>(grid,
                                                            block,
                                                            debugCombo,
                                                            rootCache,
                                                            activeN,
                                                            rowReal,
                                                            rowImag,
                                                            rowDzdcReal,
                                                            rowDzdcImag,
                                                            F,
                                                            M,
                                                            j,
                                                            CountTrailingZeros(F),
                                                            1u,
                                                            0u,
                                                            true,
                                                            false,
                                                            roots);
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                for (uint32_t q = rank; q < F; q += blockSize) {
                    const uint32_t outputIndex = Q * M + q * S + j;
                    outputReal[outputIndex] = rowReal[q];
                    outputImag[outputIndex] = rowImag[q];
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        outputDzdcReal[outputIndex] = rowDzdcReal[q];
                        outputDzdcImag[outputIndex] = rowDzdcImag[q];
                    }
                }
            }
            block.sync();
        }
    }
    grid.sync();
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void MatrixPointwise(
    cooperative_groups::thread_block &block,
    cooperative_groups::grid_group &grid,
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
    uint64_t *SharkRestrict real,
    uint64_t *SharkRestrict imag,
    uint64_t *SharkRestrict derivativeReal,
    uint64_t *SharkRestrict derivativeImag,
    uint32_t length,
    bool realProductEnabled,
    bool imagProductEnabled,
    uint32_t dzdcProductMask);

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixCenterPhase(cooperative_groups::grid_group &grid,
                  cooperative_groups::thread_block &block,
                  DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                  uint64_t *SharkRestrict sharedData,
                  const SharkNTT::Plan &plan,
                  const SharkNTT::RootTables &roots,
                  const HpSharkFloat<SharkFloatParams> &zReal,
                  const HpSharkFloat<SharkFloatParams> &zImag,
                  const HpSharkFloat<SharkFloatParams> &dzdcReal,
                  const HpSharkFloat<SharkFloatParams> &dzdcImag,
                  const HpSharkReferenceIterationPlan &iterationPlan,
                  uint64_t *SharkRestrict inputReal,
                  uint64_t *SharkRestrict inputImag,
                  uint64_t *SharkRestrict inputDzdcReal,
                  uint64_t *SharkRestrict inputDzdcImag,
                  uint64_t *SharkRestrict outputReal,
                  uint64_t *SharkRestrict outputImag,
                  uint64_t *SharkRestrict outputDzdcReal,
                  uint64_t *SharkRestrict outputDzdcImag,
                  uint32_t F,
                  uint32_t P,
                  uint32_t previousF,
                  uint32_t previousBits,
                  uint32_t ignoredPrecisionBits,
                  bool canonicalInput,
                  bool realProductEnabled,
                  bool imagProductEnabled,
                  uint32_t dzdcProductMask,
                  bool initializeCarry,
                  HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict carryDescriptors,
                  uint32_t carryCount,
                  uint32_t carryCapacity,
                  uint64_t *SharkRestrict carryPrefixShared,
                  const uint64_t *SharkRestrict rootCache,
                  bool diagonalCacheEnabled)
{
    if (initializeCarry) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, carryCount, carryCapacity, carryDescriptors, carryPrefixShared);
    }

    const uint32_t rowCount = P;
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    const uint32_t rowsPerTile = MatrixRowsPerTile<Mode>(F);
    const uint32_t rowPitch = F + 8u;
    uint64_t *SharkRestrict sharedReal = sharedData;
    uint64_t *SharkRestrict sharedImag = sharedReal + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcReal = sharedImag + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcImag = sharedDzdcReal + rowsPerTile * rowPitch;
    const uint32_t blockRows = rowsPerTile;
    const uint32_t gridRows = static_cast<uint32_t>(gridDim.x) * blockRows;
    const uint32_t firstRow = blockIdx.x * blockRows;

    const uint32_t stageCount = CountTrailingZeros(F);
    const uint32_t activeStage = CountTrailingZeros(activeN);
    const uint32_t diagonalSpanStage = previousBits + stageCount;
    if (F >= 64u && stageCount > 5u) {
        for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
            const uint32_t activeRows = min(rowsPerTile, rowCount - rowBase);
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            if (canonicalInput) {
                for (uint32_t localRow = 0u; localRow < activeRows; ++localRow) {
                    const uint32_t row = rowBase + localRow;
                    uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
                    uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        const uint32_t inputIndex = row * F + i;
                        rowReal[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &zReal,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.ZRealCoefficientShift,
                                                           iterationPlan.ZRealResidualBitShift,
                                                           zReal.GetNegative());
                        rowImag[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &zImag,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.ZImagCoefficientShift,
                                                           iterationPlan.ZImagResidualBitShift,
                                                           zImag.GetNegative());
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            rowDzdcReal[i] =
                                PackMatrixCoefficient(grid,
                                                      block,
                                                      debugCombo,
                                                      &dzdcReal,
                                                      plan,
                                                      roots.InputScaleR,
                                                      inputIndex,
                                                      ignoredPrecisionBits,
                                                      iterationPlan.DzdcRealCoefficientShift,
                                                      iterationPlan.DzdcRealResidualBitShift,
                                                      dzdcReal.GetNegative());
                            rowDzdcImag[i] =
                                PackMatrixCoefficient(grid,
                                                      block,
                                                      debugCombo,
                                                      &dzdcImag,
                                                      plan,
                                                      roots.InputScaleR,
                                                      inputIndex,
                                                      ignoredPrecisionBits,
                                                      iterationPlan.DzdcImagCoefficientShift,
                                                      iterationPlan.DzdcImagResidualBitShift,
                                                      dzdcImag.GetNegative());
                        }
                    }
                }
                block.sync();
            } else {
                for (uint32_t localRow = 0u; localRow < activeRows; ++localRow) {
                    const uint32_t row = rowBase + localRow;
                    uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
                    uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                    uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                    const uint32_t inputBase = row * F;
                    cg::memcpy_async(block,
                                     rowReal,
                                     inputReal + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    cg::memcpy_async(block,
                                     rowImag,
                                     inputImag + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        cg::memcpy_async(block,
                                         rowDzdcReal,
                                         inputDzdcReal + inputBase,
                                         cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                        cg::memcpy_async(block,
                                         rowDzdcImag,
                                         inputDzdcImag + inputBase,
                                         cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    }
                }
                cg::wait(block);
            }
            MatrixForwardSharedStages<SharkFloatParams, Mode>(
                grid,
                block,
                debugCombo,
                sharedReal,
                sharedImag,
                sharedDzdcReal,
                sharedDzdcImag,
                activeRows,
                rowPitch,
                F,
                stageCount,
                5u,
                rootCache + MatrixRootCacheForwardLocalOffset,
                roots);
            {
                ProcessReferenceWarpLocalCenter<SharkFloatParams, Mode>(
                    grid,
                    block,
                    debugCombo,
                    sharedReal,
                    sharedImag,
                    sharedDzdcReal,
                    sharedDzdcImag,
                    rootCache + MatrixRootCacheForwardLocalOffset,
                    rootCache + MatrixRootCacheInverseLocalOffset,
                    activeRows,
                    F,
                    rowPitch,
                    realProductEnabled,
                    imagProductEnabled,
                    dzdcProductMask);
                block.sync();
                MatrixInverseSharedStages<SharkFloatParams, Mode>(
                    grid,
                    block,
                    debugCombo,
                    sharedReal,
                    sharedImag,
                    sharedDzdcReal,
                    sharedDzdcImag,
                    activeRows,
                    rowPitch,
                    F,
                    stageCount,
                    6u,
                    rootCache + MatrixRootCacheInverseLocalOffset,
                    roots);
            }
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t i = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                const uint32_t outputIndex = P > 1u ? i * P + row : i;
                uint64_t realValue = sharedReal[localRow * rowPitch + i];
                uint64_t imagValue = sharedImag[localRow * rowPitch + i];
                uint64_t twiddle = 0ull;
                if (P > 1u) {
                    if (diagonalCacheEnabled) {
                        twiddle = sharedData[MatrixDiagonalCacheInverseOffsetWords<Mode>() + linear];
                    } else {
                        const uint32_t previousQ = row % previousF;
                        const uint32_t previousK = MatrixReverseBits(previousQ, previousBits);
                        twiddle = MatrixDiagonalTwiddle(grid,
                                                        block,
                                                        debugCombo,
                                                        rootCache,
                                                        activeStage,
                                                        diagonalSpanStage,
                                                        static_cast<uint64_t>(previousK) * i,
                                                        true);
                    }
                    realValue = NTT::MontgomeryMul(grid, block, debugCombo, realValue, twiddle);
                    imagValue = NTT::MontgomeryMul(grid, block, debugCombo, imagValue, twiddle);
                }
                outputReal[outputIndex] = realValue;
                outputImag[outputIndex] = imagValue;
                if constexpr (Mode == NTT::Multiway::FourWay) {
                    uint64_t derivativeRealValue = sharedDzdcReal[localRow * rowPitch + i];
                    uint64_t derivativeImagValue = sharedDzdcImag[localRow * rowPitch + i];
                    if (P > 1u) {
                        derivativeRealValue =
                            NTT::MontgomeryMul(grid, block, debugCombo, derivativeRealValue, twiddle);
                        derivativeImagValue =
                            NTT::MontgomeryMul(grid, block, debugCombo, derivativeImagValue, twiddle);
                    }
                    outputDzdcReal[outputIndex] = derivativeRealValue;
                    outputDzdcImag[outputIndex] = derivativeImagValue;
                }
            }
            block.sync();
        }
        grid.sync();
        return;
    }

    for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
        for (uint32_t localRow = 0u; localRow < rowsPerTile; ++localRow) {
            const uint32_t row = rowBase + localRow;
            uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
            const bool active = row < rowCount;
            if (active) {
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                for (uint32_t i = rank; i < F; i += blockSize) {
                    const uint32_t inputIndex = row * F + i;
                    if (canonicalInput) {
                        rowReal[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &zReal,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.ZRealCoefficientShift,
                                                           iterationPlan.ZRealResidualBitShift,
                                                           zReal.GetNegative());
                        rowImag[i] = PackMatrixCoefficient(grid,
                                                           block,
                                                           debugCombo,
                                                           &zImag,
                                                           plan,
                                                           roots.InputScaleR,
                                                           inputIndex,
                                                           ignoredPrecisionBits,
                                                           iterationPlan.ZImagCoefficientShift,
                                                           iterationPlan.ZImagResidualBitShift,
                                                           zImag.GetNegative());
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            rowDzdcReal[i] =
                                PackMatrixCoefficient(grid,
                                                      block,
                                                      debugCombo,
                                                      &dzdcReal,
                                                      plan,
                                                      roots.InputScaleR,
                                                      inputIndex,
                                                      ignoredPrecisionBits,
                                                      iterationPlan.DzdcRealCoefficientShift,
                                                      iterationPlan.DzdcRealResidualBitShift,
                                                      dzdcReal.GetNegative());
                            rowDzdcImag[i] =
                                PackMatrixCoefficient(grid,
                                                      block,
                                                      debugCombo,
                                                      &dzdcImag,
                                                      plan,
                                                      roots.InputScaleR,
                                                      inputIndex,
                                                      ignoredPrecisionBits,
                                                      iterationPlan.DzdcImagCoefficientShift,
                                                      iterationPlan.DzdcImagResidualBitShift,
                                                      dzdcImag.GetNegative());
                        }
                    } else {
                        rowReal[i] = inputReal[inputIndex];
                        rowImag[i] = inputImag[inputIndex];
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            rowDzdcReal[i] = inputDzdcReal[inputIndex];
                            rowDzdcImag[i] = inputDzdcImag[inputIndex];
                        }
                    }
                }
            }
            block.sync();
            if (active) {
                MatrixForwardLocal<SharkFloatParams, Mode>(grid,
                                                           block,
                                                           debugCombo,
                                                           rowReal,
                                                           rowImag,
                                                           rowDzdcReal,
                                                           rowDzdcImag,
                                                           1u,
                                                           rowPitch,
                                                           F,
                                                           stageCount,
                                                           rootCache,
                                                           roots);
                MatrixPointwise<SharkFloatParams, Mode>(block,
                                                        grid,
                                                        debugCombo,
                                                        rowReal,
                                                        rowImag,
                                                        rowDzdcReal,
                                                        rowDzdcImag,
                                                        F,
                                                        realProductEnabled,
                                                        imagProductEnabled,
                                                        dzdcProductMask);
                MatrixInverseLocal<SharkFloatParams, Mode>(grid,
                                                           block,
                                                           debugCombo,
                                                           rowReal,
                                                           rowImag,
                                                           rowDzdcReal,
                                                           rowDzdcImag,
                                                           1u,
                                                           rowPitch,
                                                           F,
                                                           stageCount,
                                                           rootCache,
                                                           roots);
                const uint32_t Q = row;
                if (P == 1u) {
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        outputReal[i] = rowReal[i];
                        outputImag[i] = rowImag[i];
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            outputDzdcReal[i] = rowDzdcReal[i];
                            outputDzdcImag[i] = rowDzdcImag[i];
                        }
                    }
                } else {
                    const uint32_t previousQ = Q % previousF;
                    uint32_t previousK = 0u;
                    uint32_t remaining = previousQ;
                    for (uint32_t bit = 0u; bit < previousBits; ++bit) {
                        previousK = (previousK << 1u) | (remaining & 1u);
                        remaining >>= 1u;
                    }
                    MatrixApplyDiagonal<SharkFloatParams, Mode>(grid,
                                                                block,
                                                                debugCombo,
                                                                rootCache,
                                                                activeN,
                                                                rowReal,
                                                                rowImag,
                                                                rowDzdcReal,
                                                                rowDzdcImag,
                                                                F,
                                                                previousF * F,
                                                                previousK,
                                                                CountTrailingZeros(F),
                                                                1u,
                                                                0u,
                                                                false,
                                                                true,
                                                                roots);
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        const uint32_t outputIndex = i * P + Q;
                        outputReal[outputIndex] = rowReal[i];
                        outputImag[outputIndex] = rowImag[i];
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            outputDzdcReal[outputIndex] = rowDzdcReal[i];
                            outputDzdcImag[outputIndex] = rowDzdcImag[i];
                        }
                    }
                }
            }
            block.sync();
        }
    }
    grid.sync();
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixInversePhase(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict sharedData,
                   const SharkNTT::RootTables &roots,
                   uint64_t *SharkRestrict inputReal,
                   uint64_t *SharkRestrict inputImag,
                   uint64_t *SharkRestrict inputDzdcReal,
                   uint64_t *SharkRestrict inputDzdcImag,
                   uint64_t *SharkRestrict outputReal,
                   uint64_t *SharkRestrict outputImag,
                   uint64_t *SharkRestrict outputDzdcReal,
                   uint64_t *SharkRestrict outputDzdcImag,
                   uint32_t F,
                   uint32_t P,
                   uint32_t S,
                   uint32_t previousF,
                   uint32_t previousBits,
                   bool finalPhase,
                   uint32_t realCoefficientCount,
                   HpSharkReferencePackedCarryPrefixDescriptor *SharkRestrict carryDescriptors,
                   uint32_t carryCount,
                   uint32_t carryCapacity,
                   uint64_t *SharkRestrict carryPrefixShared,
                   uint32_t activeN,
                   const uint64_t *SharkRestrict rootCache)
{
    // Each final output has one writer. That same lane removes the folded
    // tail before the normal inverse publication barrier and signed lift.
    const auto unfoldOrigin = [&](uint32_t index) {
        if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Cyclic) {
            if (realCoefficientCount > activeN && index == 0u) {
                outputReal[0] = SubPSerial(outputReal[0], outputReal[activeN]);
                outputImag[0] = SubPSerial(outputImag[0], outputImag[activeN]);
                if constexpr (Mode == NTT::Multiway::FourWay) {
                    outputDzdcReal[0] = SubPSerial(outputDzdcReal[0], outputDzdcReal[activeN]);
                    outputDzdcImag[0] = SubPSerial(outputDzdcImag[0], outputDzdcImag[activeN]);
                }
            }
        }
    };
    if (finalPhase) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, carryCount, carryCapacity, carryDescriptors, carryPrefixShared);
    }

    const uint32_t rowCount = P * S;
    const uint32_t rowsPerTile = MatrixRowsPerTile<Mode>(F);
    const uint32_t rowPitch = F + 8u;
    uint64_t *SharkRestrict sharedReal = sharedData;
    uint64_t *SharkRestrict sharedImag = sharedReal + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcReal = sharedImag + rowsPerTile * rowPitch;
    uint64_t *SharkRestrict sharedDzdcImag = sharedDzdcReal + rowsPerTile * rowPitch;
    const uint32_t blockRows = rowsPerTile;
    const uint32_t gridRows = static_cast<uint32_t>(gridDim.x) * blockRows;
    const uint32_t firstRow = blockIdx.x * blockRows;

    const uint32_t stageCount = CountTrailingZeros(F);
    const uint32_t activeStage = CountTrailingZeros(activeN);
    const uint32_t diagonalSpanStage = previousBits + stageCount + CountTrailingZeros(S);
    if (F >= 64u && stageCount > 5u) {
        for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
            const uint32_t activeRows = min(rowsPerTile, rowCount - rowBase);
            const uint32_t rank = block.thread_index().x;
            const uint32_t blockSize = block.size();
            for (uint32_t localRow = 0u; localRow < activeRows; ++localRow) {
                const uint32_t row = rowBase + localRow;
                uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
                uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
                uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
                const uint32_t inputBase = row * F;
                cg::memcpy_async(block,
                                 rowReal,
                                 inputReal + inputBase,
                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                cg::memcpy_async(block,
                                 rowImag,
                                 inputImag + inputBase,
                                 cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                if constexpr (Mode == NTT::Multiway::FourWay) {
                    cg::memcpy_async(block,
                                     rowDzdcReal,
                                     inputDzdcReal + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                    cg::memcpy_async(block,
                                     rowDzdcImag,
                                     inputDzdcImag + inputBase,
                                     cuda::aligned_size_t<8>(F * sizeof(uint64_t)));
                }
            }
            cg::wait(block);
            MatrixInverseLocal<SharkFloatParams, Mode>(grid,
                                                       block,
                                                       debugCombo,
                                                       sharedReal,
                                                       sharedImag,
                                                       sharedDzdcReal,
                                                       sharedDzdcImag,
                                                       activeRows,
                                                       rowPitch,
                                                       F,
                                                       stageCount,
                                                       rootCache,
                                                       roots);
            for (uint32_t linear = rank; linear < activeRows * F; linear += blockSize) {
                const bool interleaveRows = activeRows == 2u;
                const uint32_t localRow = interleaveRows ? (linear & 1u) : 0u;
                const uint32_t i = interleaveRows ? (linear >> 1u) : linear;
                const uint32_t row = rowBase + localRow;
                const uint32_t J = row / P;
                const uint32_t Q = row - J * P;
                uint64_t realValue = sharedReal[localRow * rowPitch + i];
                uint64_t imagValue = sharedImag[localRow * rowPitch + i];
                uint64_t derivativeRealValue = 0ull;
                uint64_t derivativeImagValue = 0ull;
                if constexpr (Mode == NTT::Multiway::FourWay) {
                    derivativeRealValue = sharedDzdcReal[localRow * rowPitch + i];
                    derivativeImagValue = sharedDzdcImag[localRow * rowPitch + i];
                }
                if (!finalPhase) {
                    const uint32_t previousK = MatrixReverseBits(Q % previousF, previousBits);
                    const uint64_t coordinate = static_cast<uint64_t>(i) * S + J;
                    const uint64_t twiddle =
                        MatrixDiagonalTwiddle(grid,
                                              block,
                                              debugCombo,
                                              rootCache,
                                              activeStage,
                                              diagonalSpanStage,
                                              static_cast<uint64_t>(previousK) * coordinate,
                                              true);
                    realValue = NTT::MontgomeryMul(grid, block, debugCombo, realValue, twiddle);
                    imagValue = NTT::MontgomeryMul(grid, block, debugCombo, imagValue, twiddle);
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        derivativeRealValue =
                            NTT::MontgomeryMul(grid, block, debugCombo, derivativeRealValue, twiddle);
                        derivativeImagValue =
                            NTT::MontgomeryMul(grid, block, debugCombo, derivativeImagValue, twiddle);
                    }
                }
                if (finalPhase) {
                    outputReal[i * S + J] = realValue;
                    outputImag[i * S + J] = imagValue;
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        outputDzdcReal[i * S + J] = derivativeRealValue;
                        outputDzdcImag[i * S + J] = derivativeImagValue;
                    }
                    unfoldOrigin(i * S + J);
                } else {
                    const uint32_t newJ = i * S + J;
                    outputReal[newJ * P + Q] = realValue;
                    outputImag[newJ * P + Q] = imagValue;
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        outputDzdcReal[newJ * P + Q] = derivativeRealValue;
                        outputDzdcImag[newJ * P + Q] = derivativeImagValue;
                    }
                }
            }
            block.sync();
        }
        grid.sync();
        return;
    }

    for (uint32_t rowBase = firstRow; rowBase < rowCount; rowBase += gridRows) {
        for (uint32_t localRow = 0u; localRow < rowsPerTile; ++localRow) {
            const uint32_t row = rowBase + localRow;
            uint64_t *SharkRestrict rowReal = sharedReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowImag = sharedImag + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcReal = sharedDzdcReal + localRow * rowPitch;
            uint64_t *SharkRestrict rowDzdcImag = sharedDzdcImag + localRow * rowPitch;
            const bool active = row < rowCount;
            if (active) {
                const uint32_t J = row / P;
                const uint32_t Q = row - J * P;
                const uint32_t rank = block.thread_index().x;
                const uint32_t blockSize = block.size();
                const uint32_t inputBase = (J * P + Q) * F;
                for (uint32_t q = rank; q < F; q += blockSize) {
                    rowReal[q] = inputReal[inputBase + q];
                    rowImag[q] = inputImag[inputBase + q];
                    if constexpr (Mode == NTT::Multiway::FourWay) {
                        rowDzdcReal[q] = inputDzdcReal[inputBase + q];
                        rowDzdcImag[q] = inputDzdcImag[inputBase + q];
                    }
                }
            }
            block.sync();
            if (active) {
                MatrixInverseLocal<SharkFloatParams, Mode>(grid,
                                                           block,
                                                           debugCombo,
                                                           rowReal,
                                                           rowImag,
                                                           rowDzdcReal,
                                                           rowDzdcImag,
                                                           1u,
                                                           rowPitch,
                                                           F,
                                                           stageCount,
                                                           rootCache,
                                                           roots);
                const uint32_t J = row / P;
                const uint32_t Q = row - J * P;
                if (finalPhase) {
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        outputReal[i * S + J] = rowReal[i];
                        outputImag[i * S + J] = rowImag[i];
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            outputDzdcReal[i * S + J] = rowDzdcReal[i];
                            outputDzdcImag[i * S + J] = rowDzdcImag[i];
                        }
                        unfoldOrigin(i * S + J);
                    }
                } else {
                    const uint32_t previousQ = Q % previousF;
                    uint32_t previousK = 0u;
                    uint32_t remaining = previousQ;
                    for (uint32_t bit = 0u; bit < previousBits; ++bit) {
                        previousK = (previousK << 1u) | (remaining & 1u);
                        remaining >>= 1u;
                    }
                    MatrixApplyDiagonal<SharkFloatParams, Mode>(grid,
                                                                block,
                                                                debugCombo,
                                                                rootCache,
                                                                activeN,
                                                                rowReal,
                                                                rowImag,
                                                                rowDzdcReal,
                                                                rowDzdcImag,
                                                                F,
                                                                previousF * F * S,
                                                                previousK,
                                                                0u,
                                                                S,
                                                                J,
                                                                false,
                                                                true,
                                                                roots);
                    const uint32_t rank = block.thread_index().x;
                    const uint32_t blockSize = block.size();
                    for (uint32_t i = rank; i < F; i += blockSize) {
                        const uint32_t newJ = i * S + J;
                        outputReal[newJ * P + Q] = rowReal[i];
                        outputImag[newJ * P + Q] = rowImag[i];
                        if constexpr (Mode == NTT::Multiway::FourWay) {
                            outputDzdcReal[newJ * P + Q] = rowDzdcReal[i];
                            outputDzdcImag[newJ * P + Q] = rowDzdcImag[i];
                        }
                    }
                }
            }
            block.sync();
        }
    }
    grid.sync();
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixReferenceNtt(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   uint64_t *SharkRestrict sharedData,
                   uint32_t sharedMemoryBytes,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint64_t *SharkRestrict carryPrefixShared,
                   const SharkNTT::Plan &plan,
                   const SharkNTT::RootTables &roots,
                   const HpSharkFloat<SharkFloatParams> &zReal,
                   const HpSharkFloat<SharkFloatParams> &zImag,
                   const HpSharkFloat<SharkFloatParams> &dzdcReal,
                   const HpSharkFloat<SharkFloatParams> &dzdcImag,
                   const HpSharkReferenceIterationPlan &iterationPlan,
                   HpSharkReferenceWorkspace<SharkFloatParams> &workspace,
                   uint64_t *SharkRestrict carryDescriptors)
{
    // Packing scales both operands by InputScaleR, with N * InputScaleR^2 / R == 1 (mod p).
    // The pointwise Montgomery product and unnormalized inverse therefore yield standard residues.
    // Final inverse stores must not apply Ninv again.
    const uint32_t activeN = static_cast<uint32_t>(plan.N);
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Cyclic) {
        if (iterationPlan.RealCoefficientCount > activeN && grid.thread_rank() == 0u) {
            // Products.singleton_tail. Both operands end at or before N/2.
            // Slot N is outside every transform tile but inside the original
            // allocation of at least 2N words. The forward barrier publishes it.
            const auto top = [&](const auto &value, uint32_t shift, uint32_t residual) {
                const int64_t start = static_cast<int64_t>(workspace.IgnoredPrecisionBits) +
                                      (static_cast<int64_t>(activeN / 2u) - shift) * 16ll - residual;
                const int64_t digit = ReadAlignedBits(value, workspace.IgnoredPrecisionBits, start, 16);
                return value.GetNegative() ? -digit : digit;
            };
            // Each magnitude is below 4*65536^2, including the derivative.
            const auto residue = [](int64_t term) {
                return term < 0 ? SharkNTT::MagicPrime - static_cast<uint64_t>(-term)
                                : static_cast<uint64_t>(term);
            };
            const int64_t x =
                top(zReal, iterationPlan.ZRealCoefficientShift, iterationPlan.ZRealResidualBitShift);
            const int64_t y =
                top(zImag, iterationPlan.ZImagCoefficientShift, iterationPlan.ZImagResidualBitShift);
            workspace.RealOutput[activeN] = residue(x * x - y * y);
            workspace.ImagOutput[activeN] = residue(2 * x * y);
            if constexpr (Mode == NTT::Multiway::FourWay) {
                const int64_t u = top(dzdcReal,
                                      iterationPlan.DzdcRealCoefficientShift,
                                      iterationPlan.DzdcRealResidualBitShift);
                const int64_t v = top(dzdcImag,
                                      iterationPlan.DzdcImagCoefficientShift,
                                      iterationPlan.DzdcImagResidualBitShift);
                workspace.DzdcRealOutput[activeN] = residue(2 * (x * u - y * v));
                workspace.DzdcImagOutput[activeN] = residue(2 * (x * v + y * u));
            }
        }
    }
    const uint32_t stages = static_cast<uint32_t>(plan.stages);
    const uint32_t bitsPerDimension = MatrixDimensionBitsPerDimension<Mode>(sharedMemoryBytes);
    const uint32_t dimensionCount = MatrixDimensionCount<Mode>(stages, bitsPerDimension);
    const bool realProductEnabled = (iterationPlan.Flags & HpSharkReferencePlanRealProduct) != 0u;
    const bool imagProductEnabled = (iterationPlan.Flags & HpSharkReferencePlanImagProduct) != 0u;
    uint32_t dzdcProductMask = iterationPlan.Flags & HpSharkReferencePlanDzdcProductMask;
    if constexpr (Mode == NTT::Multiway::FourWay && HpShark::OrbitExecution<SharkFloatParams>::Split) {
        if (realProductEnabled && imagProductEnabled &&
            dzdcProductMask == HpSharkReferencePlanDzdcProductMask)
            dzdcProductMask |= SplitCenterFlag;
    }
    const uint32_t rootCacheOffsetWords = MatrixRootCacheOffsetForSharedMemory<Mode>(sharedMemoryBytes);
    const uint64_t rootCacheTag =
        PrepareMatrixRootCache(block, sharedData, rootCacheOffsetWords, roots, iterationPlan.PlanSlot);
    // For 2^15, place the 256-point tile outside and the 128-point
    // tile in the center. The cached diagonals assume the canonical split.
    const bool retile =
        HpShark::OrbitExecution<SharkFloatParams>::Retile && stages == 15u && dimensionCount == 2u;
    const auto bitsAt = [&](uint32_t dimension) {
        return retile ? (dimension == 0u ? 8u : 7u)
                      : MatrixDimensionBits(stages, dimensionCount, dimension);
    };
    bool diagonalCacheEnabled;
    if (rootCacheTag == 0ull) {
        diagonalCacheEnabled = !retile && MatrixDiagonalCacheEligible<Mode>(
                                              sharedMemoryBytes, activeN, stages, dimensionCount);
        if (diagonalCacheEnabled) {
            PrepareMatrixDiagonalCache<Mode>(block, sharedData, activeN, stages, dimensionCount, roots);
        }
        block.sync();
        if (block.thread_index().x == 0u) {
            const uint64_t expectedTag = static_cast<uint64_t>(iterationPlan.PlanSlot) + 1ull;
            sharedData[rootCacheOffsetWords + MatrixRootCacheTagOffset] =
                expectedTag | (diagonalCacheEnabled ? MatrixRootCacheDiagonalEligibleBit : 0ull);
        }
        block.sync();
    } else {
        diagonalCacheEnabled = (rootCacheTag & MatrixRootCacheDiagonalEligibleBit) != 0ull;
    }
    const uint64_t *SharkRestrict const rootCache = sharedData + rootCacheOffsetWords;

    for (uint32_t dimension = 0u; dimension + 1u < dimensionCount; ++dimension) {
        const uint32_t bits = bitsAt(dimension);
        const uint32_t prefixBits = MatrixDimensionPrefixBits(stages, dimensionCount, dimension);
        const uint32_t F = 1u << bits;
        const uint32_t P = 1u << prefixBits;
        const uint32_t S = activeN / (P * F);
        const bool oddPhase = (dimension & 1u) != 0u;
        MatrixForwardPhase<SharkFloatParams, Mode>(
            grid,
            block,
            debugCombo,
            sharedData,
            plan,
            roots,
            zReal,
            zImag,
            dzdcReal,
            dzdcImag,
            iterationPlan,
            oddPhase ? workspace.RealOutput : workspace.ZReal,
            oddPhase ? workspace.ImagOutput : workspace.ZImag,
            oddPhase ? workspace.DzdcRealOutput : workspace.DzdcReal,
            oddPhase ? workspace.DzdcImagOutput : workspace.DzdcImag,
            oddPhase ? workspace.ZReal : workspace.RealOutput,
            oddPhase ? workspace.ZImag : workspace.ImagOutput,
            oddPhase ? workspace.DzdcReal : workspace.DzdcRealOutput,
            oddPhase ? workspace.DzdcImag : workspace.DzdcImagOutput,
            activeN,
            F,
            P,
            S,
            workspace.IgnoredPrecisionBits,
            dimension == 0u,
            rootCache,
            dimension == 0u && diagonalCacheEnabled);
    }

    const uint32_t centerDimension = dimensionCount - 1u;
    const uint32_t centerBits = bitsAt(centerDimension);
    const uint32_t centerF = 1u << centerBits;
    const uint32_t centerP = activeN / centerF;
    const uint32_t centerPreviousF = dimensionCount > 1u ? 1u << bitsAt(centerDimension - 1u) : 1u;
    const uint32_t centerPreviousBits = dimensionCount > 1u ? CountTrailingZeros(centerPreviousF) : 0u;
    const uint32_t centerPhase = dimensionCount - 1u;
    const bool centerInputOdd = (centerPhase & 1u) != 0u;
    const bool centerCanonical = dimensionCount == 1u;
    const bool initializeCarry = dimensionCount == 1u;
    MatrixCenterPhase<SharkFloatParams, Mode>(
        grid,
        block,
        debugCombo,
        sharedData,
        plan,
        roots,
        zReal,
        zImag,
        dzdcReal,
        dzdcImag,
        iterationPlan,
        centerCanonical ? nullptr : (centerInputOdd ? workspace.RealOutput : workspace.ZReal),
        centerCanonical ? nullptr : (centerInputOdd ? workspace.ImagOutput : workspace.ZImag),
        centerCanonical ? nullptr : (centerInputOdd ? workspace.DzdcRealOutput : workspace.DzdcReal),
        centerCanonical ? nullptr : (centerInputOdd ? workspace.DzdcImagOutput : workspace.DzdcImag),
        centerInputOdd ? workspace.ZReal : workspace.RealOutput,
        centerInputOdd ? workspace.ZImag : workspace.ImagOutput,
        centerInputOdd ? workspace.DzdcReal : workspace.DzdcRealOutput,
        centerInputOdd ? workspace.DzdcImag : workspace.DzdcImagOutput,
        centerF,
        centerP,
        centerPreviousF,
        centerPreviousBits,
        workspace.IgnoredPrecisionBits,
        centerCanonical,
        realProductEnabled,
        imagProductEnabled,
        dzdcProductMask,
        initializeCarry,
        reinterpret_cast<HpSharkReferencePackedCarryPrefixDescriptor *>(carryDescriptors),
        iterationPlan.LimbCount,
        workspace.ActiveMaxFusedLimbs,
        carryPrefixShared,
        rootCache,
        diagonalCacheEnabled);

    for (uint32_t dimension = dimensionCount - 1u; dimension-- > 0u;) {
        const uint32_t bits = bitsAt(dimension);
        const uint32_t prefixBits = MatrixDimensionPrefixBits(stages, dimensionCount, dimension);
        const uint32_t F = 1u << bits;
        const uint32_t P = 1u << prefixBits;
        const uint32_t S = activeN / (P * F);
        const uint32_t phaseIndex = 2u * dimensionCount - 2u - dimension;
        const bool inputOdd = (phaseIndex & 1u) != 0u;
        const bool finalPhase = dimension == 0u;
        const uint32_t previousF = dimension > 0u ? 1u << bitsAt(dimension - 1u) : 1u;
        const uint32_t previousBits = dimension > 0u ? CountTrailingZeros(previousF) : 0u;
        MatrixInversePhase<SharkFloatParams, Mode>(
            grid,
            block,
            debugCombo,
            sharedData,
            roots,
            inputOdd ? workspace.RealOutput : workspace.ZReal,
            inputOdd ? workspace.ImagOutput : workspace.ZImag,
            inputOdd ? workspace.DzdcRealOutput : workspace.DzdcReal,
            inputOdd ? workspace.DzdcImagOutput : workspace.DzdcImag,
            inputOdd ? workspace.ZReal : workspace.RealOutput,
            inputOdd ? workspace.ZImag : workspace.ImagOutput,
            inputOdd ? workspace.DzdcReal : workspace.DzdcRealOutput,
            inputOdd ? workspace.DzdcImag : workspace.DzdcImagOutput,
            F,
            P,
            S,
            previousF,
            previousBits,
            finalPhase,
            iterationPlan.RealCoefficientCount,
            reinterpret_cast<HpSharkReferencePackedCarryPrefixDescriptor *>(carryDescriptors),
            iterationPlan.LimbCount,
            workspace.ActiveMaxFusedLimbs,
            carryPrefixShared,
            activeN,
            rootCache);
    }
}

template <class SharkFloatParams, NTT::Multiway Mode>
static __device__ SharkForceInlineReleaseOnly void
MatrixPointwise(cooperative_groups::thread_block &block,
                cooperative_groups::grid_group &grid,
                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                uint64_t *SharkRestrict real,
                uint64_t *SharkRestrict imag,
                uint64_t *SharkRestrict derivativeReal,
                uint64_t *SharkRestrict derivativeImag,
                uint32_t length,
                bool realProductEnabled,
                bool imagProductEnabled,
                uint32_t dzdcProductMask)
{
    const uint32_t rank = block.thread_index().x;
    const uint32_t blockSize = block.size();
    for (uint32_t index = rank; index < length; index += blockSize) {
        if constexpr (Mode == NTT::Multiway::FourWay &&
                      HpShark::OrbitExecution<SharkFloatParams>::Split) {
            if ((dzdcProductMask & SplitCenterFlag) != 0u) {
                SplitCenter(grid,
                            block,
                            debugCombo,
                            real[index],
                            imag[index],
                            derivativeReal[index],
                            derivativeImag[index]);
                continue;
            }
        }
        const uint64_t x = real[index];
        const uint64_t y = imag[index];
        real[index] = realProductEnabled
                          ? NTT::MontgomeryMul(grid, block, debugCombo, NTT::AddP(x, y), NTT::SubP(x, y))
                          : 0ull;
        if (imagProductEnabled) {
            const uint64_t product = NTT::MontgomeryMul(grid, block, debugCombo, x, y);
            imag[index] = NTT::AddP(product, product);
        } else {
            imag[index] = 0ull;
        }
        if constexpr (Mode == NTT::Multiway::FourWay) {
            uint64_t dzdcReal = 0ull;
            uint64_t dzdcImag = 0ull;
            if (dzdcProductMask != 0u) {
                const uint64_t p1 =
                    (dzdcProductMask & HpSharkReferencePlanDzdcP1) != 0u
                        ? NTT::MontgomeryMul(grid, block, debugCombo, x, derivativeReal[index])
                        : 0ull;
                const uint64_t p2 =
                    (dzdcProductMask & HpSharkReferencePlanDzdcP2) != 0u
                        ? NTT::MontgomeryMul(grid, block, debugCombo, y, derivativeImag[index])
                        : 0ull;
                const uint64_t p3 =
                    (dzdcProductMask & HpSharkReferencePlanDzdcP3) != 0u
                        ? NTT::MontgomeryMul(grid,
                                             block,
                                             debugCombo,
                                             NTT::AddP(x, y),
                                             NTT::AddP(derivativeReal[index], derivativeImag[index]))
                        : 0ull;
                const uint64_t realDifference = NTT::SubP(p1, p2);
                const uint64_t imagDifference = NTT::SubP(NTT::SubP(p3, p1), p2);
                dzdcReal = NTT::AddP(realDifference, realDifference);
                dzdcImag = NTT::AddP(imagDifference, imagDifference);
            }
            derivativeReal[index] = dzdcReal;
            derivativeImag[index] = dzdcImag;
        }
    }
    block.sync();
}

// Carry.fused_high determines the length without rewriting the signed
// stream. A negative stream with an all-zero payload has a virtual high 1.
struct MagnitudeView {
    const uint32_t *Digits;
    uint32_t Length;
    uint32_t Pivot;
    uint32_t Height;
    bool Negative;

    __device__ uint32_t
    Load(int index) const
    {
        const uint32_t i = static_cast<uint32_t>(index);
        if (i >= Height)
            return 0u;
        if (i == Length)
            return 1u;
        const uint32_t x = Digits[i];
        if (!Negative)
            return x;
        return i < Pivot ? 0u : (i == Pivot ? 0u - x : ~x);
    }

    // Arithmetic shift gives floor(shift / 32) even when normalizing left.
    // Out-of-range indices read zero on either end of the magnitude.
    __device__ uint32_t
    Normalized(int digit, int shift) const
    {
        const int index = digit + (shift >> 5);
        const uint32_t bits = static_cast<uint32_t>(shift) & 31u;
        const uint32_t low = Load(index);
        return bits == 0u ? low : (low >> bits) | (Load(index + 1) << (32u - bits));
    }
};

template <class SharkFloatParams>
static __device__ void
NormalizeSummary(cooperative_groups::grid_group &grid,
                 cooperative_groups::thread_block &block,
                 const uint32_t *digits,
                 const uint32_t *control,
                 const HpSharkDigitSummary &summary,
                 int32_t exponent,
                 HpSharkFloat<SharkFloatParams> &output)
{
    constexpr int digitCount = SharkFloatParams::GlobalNumUint32;
    constexpr int desiredBit = 32 * digitCount - 1;
    const uint32_t length = control[FinalizationDigitLengthControl];
    const uint32_t pivot = min(length, summary.Low);
    const bool negative = control[FinalizationNegativeControl] != 0u;
    const uint32_t height = negative ? max(pivot + 1u, summary.HighNotOnes) : summary.High;
    const MagnitudeView view{digits, length, pivot, height, negative};
    const int shift =
        height == 0u ? 0
                     : static_cast<int>(height * 32u) - 1 - __clz(view.Load(height - 1u)) - desiredBit;
    if (IsLeader(block)) {
        constexpr int32_t zeroExponent = -100'000'000;
        output.Exponent = height ? exponent + shift : zeroExponent;
        output.SetNegative(negative);
    }
    // IsZero and ToNormalizedHDRFloat read exactly these leading words.
    // A single writer owns both so it can safely plan the next iteration
    // while peers are still writing the suffix.
    static_assert(digitCount >= 2);
    if (IsLeader(block)) {
        output.Digits[digitCount - 1] = view.Normalized(digitCount - 1, shift);
        output.Digits[digitCount - 2] = view.Normalized(digitCount - 2, shift);
    }
    for (uint32_t i = GridThreadRank(block); i < digitCount - 2; i += grid.size())
        output.Digits[i] = view.Normalized(i, shift);
}

template <class SharkFloatParams>
static __device__ __noinline__ void
FinalizeMatrixSummaries(const HpSharkIterationSlot<SharkFloatParams> &slot,
                        cooperative_groups::grid_group &grid,
                        cooperative_groups::thread_block &block,
                        HpSharkReferenceResults<SharkFloatParams> *combo)
{
    const auto &workspace = *combo->Workspace;
    const auto &plan = slot.Plan;
    const auto &carry = slot.Carry;
    const uint32_t offset =
        (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkReferencePackedCarryPrefixDescriptor) +
         sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    // Matrix spectra are dead after the inverse pass. Their arenas now
    // hold the signed digits followed by the terminal carry controls.
    const auto normalize = [&](const uint64_t *arena,
                               const HpSharkDigitSummary &summary,
                               int32_t exponent,
                               HpSharkFloat<SharkFloatParams> &output) {
        NormalizeSummary(
            grid,
            block,
            reinterpret_cast<const uint32_t *>(arena + offset),
            reinterpret_cast<const uint32_t *>(arena + offset + workspace.ActiveMaxFusedLimbs),
            summary,
            exponent,
            output);
    };
    normalize(workspace.ZReal, carry.Real, plan.RealExponent, combo->ZReal);
    normalize(workspace.ZImag, carry.Imag, plan.ImagExponent, combo->ZImag);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        normalize(workspace.DzdcReal, carry.DzdcReal, plan.DzdcRealExponent, combo->DzdcReal);
        normalize(workspace.DzdcImag, carry.DzdcImag, plan.DzdcImagExponent, combo->DzdcImag);
    }
}

template <class SharkFloatParams>
static __device__ __noinline__ void
ExecuteReferenceMatrixIteration(HpSharkIterationSlot<SharkFloatParams> &slot,
                                cooperative_groups::grid_group &grid,
                                cooperative_groups::thread_block &block,
                                uint64_t *SharkRestrict sharedData,
                                uint32_t sharedMemoryBytes,
                                DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                                DebugState<SharkFloatParams> *SharkRestrict debugStates,
                                uint64_t *SharkRestrict carryPrefixShared,
                                HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo,
                                const SharkNTT::Plan &plan,
                                SharkNTT::RootTables &roots)
{
    auto &workspace = *combo->Workspace;
    HpSharkCarrySummaries *summaries = nullptr;
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Fuse)
        summaries = &slot.Carry;
    const auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;

    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        MatrixReferenceNtt<SharkFloatParams, NTT::Multiway::FourWay>(
            grid,
            block,
            sharedData,
            sharedMemoryBytes,
            debugCombo,
            carryPrefixShared,
            plan,
            roots,
            zReal,
            zImag,
            combo->DzdcReal,
            combo->DzdcImag,
            iterationPlan,
            workspace,
            reinterpret_cast<uint64_t *>(workspace.CarryPrefixDescriptors));
        const auto &cReal = combo->CReal;
        const auto &cImag = combo->CImag;
        const uint32_t flags = iterationPlan.Flags;
        const uint32_t carryPrefixCapacity = workspace.ActiveMaxFusedLimbs;
        const uint32_t carryPrefixDescriptorWords =
            (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkReferencePackedCarryPrefixDescriptor) +
             sizeof(uint64_t) - 1u) /
            sizeof(uint64_t);
        uint32_t *SharkRestrict tempRealDigits =
            reinterpret_cast<uint32_t *>(workspace.ZReal + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempRealControl = reinterpret_cast<uint32_t *>(
            workspace.ZReal + carryPrefixDescriptorWords + carryPrefixCapacity);
        uint32_t *SharkRestrict tempImagDigits =
            reinterpret_cast<uint32_t *>(workspace.ZImag + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempImagControl = reinterpret_cast<uint32_t *>(
            workspace.ZImag + carryPrefixDescriptorWords + carryPrefixCapacity);
        uint32_t *SharkRestrict tempDzdcRealDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcReal + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempDzdcRealControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcReal + carryPrefixDescriptorWords + carryPrefixCapacity);
        uint32_t *SharkRestrict tempDzdcImagDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcImag + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempDzdcImagControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcImag + carryPrefixDescriptorWords + carryPrefixCapacity);
        PrefixAlignedB16CarryTransformsFourWay<SharkFloatParams,
                                               AlignedUnpackMode::StandardResidue,
                                               false>(
            summaries,
            grid,
            block,
            debugCombo,
            iterationPlan.LimbCount,
            carryPrefixCapacity,
            plan,
            roots,
            workspace.RealOutput,
            iterationPlan.RealCoefficientCount,
            iterationPlan.RealProductBitOffset,
            (flags & HpSharkReferencePlanRealLinear) != 0u ? &cReal : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.RealLinearBitOffset,
            nullptr,
            tempRealDigits,
            tempRealControl,
            workspace.ImagOutput,
            iterationPlan.ImagCoefficientCount,
            iterationPlan.ImagProductBitOffset,
            (flags & HpSharkReferencePlanImagLinear) != 0u ? &cImag : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.ImagLinearBitOffset,
            nullptr,
            tempImagDigits,
            tempImagControl,
            workspace.DzdcRealOutput,
            iterationPlan.DzdcRealCoefficientCount,
            iterationPlan.DzdcRealProductBitOffset,
            (flags & HpSharkReferencePlanDzdcOne) != 0u ? &combo->One : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.DzdcRealLinearBitOffset,
            nullptr,
            tempDzdcRealDigits,
            tempDzdcRealControl,
            workspace.DzdcImagOutput,
            iterationPlan.DzdcImagCoefficientCount,
            iterationPlan.DzdcImagProductBitOffset,
            nullptr,
            workspace.IgnoredPrecisionBits,
            0u,
            nullptr,
            tempDzdcImagDigits,
            tempDzdcImagControl,
            workspace.CarryPrefixDescriptors,
            carryPrefixShared);
    } else {
        MatrixReferenceNtt<SharkFloatParams, NTT::Multiway::TwoWay>(
            grid,
            block,
            sharedData,
            sharedMemoryBytes,
            debugCombo,
            carryPrefixShared,
            plan,
            roots,
            zReal,
            zImag,
            zReal,
            zImag,
            iterationPlan,
            workspace,
            reinterpret_cast<uint64_t *>(workspace.CarryPrefixDescriptors));
        const auto &cReal = combo->CReal;
        const auto &cImag = combo->CImag;
        const uint32_t flags = iterationPlan.Flags;
        const uint32_t carryPrefixCapacity = workspace.ActiveMaxFusedLimbs;
        const uint32_t carryPrefixDescriptorWords =
            (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkReferencePackedCarryPrefixDescriptor) +
             sizeof(uint64_t) - 1u) /
            sizeof(uint64_t);
        uint32_t *SharkRestrict tempRealDigits =
            reinterpret_cast<uint32_t *>(workspace.ZReal + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempRealControl = reinterpret_cast<uint32_t *>(
            workspace.ZReal + carryPrefixDescriptorWords + carryPrefixCapacity);
        uint32_t *SharkRestrict tempImagDigits =
            reinterpret_cast<uint32_t *>(workspace.ZImag + carryPrefixDescriptorWords);
        uint32_t *SharkRestrict tempImagControl = reinterpret_cast<uint32_t *>(
            workspace.ZImag + carryPrefixDescriptorWords + carryPrefixCapacity);
        PrefixAlignedB16CarryTransformsTwoWay<SharkFloatParams,
                                              AlignedUnpackMode::StandardResidue,
                                              false>(
            summaries,
            grid,
            block,
            debugCombo,
            iterationPlan.LimbCount,
            carryPrefixCapacity,
            plan,
            roots,
            workspace.RealOutput,
            iterationPlan.RealCoefficientCount,
            iterationPlan.RealProductBitOffset,
            (flags & HpSharkReferencePlanRealLinear) != 0u ? &cReal : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.RealLinearBitOffset,
            nullptr,
            tempRealDigits,
            tempRealControl,
            workspace.ImagOutput,
            iterationPlan.ImagCoefficientCount,
            iterationPlan.ImagProductBitOffset,
            (flags & HpSharkReferencePlanImagLinear) != 0u ? &cImag : nullptr,
            workspace.IgnoredPrecisionBits,
            iterationPlan.ImagLinearBitOffset,
            nullptr,
            tempImagDigits,
            tempImagControl,
            workspace.CarryPrefixDescriptors,
            carryPrefixShared);
    }

    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Fuse) {
        FinalizeMatrixSummaries(slot, grid, block, combo);
        return;
    }
    FinalizeSignedStream<SharkFloatParams>(grid,
                                           block,
                                           debugStates,
                                           carryPrefixShared,
                                           workspace.CarryPrefixDescriptors,
                                           workspace,
                                           iterationPlan.LimbCount,
                                           iterationPlan.RealExponent,
                                           iterationPlan.ImagExponent,
                                           iterationPlan.DzdcRealExponent,
                                           iterationPlan.DzdcImagExponent,
                                           true,
                                           combo);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag,
                                                        DebugStatePurpose::Result_AddDzdc1,
                                                        combo->DzdcReal,
                                                        DebugStatePurpose::Result_AddDzdc2,
                                                        combo->DzdcImag);
    } else {
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag);
    }
}

template <class SharkFloatParams>
__device__ void
BuildReferenceIterationPlan(const SharkNTT::Plan &basePlan,
                            HpSharkIterationSlot<SharkFloatParams> &slot,
                            HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo,
                            uint32_t blockSize)
{
    auto &workspace = *combo->Workspace;
    auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;
    const auto &cReal = combo->CReal;
    const auto &cImag = combo->CImag;
    const uint32_t ignoredPrecisionBits = workspace.IgnoredPrecisionBits;
    const uint32_t bitsPerCoefficient = static_cast<uint32_t>(basePlan.b);

    iterationPlan = {};
    // The plan barrier separates these writes from both the preceding
    // normalization and every atomic reduction of the new generation.
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Fuse) {
        slot.Carry.Real = {};
        slot.Carry.Imag = {};
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            slot.Carry.DzdcReal = {};
            slot.Carry.DzdcImag = {};
        }
    }

    int32_t stateCommonExponent = 0;
    const bool stateBothZero = ResolveAlignedValueExponent(&stateCommonExponent, zReal, zImag);
    const bool stateRealZero = IsZero(zReal);
    const bool stateImagZero = IsZero(zImag);
    const int64_t stateProductExponent64 = static_cast<int64_t>(stateCommonExponent) * 2ll +
                                           2ll * static_cast<int64_t>(ignoredPrecisionBits);
    MattsCudaAssert(stateProductExponent64 >= INT32_MIN && stateProductExponent64 <= INT32_MAX);
    const int32_t stateProductExponent = static_cast<int32_t>(stateProductExponent64);
    const FusedTerm realProductTerm = MakeAlignedProductTerm(stateBothZero, stateProductExponent);
    const FusedTerm imagProductTerm =
        MakeAlignedProductTerm(stateRealZero || stateImagZero, stateProductExponent);
    const FusedTerm realConstantTerm = MakeLinearTerm(cReal, ignoredPrecisionBits);
    const FusedTerm imagConstantTerm = MakeLinearTerm(cImag, ignoredPrecisionBits);
    int32_t realExponent = 0;
    int32_t imagExponent = 0;
    ResolveCommonExponent(&realExponent, realProductTerm, realConstantTerm);
    ResolveCommonExponent(&imagExponent, imagProductTerm, imagConstantTerm);

    int32_t derivativeCommonExponent = 0;
    bool derivativeBothZero = true;
    bool derivativeRealZero = true;
    bool derivativeImagZero = true;
    int32_t derivativeProductExponent = 0;
    FusedTerm dzdcP1Term = MakeAlignedProductTerm(true, 0);
    FusedTerm dzdcP2Term = MakeAlignedProductTerm(true, 0);
    FusedTerm dzdcP3Term = MakeAlignedProductTerm(true, 0);
    FusedTerm dzdcOneTerm = MakeLinearTerm(combo->One, ignoredPrecisionBits);
    int32_t dzdcRealExponent = 0;
    int32_t dzdcImagExponent = 0;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        derivativeBothZero =
            ResolveAlignedValueExponent(&derivativeCommonExponent, combo->DzdcReal, combo->DzdcImag);
        derivativeRealZero = IsZero(combo->DzdcReal);
        derivativeImagZero = IsZero(combo->DzdcImag);
        const int64_t derivativeProductExponent64 = static_cast<int64_t>(stateCommonExponent) +
                                                    static_cast<int64_t>(derivativeCommonExponent) +
                                                    2ll * static_cast<int64_t>(ignoredPrecisionBits);
        MattsCudaAssert(derivativeProductExponent64 >= INT32_MIN &&
                        derivativeProductExponent64 <= INT32_MAX);
        derivativeProductExponent = static_cast<int32_t>(derivativeProductExponent64);
        dzdcP1Term =
            MakeAlignedProductTerm(stateRealZero || derivativeRealZero, derivativeProductExponent);
        dzdcP2Term =
            MakeAlignedProductTerm(stateImagZero || derivativeImagZero, derivativeProductExponent);
        dzdcP3Term =
            MakeAlignedProductTerm(stateBothZero || derivativeBothZero, derivativeProductExponent);
        ResolveCommonExponent(&dzdcRealExponent, dzdcP1Term, dzdcP2Term, dzdcP3Term, dzdcOneTerm);
        ResolveCommonExponent(&dzdcImagExponent, dzdcP1Term, dzdcP2Term, dzdcP3Term);
    }

    const uint64_t stateRealShiftBits =
        stateRealZero ? 0ull : static_cast<uint64_t>(zReal.Exponent - stateCommonExponent);
    const uint64_t stateImagShiftBits =
        stateImagZero ? 0ull : static_cast<uint64_t>(zImag.Exponent - stateCommonExponent);
    const uint64_t stateRealCoefficientShift = stateRealShiftBits / bitsPerCoefficient;
    const uint64_t stateImagCoefficientShift = stateImagShiftBits / bitsPerCoefficient;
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
    const uint64_t stateMaxLastCoefficient = stateRealLastCoefficient > stateImagLastCoefficient
                                                 ? stateRealLastCoefficient
                                                 : stateImagLastCoefficient;
    const uint64_t realRequiredCoefficients =
        stateBothZero ? 0ull : 2ull * stateMaxLastCoefficient + 1ull;
    const uint64_t imagRequiredCoefficients =
        (stateRealZero || stateImagZero) ? 0ull
                                         : stateRealLastCoefficient + stateImagLastCoefficient + 1ull;
    uint64_t requiredCoefficients = realRequiredCoefficients > imagRequiredCoefficients
                                        ? realRequiredCoefficients
                                        : imagRequiredCoefficients;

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
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        derivativeRealShiftBits =
            derivativeRealZero
                ? 0ull
                : static_cast<uint64_t>(combo->DzdcReal.Exponent - derivativeCommonExponent);
        derivativeImagShiftBits =
            derivativeImagZero
                ? 0ull
                : static_cast<uint64_t>(combo->DzdcImag.Exponent - derivativeCommonExponent);
        derivativeRealCoefficientShift = derivativeRealShiftBits / bitsPerCoefficient;
        derivativeImagCoefficientShift = derivativeImagShiftBits / bitsPerCoefficient;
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
        derivativeMaxLastCoefficient = derivativeRealLastCoefficient > derivativeImagLastCoefficient
                                           ? derivativeRealLastCoefficient
                                           : derivativeImagLastCoefficient;
        derivativeP1RequiredCoefficients =
            dzdcP1Term.IsZero ? 0ull : stateRealLastCoefficient + derivativeRealLastCoefficient + 1ull;
        derivativeP2RequiredCoefficients =
            dzdcP2Term.IsZero ? 0ull : stateImagLastCoefficient + derivativeImagLastCoefficient + 1ull;
        derivativeP3RequiredCoefficients =
            dzdcP3Term.IsZero ? 0ull : stateMaxLastCoefficient + derivativeMaxLastCoefficient + 1ull;
        requiredCoefficients = requiredCoefficients > derivativeP1RequiredCoefficients
                                   ? requiredCoefficients
                                   : derivativeP1RequiredCoefficients;
        requiredCoefficients = requiredCoefficients > derivativeP2RequiredCoefficients
                                   ? requiredCoefficients
                                   : derivativeP2RequiredCoefficients;
        requiredCoefficients = requiredCoefficients > derivativeP3RequiredCoefficients
                                   ? requiredCoefficients
                                   : derivativeP3RequiredCoefficients;
    }

    uint32_t flags = 0u;
    if (!realProductTerm.IsZero)
        flags |= HpSharkReferencePlanRealProduct;
    if (!imagProductTerm.IsZero)
        flags |= HpSharkReferencePlanImagProduct;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        if (!dzdcP1Term.IsZero)
            flags |= HpSharkReferencePlanDzdcP1;
        if (!dzdcP2Term.IsZero)
            flags |= HpSharkReferencePlanDzdcP2;
        if (!dzdcP3Term.IsZero)
            flags |= HpSharkReferencePlanDzdcP3;
        if (!dzdcOneTerm.IsZero)
            flags |= HpSharkReferencePlanDzdcOne;
    }
    if (!realConstantTerm.IsZero)
        flags |= HpSharkReferencePlanRealLinear;
    if (!imagConstantTerm.IsZero)
        flags |= HpSharkReferencePlanImagLinear;
    iterationPlan.Flags = flags;
    iterationPlan.RealExponent = realExponent;
    iterationPlan.ImagExponent = imagExponent;
    iterationPlan.DzdcRealExponent = dzdcRealExponent;
    iterationPlan.DzdcImagExponent = dzdcImagExponent;
    iterationPlan.RealProductBitOffset =
        realProductTerm.IsZero ? 0ull : static_cast<uint64_t>(realProductTerm.Exponent - realExponent);
    iterationPlan.ImagProductBitOffset =
        imagProductTerm.IsZero ? 0ull : static_cast<uint64_t>(imagProductTerm.Exponent - imagExponent);
    iterationPlan.DzdcRealProductBitOffset =
        dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero
            ? 0ull
            : static_cast<uint64_t>(derivativeProductExponent - dzdcRealExponent);
    iterationPlan.DzdcImagProductBitOffset =
        dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero
            ? 0ull
            : static_cast<uint64_t>(derivativeProductExponent - dzdcImagExponent);
    iterationPlan.RealLinearBitOffset =
        realConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(realConstantTerm.Exponent - realExponent);
    iterationPlan.ImagLinearBitOffset =
        imagConstantTerm.IsZero ? 0ull : static_cast<uint64_t>(imagConstantTerm.Exponent - imagExponent);
    iterationPlan.DzdcRealLinearBitOffset =
        dzdcOneTerm.IsZero ? 0ull : static_cast<uint64_t>(dzdcOneTerm.Exponent - dzdcRealExponent);

    const bool hasLinearTerm = !realConstantTerm.IsZero || !imagConstantTerm.IsZero ||
                               (SharkFloatParams::EnableNewtonRaphson && !dzdcOneTerm.IsZero);
    if (requiredCoefficients == 0ull) {
        iterationPlan.Kind =
            static_cast<uint32_t>(hasLinearTerm ? HpSharkReferenceIterationKind::LinearOnly
                                                : HpSharkReferenceIterationKind::Zero);
        iterationPlan.LimbCount = hasLinearTerm ? SharkFloatParams::GlobalNumUint32 + 2u : 0u;
        return;
    }

    const uint64_t requiredN = CeilPowerOfTwo(requiredCoefficients);
    if (requiredN > workspace.ActiveMaxFusedN) {
        combo->PeriodicityStatus = PeriodicityResult::Unknown;
        return;
    }

    using Workspace = HpSharkReferenceWorkspace<SharkFloatParams>;
    const uint32_t activeN = requiredN < workspace.ActiveMinFusedN ? workspace.ActiveMinFusedN
                                                                   : static_cast<uint32_t>(requiredN);
    MattsCudaAssert(activeN >= workspace.ActiveMinFusedN);
    MattsCudaAssert(requiredCoefficients <= activeN);
    const uint32_t planSlot = CountTrailingZeros(activeN) - Workspace::MinFusedStages;
    if (planSlot >= Workspace::PlanCacheEntryCount ||
        (workspace.ValidPlanMask & (1u << planSlot)) == 0u) {
        combo->PeriodicityStatus = PeriodicityResult::Unknown;
        return;
    }
    const SharkNTT::Plan &plan = workspace.Plans[planSlot];
    MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);

    const uint64_t linearBits =
        static_cast<uint64_t>(SharkFloatParams::GlobalNumUint32) * 32ull - ignoredPrecisionBits;
    uint64_t outputBits =
        iterationPlan.RealProductBitOffset + realRequiredCoefficients * bitsPerCoefficient;
    const uint64_t realLinearBits = iterationPlan.RealLinearBitOffset +
                                    ((flags & HpSharkReferencePlanRealLinear) != 0u ? linearBits : 0ull);
    outputBits = outputBits > realLinearBits ? outputBits : realLinearBits;
    const uint64_t imagProductBits =
        iterationPlan.ImagProductBitOffset + imagRequiredCoefficients * bitsPerCoefficient;
    const uint64_t imagLinearBits = iterationPlan.ImagLinearBitOffset +
                                    ((flags & HpSharkReferencePlanImagLinear) != 0u ? linearBits : 0ull);
    outputBits = outputBits > imagProductBits ? outputBits : imagProductBits;
    outputBits = outputBits > imagLinearBits ? outputBits : imagLinearBits;

    uint64_t derivativeRequiredCoefficients = 0ull;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        derivativeRequiredCoefficients =
            derivativeP1RequiredCoefficients > derivativeP2RequiredCoefficients
                ? (derivativeP1RequiredCoefficients > derivativeP3RequiredCoefficients
                       ? derivativeP1RequiredCoefficients
                       : derivativeP3RequiredCoefficients)
                : (derivativeP2RequiredCoefficients > derivativeP3RequiredCoefficients
                       ? derivativeP2RequiredCoefficients
                       : derivativeP3RequiredCoefficients);
        const uint64_t dzdcRealProductBits =
            iterationPlan.DzdcRealProductBitOffset + derivativeRequiredCoefficients * bitsPerCoefficient;
        const uint64_t dzdcRealLinearBits =
            iterationPlan.DzdcRealLinearBitOffset +
            ((flags & HpSharkReferencePlanDzdcOne) != 0u ? linearBits : 0ull);
        outputBits = outputBits > dzdcRealProductBits ? outputBits : dzdcRealProductBits;
        outputBits = outputBits > dzdcRealLinearBits ? outputBits : dzdcRealLinearBits;
        const uint64_t dzdcImagProductBits =
            iterationPlan.DzdcImagProductBitOffset + derivativeRequiredCoefficients * bitsPerCoefficient;
        outputBits = outputBits > dzdcImagProductBits ? outputBits : dzdcImagProductBits;
    }

    const uint64_t limbCount64 = (outputBits + 31ull) / 32ull + 2ull;
    if (limbCount64 > workspace.ActiveMaxFusedLimbs ||
        !CarryPrefixLookbackTokensFit(static_cast<uint32_t>(limbCount64), blockSize)) {
        combo->PeriodicityStatus = PeriodicityResult::Unknown;
        return;
    }

    iterationPlan.Kind = static_cast<uint32_t>(HpSharkReferenceIterationKind::Ntt);
    iterationPlan.PlanSlot = planSlot;
    iterationPlan.ActiveN = activeN;
    // Wide.eligible bounds all four signed combinations. The stored plan
    // still supplies the correct stage roots and inverse scale. Only use
    // this path when it beats even the unshifted B16 support length.
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Wide) {
        if (basePlan.b == 20 && activeN > 1024u && activeN <= (1u << 19u) &&
            activeN < 4u * workspace.ActualPrecisionLimbs - 1u) {
            slot.Wide = plan;
            slot.Wide.b = 20;
            slot.Wide.L = basePlan.L;
            slot.Wide.ok = true;
        }
    }
    iterationPlan.LimbCount = static_cast<uint32_t>(limbCount64);
    iterationPlan.ZRealCoefficientShift = static_cast<uint32_t>(stateRealCoefficientShift);
    iterationPlan.ZImagCoefficientShift = static_cast<uint32_t>(stateImagCoefficientShift);
    iterationPlan.DzdcRealCoefficientShift = static_cast<uint32_t>(derivativeRealCoefficientShift);
    iterationPlan.DzdcImagCoefficientShift = static_cast<uint32_t>(derivativeImagCoefficientShift);
    iterationPlan.ZRealResidualBitShift = static_cast<uint32_t>(stateRealResidualBitShift);
    iterationPlan.ZImagResidualBitShift = static_cast<uint32_t>(stateImagResidualBitShift);
    iterationPlan.DzdcRealResidualBitShift = static_cast<uint32_t>(derivativeRealResidualBitShift);
    iterationPlan.DzdcImagResidualBitShift = static_cast<uint32_t>(derivativeImagResidualBitShift);
    MattsCudaAssert(realRequiredCoefficients <= activeN);
    MattsCudaAssert(imagRequiredCoefficients <= activeN);
    iterationPlan.RealCoefficientCount =
        realProductTerm.IsZero ? 0u : static_cast<uint32_t>(realRequiredCoefficients);
    iterationPlan.ImagCoefficientCount =
        imagProductTerm.IsZero ? 0u : static_cast<uint32_t>(imagRequiredCoefficients);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        MattsCudaAssert(derivativeRequiredCoefficients <= activeN);
        const uint32_t derivativeCoefficientCount =
            dzdcP1Term.IsZero && dzdcP2Term.IsZero && dzdcP3Term.IsZero
                ? 0u
                : static_cast<uint32_t>(derivativeRequiredCoefficients);
        iterationPlan.DzdcRealCoefficientCount = derivativeCoefficientCount;
        iterationPlan.DzdcImagCoefficientCount = derivativeCoefficientCount;
    }
    // Admit exactly one wrapped coefficient and retain the full linear
    // support for carry and normalization. Never shorten below the matrix
    // path or use a plan outside the prepared cache.
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Cyclic && !HpShark::DebugChecksums) {
        const uint32_t halfN = activeN / 2u;
        if (plan.b == 16 && halfN > 1024u && halfN >= workspace.ActiveMinFusedN && planSlot != 0u &&
            (workspace.ValidPlanMask & (1u << (planSlot - 1u))) != 0u &&
            requiredCoefficients == halfN + 1u && iterationPlan.RealCoefficientCount == halfN + 1u &&
            stateMaxLastCoefficient <= halfN / 2u && derivativeMaxLastCoefficient <= halfN / 2u) {
            iterationPlan.PlanSlot = planSlot - 1u;
            iterationPlan.ActiveN = halfN;
        }
    }
}

// The leader finishes all eligibility checks before publishing a plan.
// A rejected wide trial consumes no iteration. Only the selected wide
// specialization contains the trial and its B16 fallback.
template <class SharkFloatParams>
static __device__ SharkForceInlineReleaseOnly void
PrepareReferenceIteration(HpSharkIterationSlot<SharkFloatParams> &slot,
                          HpSharkReferenceResults<SharkFloatParams> *combo,
                          uint32_t blockSize)
{
    const auto &workspace = *combo->Workspace;
    const auto &base = workspace.Plans[0];
    if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Wide) {
        slot.Wide.ok = false;
        if (!HpShark::DebugChecksums && base.b == 16 && workspace.ActiveMinFusedN <= (1u << 19u)) {
            auto trial = base;
            trial.b = 20;
            trial.L = static_cast<int>((32u * workspace.ActualPrecisionLimbs + 19u) / 20u);
            BuildReferenceIterationPlan<SharkFloatParams>(trial, slot, combo, blockSize);
            if (slot.Wide.ok)
                return;
            combo->PeriodicityStatus = PeriodicityResult::Continue;
        }
    }
    BuildReferenceIterationPlan<SharkFloatParams>(base, slot, combo, blockSize);
}

template <class SharkFloatParams>
__device__ void
ExecuteReferenceIteration(HpSharkIterationSlot<SharkFloatParams> &slot,
                          cooperative_groups::grid_group &grid,
                          cooperative_groups::thread_block &block,
                          uint64_t *SharkRestrict sharedData,
                          uint32_t sharedMemoryBytes,
                          DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                          DebugState<SharkFloatParams> *SharkRestrict debugStates,
                          uint64_t *SharkRestrict carryPrefixShared,
                          HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo)
{
    auto &workspace = *combo->Workspace;
    const auto &iterationPlan = slot.Plan;
    const auto &zReal = combo->ZReal;
    const auto &zImag = combo->ZImag;
    const auto &cReal = combo->CReal;
    const auto &cImag = combo->CImag;
    const uint32_t flags = iterationPlan.Flags;
    const uint32_t dzdcProductMask = flags & HpSharkReferencePlanDzdcProductMask;
    const auto hasFlag = [flags](uint32_t flag) { return (flags & flag) != 0u; };
    const auto kind = static_cast<HpSharkReferenceIterationKind>(iterationPlan.Kind);

    if (kind == HpSharkReferenceIterationKind::Zero) {
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            SetZeroBatch(grid, block, &combo->ZReal, &combo->ZImag, &combo->DzdcReal, &combo->DzdcImag);
        } else {
            SetZeroBatch(grid, block, &combo->ZReal, &combo->ZImag);
        }
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                            grid,
                                                            block,
                                                            DebugStatePurpose::Result_Add1,
                                                            combo->ZReal,
                                                            DebugStatePurpose::Result_Add2,
                                                            combo->ZImag,
                                                            DebugStatePurpose::Result_AddDzdc1,
                                                            combo->DzdcReal,
                                                            DebugStatePurpose::Result_AddDzdc2,
                                                            combo->DzdcImag);
        } else {
            StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                            grid,
                                                            block,
                                                            DebugStatePurpose::Result_Add1,
                                                            combo->ZReal,
                                                            DebugStatePurpose::Result_Add2,
                                                            combo->ZImag);
        }
        return;
    }

    const uint32_t limbCount = iterationPlan.LimbCount;
    const uint32_t carryPrefixCapacity = workspace.ActiveMaxFusedLimbs;
    auto *SharkRestrict carryPrefixDescriptors = workspace.CarryPrefixDescriptors;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        carryPrefixDescriptors =
            reinterpret_cast<HpSharkReferencePackedCarryPrefixDescriptor *>(workspace.ZReal);
    }

    if (kind == HpSharkReferenceIterationKind::LinearOnly) {
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            GatherLinearToSignedLimbsBatch<SharkFloatParams>(
                grid,
                block,
                hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                workspace.IgnoredPrecisionBits,
                workspace.RealLimbs,
                hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                workspace.IgnoredPrecisionBits,
                workspace.ImagLimbs,
                hasFlag(HpSharkReferencePlanDzdcOne) ? &combo->One : nullptr,
                workspace.IgnoredPrecisionBits,
                workspace.DzdcRealLimbs,
                nullptr,
                workspace.IgnoredPrecisionBits,
                workspace.DzdcImagLimbs,
                limbCount);
        } else {
            GatherLinearToSignedLimbsBatch(grid,
                                           block,
                                           hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                                           workspace.IgnoredPrecisionBits,
                                           workspace.RealLimbs,
                                           hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                                           workspace.IgnoredPrecisionBits,
                                           workspace.ImagLimbs,
                                           limbCount);
        }
        FinalizeSignedStream<SharkFloatParams>(grid,
                                               block,
                                               debugStates,
                                               carryPrefixShared,
                                               carryPrefixDescriptors,
                                               workspace,
                                               limbCount,
                                               iterationPlan.RealExponent,
                                               iterationPlan.ImagExponent,
                                               iterationPlan.DzdcRealExponent,
                                               iterationPlan.DzdcImagExponent,
                                               false,
                                               combo);
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                            grid,
                                                            block,
                                                            DebugStatePurpose::Result_Add1,
                                                            combo->ZReal,
                                                            DebugStatePurpose::Result_Add2,
                                                            combo->ZImag,
                                                            DebugStatePurpose::Result_AddDzdc1,
                                                            combo->DzdcReal,
                                                            DebugStatePurpose::Result_AddDzdc2,
                                                            combo->DzdcImag);
        } else {
            StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                            grid,
                                                            block,
                                                            DebugStatePurpose::Result_Add1,
                                                            combo->ZReal,
                                                            DebugStatePurpose::Result_Add2,
                                                            combo->ZImag);
        }
        return;
    }

    MattsCudaAssert(kind == HpSharkReferenceIterationKind::Ntt);
    const uint32_t activeN = iterationPlan.ActiveN;
    MattsCudaAssert(iterationPlan.PlanSlot <
                    HpSharkReferenceWorkspace<SharkFloatParams>::PlanCacheEntryCount);
    const auto &plan = [&]() -> const SharkNTT::Plan & {
        if constexpr (HpShark::OrbitExecution<SharkFloatParams>::Wide) {
            if (slot.Wide.ok)
                return slot.Wide;
        }
        return workspace.Plans[iterationPlan.PlanSlot];
    }();
    SharkNTT::RootTables &roots = workspace.PlanRoots[iterationPlan.PlanSlot];
    MattsCudaAssert(static_cast<uint32_t>(plan.N) == activeN);
    MattsCudaAssert(static_cast<uint32_t>(roots.N) == activeN);

    if constexpr (!HpShark::DebugChecksums) {
        if (activeN > 1024u &&
            (plan.b == 16 || (HpShark::OrbitExecution<SharkFloatParams>::Wide && plan.b == 20))) {
            ExecuteReferenceMatrixIteration<SharkFloatParams>(slot,
                                                              grid,
                                                              block,
                                                              sharedData,
                                                              sharedMemoryBytes,
                                                              debugCombo,
                                                              debugStates,
                                                              carryPrefixShared,
                                                              combo,
                                                              plan,
                                                              roots);
            return;
        }
    }

    const uint32_t carryPrefixDescriptorWords =
        (workspace.ActiveMaxCarryPrefixParts * sizeof(HpSharkReferencePackedCarryPrefixDescriptor) +
         sizeof(uint64_t) - 1u) /
        sizeof(uint64_t);
    uint32_t *SharkRestrict tempRealDigits =
        reinterpret_cast<uint32_t *>(workspace.ZReal + carryPrefixDescriptorWords);
    uint32_t *SharkRestrict tempRealControl =
        reinterpret_cast<uint32_t *>(workspace.ZReal + carryPrefixDescriptorWords + carryPrefixCapacity);
    uint32_t *SharkRestrict tempImagDigits =
        reinterpret_cast<uint32_t *>(workspace.ZImag + carryPrefixDescriptorWords);
    uint32_t *SharkRestrict tempImagControl =
        reinterpret_cast<uint32_t *>(workspace.ZImag + carryPrefixDescriptorWords + carryPrefixCapacity);
    uint32_t *SharkRestrict tempDzdcRealDigits = nullptr;
    uint32_t *SharkRestrict tempDzdcRealControl = nullptr;
    uint32_t *SharkRestrict tempDzdcImagDigits = nullptr;
    uint32_t *SharkRestrict tempDzdcImagControl = nullptr;
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        tempDzdcRealDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcReal + carryPrefixDescriptorWords);
        tempDzdcRealControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcReal + carryPrefixDescriptorWords + carryPrefixCapacity);
        tempDzdcImagDigits =
            reinterpret_cast<uint32_t *>(workspace.DzdcImag + carryPrefixDescriptorWords);
        tempDzdcImagControl = reinterpret_cast<uint32_t *>(
            workspace.DzdcImag + carryPrefixDescriptorWords + carryPrefixCapacity);
    }

    const uint32_t stageCount = static_cast<uint32_t>(plan.stages);
    constexpr uint32_t tileStageCount = 10u;
    const uint32_t largeStageCount = stageCount > tileStageCount ? stageCount - tileStageCount : 0u;

    if constexpr (!HpShark::DebugChecksums) {
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            if (largeStageCount == 0u) {
                PackAlignedInputsBatch(grid,
                                       block,
                                       debugCombo,
                                       plan,
                                       roots.InputScaleR,
                                       &zReal,
                                       workspace.ZReal,
                                       workspace.IgnoredPrecisionBits,
                                       iterationPlan.ZRealCoefficientShift,
                                       iterationPlan.ZRealResidualBitShift,
                                       zReal.GetNegative(),
                                       &zImag,
                                       workspace.ZImag,
                                       workspace.IgnoredPrecisionBits,
                                       iterationPlan.ZImagCoefficientShift,
                                       iterationPlan.ZImagResidualBitShift,
                                       zImag.GetNegative(),
                                       &combo->DzdcReal,
                                       workspace.DzdcReal,
                                       workspace.IgnoredPrecisionBits,
                                       iterationPlan.DzdcRealCoefficientShift,
                                       iterationPlan.DzdcRealResidualBitShift,
                                       combo->DzdcReal.GetNegative(),
                                       &combo->DzdcImag,
                                       workspace.DzdcImag,
                                       workspace.IgnoredPrecisionBits,
                                       iterationPlan.DzdcImagCoefficientShift,
                                       iterationPlan.DzdcImagResidualBitShift,
                                       combo->DzdcImag.GetNegative());
            } else if (largeStageCount >= 2u) {
                PackAlignedForwardDIFLargeStages(grid,
                                                 block,
                                                 debugCombo,
                                                 plan,
                                                 roots,
                                                 roots.InputScaleR,
                                                 &zReal,
                                                 workspace.ZReal,
                                                 workspace.IgnoredPrecisionBits,
                                                 iterationPlan.ZRealCoefficientShift,
                                                 iterationPlan.ZRealResidualBitShift,
                                                 zReal.GetNegative(),
                                                 &zImag,
                                                 workspace.ZImag,
                                                 workspace.IgnoredPrecisionBits,
                                                 iterationPlan.ZImagCoefficientShift,
                                                 iterationPlan.ZImagResidualBitShift,
                                                 zImag.GetNegative(),
                                                 &combo->DzdcReal,
                                                 workspace.DzdcReal,
                                                 workspace.IgnoredPrecisionBits,
                                                 iterationPlan.DzdcRealCoefficientShift,
                                                 iterationPlan.DzdcRealResidualBitShift,
                                                 combo->DzdcReal.GetNegative(),
                                                 &combo->DzdcImag,
                                                 workspace.DzdcImag,
                                                 workspace.IgnoredPrecisionBits,
                                                 iterationPlan.DzdcImagCoefficientShift,
                                                 iterationPlan.DzdcImagResidualBitShift,
                                                 combo->DzdcImag.GetNegative());
            } else {
                PackAlignedForwardDIFRadix2(grid,
                                            block,
                                            debugCombo,
                                            plan,
                                            roots,
                                            roots.InputScaleR,
                                            &zReal,
                                            workspace.ZReal,
                                            workspace.IgnoredPrecisionBits,
                                            iterationPlan.ZRealCoefficientShift,
                                            iterationPlan.ZRealResidualBitShift,
                                            zReal.GetNegative(),
                                            &zImag,
                                            workspace.ZImag,
                                            workspace.IgnoredPrecisionBits,
                                            iterationPlan.ZImagCoefficientShift,
                                            iterationPlan.ZImagResidualBitShift,
                                            zImag.GetNegative(),
                                            &combo->DzdcReal,
                                            workspace.DzdcReal,
                                            workspace.IgnoredPrecisionBits,
                                            iterationPlan.DzdcRealCoefficientShift,
                                            iterationPlan.DzdcRealResidualBitShift,
                                            combo->DzdcReal.GetNegative(),
                                            &combo->DzdcImag,
                                            workspace.DzdcImag,
                                            workspace.IgnoredPrecisionBits,
                                            iterationPlan.DzdcImagCoefficientShift,
                                            iterationPlan.DzdcImagResidualBitShift,
                                            combo->DzdcImag.GetNegative());
            }
            NTT::ForwardDIFLargeStages<SharkFloatParams, NTT::Multiway::FourWay>(
                sharedData,
                grid,
                block,
                debugCombo,
                workspace.ZReal,
                workspace.ZImag,
                workspace.DzdcReal,
                workspace.DzdcImag,
                roots,
                largeStageCount >= 2u   ? stageCount - 2u
                : largeStageCount == 1u ? tileStageCount
                                        : stageCount);
            FusedAlignedPointwiseTransform<SharkFloatParams, NTT::Multiway::FourWay>(
                grid,
                block,
                sharedData,
                debugCombo,
                plan,
                roots,
                workspace.ZReal,
                workspace.ZImag,
                workspace.DzdcReal,
                workspace.DzdcImag,
                workspace.RealOutput,
                workspace.ImagOutput,
                workspace.DzdcRealOutput,
                workspace.DzdcImagOutput,
                hasFlag(HpSharkReferencePlanRealProduct),
                hasFlag(HpSharkReferencePlanImagProduct),
                dzdcProductMask);
        } else {
            if (largeStageCount == 0u) {
                PackAlignedInputsBatch(grid,
                                       block,
                                       debugCombo,
                                       plan,
                                       roots.InputScaleR,
                                       &zReal,
                                       workspace.ZReal,
                                       workspace.IgnoredPrecisionBits,
                                       iterationPlan.ZRealCoefficientShift,
                                       iterationPlan.ZRealResidualBitShift,
                                       zReal.GetNegative(),
                                       &zImag,
                                       workspace.ZImag,
                                       workspace.IgnoredPrecisionBits,
                                       iterationPlan.ZImagCoefficientShift,
                                       iterationPlan.ZImagResidualBitShift,
                                       zImag.GetNegative());
            } else if (largeStageCount >= 2u) {
                PackAlignedForwardDIFLargeStages<SharkFloatParams>(grid,
                                                                   block,
                                                                   debugCombo,
                                                                   plan,
                                                                   roots,
                                                                   roots.InputScaleR,
                                                                   &zReal,
                                                                   workspace.ZReal,
                                                                   workspace.IgnoredPrecisionBits,
                                                                   iterationPlan.ZRealCoefficientShift,
                                                                   iterationPlan.ZRealResidualBitShift,
                                                                   zReal.GetNegative(),
                                                                   &zImag,
                                                                   workspace.ZImag,
                                                                   workspace.IgnoredPrecisionBits,
                                                                   iterationPlan.ZImagCoefficientShift,
                                                                   iterationPlan.ZImagResidualBitShift,
                                                                   zImag.GetNegative(),
                                                                   nullptr,
                                                                   nullptr,
                                                                   0u,
                                                                   0u,
                                                                   0u,
                                                                   false,
                                                                   nullptr,
                                                                   nullptr,
                                                                   0u,
                                                                   0u,
                                                                   0u,
                                                                   false);
            } else {
                PackAlignedForwardDIFRadix2<SharkFloatParams>(grid,
                                                              block,
                                                              debugCombo,
                                                              plan,
                                                              roots,
                                                              roots.InputScaleR,
                                                              &zReal,
                                                              workspace.ZReal,
                                                              workspace.IgnoredPrecisionBits,
                                                              iterationPlan.ZRealCoefficientShift,
                                                              iterationPlan.ZRealResidualBitShift,
                                                              zReal.GetNegative(),
                                                              &zImag,
                                                              workspace.ZImag,
                                                              workspace.IgnoredPrecisionBits,
                                                              iterationPlan.ZImagCoefficientShift,
                                                              iterationPlan.ZImagResidualBitShift,
                                                              zImag.GetNegative(),
                                                              nullptr,
                                                              nullptr,
                                                              0u,
                                                              0u,
                                                              0u,
                                                              false,
                                                              nullptr,
                                                              nullptr,
                                                              0u,
                                                              0u,
                                                              0u,
                                                              false);
            }
            NTT::ForwardDIFLargeStages<SharkFloatParams, NTT::Multiway::TwoWay>(
                sharedData,
                grid,
                block,
                debugCombo,
                workspace.ZReal,
                workspace.ZImag,
                nullptr,
                nullptr,
                roots,
                largeStageCount >= 2u   ? stageCount - 2u
                : largeStageCount == 1u ? tileStageCount
                                        : stageCount);
            FusedAlignedPointwiseTransform<SharkFloatParams, NTT::Multiway::TwoWay>(
                grid,
                block,
                sharedData,
                debugCombo,
                plan,
                roots,
                workspace.ZReal,
                workspace.ZImag,
                nullptr,
                nullptr,
                workspace.RealOutput,
                workspace.ImagOutput,
                nullptr,
                nullptr,
                hasFlag(HpSharkReferencePlanRealProduct),
                hasFlag(HpSharkReferencePlanImagProduct),
                0u);
        }

        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            NTT::InverseDITLargeStages<SharkFloatParams, NTT::Multiway::FourWay>(
                sharedData,
                grid,
                block,
                debugCombo,
                workspace.RealOutput,
                workspace.ImagOutput,
                workspace.DzdcRealOutput,
                workspace.DzdcImagOutput,
                roots);
            if (plan.b == 16) {
                PrefixAlignedB16CarryTransformsFourWay<SharkFloatParams,
                                                       AlignedUnpackMode::StandardResidue,
                                                       false>(
                    nullptr,
                    grid,
                    block,
                    debugCombo,
                    limbCount,
                    carryPrefixCapacity,
                    plan,
                    roots,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    nullptr,
                    tempRealDigits,
                    tempRealControl,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    nullptr,
                    tempImagDigits,
                    tempImagControl,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkReferencePlanDzdcOne) ? &combo->One : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.DzdcRealLinearBitOffset,
                    nullptr,
                    tempDzdcRealDigits,
                    tempDzdcRealControl,
                    workspace.DzdcImagOutput,
                    iterationPlan.DzdcImagCoefficientCount,
                    iterationPlan.DzdcImagProductBitOffset,
                    nullptr,
                    workspace.IgnoredPrecisionBits,
                    0u,
                    nullptr,
                    tempDzdcImagDigits,
                    tempDzdcImagControl,
                    carryPrefixDescriptors,
                    carryPrefixShared);
            } else {
                UnpackAlignedResiduesToSignedLimbsBatch<SharkFloatParams,
                                                        AlignedUnpackMode::StandardResidue>(
                    grid,
                    block,
                    debugCombo,
                    plan,
                    roots,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkReferencePlanDzdcOne) ? &combo->One : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.DzdcRealLinearBitOffset,
                    workspace.DzdcRealLimbs,
                    workspace.DzdcImagOutput,
                    iterationPlan.DzdcImagCoefficientCount,
                    iterationPlan.DzdcImagProductBitOffset,
                    nullptr,
                    workspace.IgnoredPrecisionBits,
                    0u,
                    workspace.DzdcImagLimbs,
                    limbCount);
            }
        } else {
            NTT::InverseDITLargeStages<SharkFloatParams, NTT::Multiway::TwoWay>(sharedData,
                                                                                grid,
                                                                                block,
                                                                                debugCombo,
                                                                                workspace.RealOutput,
                                                                                workspace.ImagOutput,
                                                                                nullptr,
                                                                                nullptr,
                                                                                roots);
            if (plan.b == 16) {
                PrefixAlignedB16CarryTransformsTwoWay<SharkFloatParams,
                                                      AlignedUnpackMode::StandardResidue,
                                                      false>(
                    nullptr,
                    grid,
                    block,
                    debugCombo,
                    limbCount,
                    carryPrefixCapacity,
                    plan,
                    roots,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    nullptr,
                    tempRealDigits,
                    tempRealControl,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    nullptr,
                    tempImagDigits,
                    tempImagControl,
                    carryPrefixDescriptors,
                    carryPrefixShared);
            } else {
                UnpackAlignedResiduesToSignedLimbsBatch<SharkFloatParams,
                                                        AlignedUnpackMode::StandardResidue>(
                    grid,
                    block,
                    debugCombo,
                    plan,
                    roots,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    limbCount);
            }
        }
        if (plan.b != 16)
            grid.sync();
    } else {
        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            PackAlignedForwardBatch(grid,
                                    block,
                                    sharedData,
                                    debugCombo,
                                    debugStates,
                                    plan,
                                    roots,
                                    &zReal,
                                    workspace.ZReal,
                                    workspace.IgnoredPrecisionBits,
                                    iterationPlan.ZRealCoefficientShift,
                                    iterationPlan.ZRealResidualBitShift,
                                    zReal.GetNegative(),
                                    DebugStatePurpose::Z0XX,
                                    DebugStatePurpose::Z2XX,
                                    &zImag,
                                    workspace.ZImag,
                                    workspace.IgnoredPrecisionBits,
                                    iterationPlan.ZImagCoefficientShift,
                                    iterationPlan.ZImagResidualBitShift,
                                    zImag.GetNegative(),
                                    DebugStatePurpose::Z0YY,
                                    DebugStatePurpose::Z2YY,
                                    &combo->DzdcReal,
                                    workspace.DzdcReal,
                                    workspace.IgnoredPrecisionBits,
                                    iterationPlan.DzdcRealCoefficientShift,
                                    iterationPlan.DzdcRealResidualBitShift,
                                    combo->DzdcReal.GetNegative(),
                                    DebugStatePurpose::Z0W1,
                                    DebugStatePurpose::Z2W1,
                                    &combo->DzdcImag,
                                    workspace.DzdcImag,
                                    workspace.IgnoredPrecisionBits,
                                    iterationPlan.DzdcImagCoefficientShift,
                                    iterationPlan.DzdcImagResidualBitShift,
                                    combo->DzdcImag.GetNegative(),
                                    DebugStatePurpose::Z0W2,
                                    DebugStatePurpose::Z2W2);
        } else {
            PackAlignedForwardBatch(grid,
                                    block,
                                    sharedData,
                                    debugCombo,
                                    debugStates,
                                    plan,
                                    roots,
                                    &zReal,
                                    workspace.ZReal,
                                    workspace.IgnoredPrecisionBits,
                                    iterationPlan.ZRealCoefficientShift,
                                    iterationPlan.ZRealResidualBitShift,
                                    zReal.GetNegative(),
                                    DebugStatePurpose::Z0XX,
                                    DebugStatePurpose::Z2XX,
                                    &zImag,
                                    workspace.ZImag,
                                    workspace.IgnoredPrecisionBits,
                                    iterationPlan.ZImagCoefficientShift,
                                    iterationPlan.ZImagResidualBitShift,
                                    zImag.GetNegative(),
                                    DebugStatePurpose::Z0YY,
                                    DebugStatePurpose::Z2YY);
        }

        AccumulateAlignedOutputSpectra(grid,
                                       block,
                                       debugCombo,
                                       debugStates,
                                       plan,
                                       workspace,
                                       hasFlag(HpSharkReferencePlanRealProduct),
                                       hasFlag(HpSharkReferencePlanImagProduct),
                                       dzdcProductMask);
        InitializeCarryPrefixTransformsDLB<SharkFloatParams>(
            grid, block, limbCount, carryPrefixCapacity, carryPrefixDescriptors, carryPrefixShared);

        if constexpr (SharkFloatParams::EnableNewtonRaphson) {
            if (plan.b == 16) {
                NTTRadix2Batch<SharkFloatParams, true>(sharedData,
                                                       grid,
                                                       block,
                                                       debugCombo,
                                                       workspace.RealOutput,
                                                       workspace.ImagOutput,
                                                       workspace.DzdcRealOutput,
                                                       workspace.DzdcImagOutput,
                                                       static_cast<uint32_t>(plan.N),
                                                       plan.stages,
                                                       roots);
                grid.sync();
                PrefixAlignedB16CarryTransformsFourWay<SharkFloatParams,
                                                       AlignedUnpackMode::NormalizedMontgomery,
                                                       true>(
                    nullptr,
                    grid,
                    block,
                    debugCombo,
                    limbCount,
                    carryPrefixCapacity,
                    plan,
                    roots,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    tempRealDigits,
                    tempRealControl,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    tempImagDigits,
                    tempImagControl,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkReferencePlanDzdcOne) ? &combo->One : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.DzdcRealLinearBitOffset,
                    workspace.DzdcRealLimbs,
                    tempDzdcRealDigits,
                    tempDzdcRealControl,
                    workspace.DzdcImagOutput,
                    iterationPlan.DzdcImagCoefficientCount,
                    iterationPlan.DzdcImagProductBitOffset,
                    nullptr,
                    workspace.IgnoredPrecisionBits,
                    0u,
                    workspace.DzdcImagLimbs,
                    tempDzdcImagDigits,
                    tempDzdcImagControl,
                    carryPrefixDescriptors,
                    carryPrefixShared);
                StoreReferenceDebugStateBatch<SharkFloatParams>(
                    debugStates,
                    grid,
                    block,
                    DebugStatePurpose::UnpackXX,
                    reinterpret_cast<const uint64_t *>(workspace.RealLimbs),
                    DebugStatePurpose::UnpackYY,
                    reinterpret_cast<const uint64_t *>(workspace.ImagLimbs),
                    DebugStatePurpose::UnpackW0,
                    reinterpret_cast<const uint64_t *>(workspace.DzdcRealLimbs),
                    DebugStatePurpose::UnpackW1,
                    reinterpret_cast<const uint64_t *>(workspace.DzdcImagLimbs),
                    limbCount);
            } else {
                InverseAlignedSpectraToSignedLimbsBatch<SharkFloatParams>(
                    grid,
                    block,
                    sharedData,
                    debugCombo,
                    debugStates,
                    plan,
                    roots,
                    limbCount,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    DebugStatePurpose::UnpackXX,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    DebugStatePurpose::UnpackYY,
                    workspace.DzdcRealOutput,
                    iterationPlan.DzdcRealCoefficientCount,
                    iterationPlan.DzdcRealProductBitOffset,
                    hasFlag(HpSharkReferencePlanDzdcOne) ? &combo->One : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.DzdcRealLinearBitOffset,
                    workspace.DzdcRealLimbs,
                    DebugStatePurpose::UnpackW0,
                    workspace.DzdcImagOutput,
                    iterationPlan.DzdcImagCoefficientCount,
                    iterationPlan.DzdcImagProductBitOffset,
                    nullptr,
                    workspace.IgnoredPrecisionBits,
                    0u,
                    workspace.DzdcImagLimbs,
                    DebugStatePurpose::UnpackW1);
            }
        } else {
            if (plan.b == 16) {
                NTTRadix2Batch<SharkFloatParams, true>(sharedData,
                                                       grid,
                                                       block,
                                                       debugCombo,
                                                       workspace.RealOutput,
                                                       workspace.ImagOutput,
                                                       static_cast<uint32_t>(plan.N),
                                                       plan.stages,
                                                       roots);
                grid.sync();
                PrefixAlignedB16CarryTransformsTwoWay<SharkFloatParams,
                                                      AlignedUnpackMode::NormalizedMontgomery,
                                                      true>(
                    nullptr,
                    grid,
                    block,
                    debugCombo,
                    limbCount,
                    carryPrefixCapacity,
                    plan,
                    roots,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    tempRealDigits,
                    tempRealControl,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    tempImagDigits,
                    tempImagControl,
                    carryPrefixDescriptors,
                    carryPrefixShared);
                StoreReferenceDebugStateBatch<SharkFloatParams>(
                    debugStates,
                    grid,
                    block,
                    DebugStatePurpose::UnpackXX,
                    reinterpret_cast<const uint64_t *>(workspace.RealLimbs),
                    DebugStatePurpose::UnpackYY,
                    reinterpret_cast<const uint64_t *>(workspace.ImagLimbs),
                    limbCount);
            } else {
                InverseAlignedSpectraToSignedLimbsBatch(
                    grid,
                    block,
                    sharedData,
                    debugCombo,
                    debugStates,
                    plan,
                    roots,
                    limbCount,
                    workspace.RealOutput,
                    iterationPlan.RealCoefficientCount,
                    iterationPlan.RealProductBitOffset,
                    hasFlag(HpSharkReferencePlanRealLinear) ? &cReal : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.RealLinearBitOffset,
                    workspace.RealLimbs,
                    DebugStatePurpose::UnpackXX,
                    workspace.ImagOutput,
                    iterationPlan.ImagCoefficientCount,
                    iterationPlan.ImagProductBitOffset,
                    hasFlag(HpSharkReferencePlanImagLinear) ? &cImag : nullptr,
                    workspace.IgnoredPrecisionBits,
                    iterationPlan.ImagLinearBitOffset,
                    workspace.ImagLimbs,
                    DebugStatePurpose::UnpackYY);
            }
        }
    }

    FinalizeSignedStream<SharkFloatParams>(grid,
                                           block,
                                           debugStates,
                                           carryPrefixShared,
                                           carryPrefixDescriptors,
                                           workspace,
                                           limbCount,
                                           iterationPlan.RealExponent,
                                           iterationPlan.ImagExponent,
                                           iterationPlan.DzdcRealExponent,
                                           iterationPlan.DzdcImagExponent,
                                           plan.b == 16,
                                           combo);
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_AddDzdc1,
                                                        combo->DzdcReal,
                                                        DebugStatePurpose::Result_AddDzdc2,
                                                        combo->DzdcImag,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag);
    } else {
        StoreReferenceDebugValueBatch<SharkFloatParams>(debugStates,
                                                        grid,
                                                        block,
                                                        DebugStatePurpose::Result_Add1,
                                                        combo->ZReal,
                                                        DebugStatePurpose::Result_Add2,
                                                        combo->ZImag);
    }
}

template <class SharkFloatParams>
__device__ void
UpdateD2(HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo)
{
    if constexpr (SharkFloatParams::EnableNewtonRaphson) {
        using Hdr = typename SharkFloatParams::Float;
        const Hdr zr = ToNormalizedHDRFloat(combo->ZReal);
        const Hdr zi = ToNormalizedHDRFloat(combo->ZImag);
        const Hdr dzr = ToNormalizedHDRFloat(combo->DzdcReal);
        const Hdr dzi = ToNormalizedHDRFloat(combo->DzdcImag);
        Hdr dz2r = dzr * dzr - dzi * dzi;
        HdrReduce(dz2r);
        Hdr dz2i = Hdr{2.0f} * (dzr * dzi);
        HdrReduce(dz2i);
        Hdr zd2r = zr * combo->D2Real - zi * combo->D2Imag;
        HdrReduce(zd2r);
        Hdr zd2i = zr * combo->D2Imag + zi * combo->D2Real;
        HdrReduce(zd2i);
        Hdr sumr = dz2r + zd2r;
        HdrReduce(sumr);
        Hdr sumi = dz2i + zd2i;
        HdrReduce(sumi);
        combo->D2Real = Hdr{2.0f} * sumr;
        combo->D2Imag = Hdr{2.0f} * sumi;
    }
}

template <class SharkFloatParams>
__device__ bool
CheckPeriodicity(HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo, uint64_t iteration)
{
    if constexpr (!SharkFloatParams::EnablePeriodicity) {
        (void)combo;
        (void)iteration;
        return false;
    } else {
        using Hdr = typename SharkFloatParams::Float;
        Hdr zx = ToNormalizedHDRFloat(combo->ZReal);
        Hdr zy = ToNormalizedHDRFloat(combo->ZImag);
        if (iteration < HpSharkReferenceResults<SharkFloatParams>::MaxOutputIters) {
            combo->OutputIters[iteration].x = zx;
            combo->OutputIters[iteration].y = zy;
        }
        HdrReduce(combo->DzdcX);
        const Hdr dxAbs = HdrAbs(combo->DzdcX);
        HdrReduce(combo->DzdcY);
        const Hdr dyAbs = HdrAbs(combo->DzdcY);
        HdrReduce(zx);
        const Hdr zxAbs = HdrAbs(zx);
        HdrReduce(zy);
        const Hdr zyAbs = HdrAbs(zy);
        const Hdr n2 = HdrMaxPositiveReduced(zxAbs, zyAbs);
        Hdr n3 = combo->RadiusY * HdrMaxPositiveReduced(dxAbs, dyAbs) * Hdr{2.0f};
        // Multiplication can leave a mantissa >= 2. The reduced comparator orders
        // exponents first, so normalize the completed threshold just as the CPU does.
        HdrReduce(n3);
        if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
            combo->PeriodicityStatus = PeriodicityResult::PeriodFound;
            ++combo->OutputIterCount;
            return true;
        }
        const Hdr dx = combo->DzdcX;
        combo->DzdcX = Hdr{2.0f} * (zx * combo->DzdcX - zy * combo->DzdcY) + Hdr{1.0f};
        combo->DzdcY = Hdr{2.0f} * (zx * combo->DzdcY + zy * dx);
        const Hdr cx = ToNormalizedHDRFloat(combo->CReal);
        const Hdr cy = ToNormalizedHDRFloat(combo->CImag);
        const Hdr tx = zx + cx;
        const Hdr ty = zy + cy;
        Hdr size = tx * tx + ty * ty;
        // The comparator orders exponents first. Even with reduced inputs,
        // the sum of squares can cross several exponent boundaries.
        HdrReduce(size);
        if (HdrCompareToBothPositiveReducedGT(size, Hdr{256.0f})) {
            combo->PeriodicityStatus = PeriodicityResult::Escaped;
            ++combo->OutputIterCount;
            return true;
        }
        (void)iteration;
        return false;
    }
}

} // namespace ReferenceDetail

template <class SharkFloatParams>
__global__ void
__maxnreg__(HpShark::RegisterLimit)
    HpSharkReferenceSetupKernel(HpSharkReferenceWorkspace<SharkFloatParams> *SharkRestrict workspace,
                                uint64_t *SharkRestrict tempData)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo = nullptr;
    DebugState<SharkFloatParams> *SharkRestrict debugStates = nullptr;
    if constexpr (HpShark::DebugGlobalState) {
        debugCombo = reinterpret_cast<DebugGlobalCount<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalGlobalSyncSpace]);
        if (ReferenceDetail::IsLeader(block))
            debugCombo->DebugMultiplyErase();
    }
    if constexpr (HpShark::DebugChecksums) {
        debugStates = reinterpret_cast<DebugState<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalChecksumsOffset]);
        EraseAllDebugStates(debugStates, grid, block);
    }

    using Workspace = HpSharkReferenceWorkspace<SharkFloatParams>;
    for (uint32_t stage = workspace->ActiveMinFusedStages; stage <= workspace->ActiveMaxFusedStages;
         ++stage) {
        const uint32_t activeN = 1u << stage;
        ReferenceDetail::GenerateCachedPlan<SharkFloatParams>(
            grid, block, debugCombo, activeN, *workspace);
    }

    const uint32_t firstSlot = workspace->ActiveMinFusedStages - Workspace::MinFusedStages;
    const uint32_t activePlanMask = workspace->ActivePlanCacheEntryCount == 32u
                                        ? ~0u
                                        : (1u << workspace->ActivePlanCacheEntryCount) - 1u;
    const uint32_t fullPlanMask = activePlanMask << firstSlot;
    ReferenceDetail::MattsCudaAssert(workspace->ValidPlanMask == fullPlanMask);
}

template <class SharkFloatParams>
__global__ void
__maxnreg__(HpShark::RegisterLimit)
    HpSharkReferenceGpuLoop(HpSharkReferenceResults<SharkFloatParams> *SharkRestrict combo,
                            uint64_t *SharkRestrict tempData,
                            uint32_t sharedMemoryBytes)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();
    extern __shared__ __align__(16) uint64_t sharedData[];
    __shared__ uint64_t carryPrefixShared[2u * ReferenceDetail::CarryPrefixMaxWarps];
    constexpr auto MatrixMode = SharkFloatParams::EnableNewtonRaphson
                                    ? ReferenceDetail::NTT::Multiway::FourWay
                                    : ReferenceDetail::NTT::Multiway::TwoWay;
    const uint32_t rootCacheOffsetWords =
        ReferenceDetail::MatrixRootCacheOffsetForSharedMemory<MatrixMode>(sharedMemoryBytes);
    ReferenceDetail::InitializeMatrixRootCache(block, sharedData, rootCacheOffsetWords);
    const bool leader = ReferenceDetail::IsLeader(block);
    DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo = nullptr;
    DebugState<SharkFloatParams> *SharkRestrict debugStates = nullptr;
    if constexpr (HpShark::DebugGlobalState) {
        const auto offset = HpShark::AdditionalGlobalSyncSpace;
        debugCombo = reinterpret_cast<DebugGlobalCount<SharkFloatParams> *>(&tempData[offset]);
        if (leader)
            debugCombo->DebugMultiplyErase();
    }
    if constexpr (HpShark::DebugChecksums) {
        debugStates = reinterpret_cast<DebugState<SharkFloatParams> *>(
            &tempData[HpShark::AdditionalChecksumsOffset]);
        EraseAllDebugStates(debugStates, grid, block);
    }

    if (leader) {
        combo->OutputIterCount = 0;
        combo->PeriodicityStatus = PeriodicityResult::Continue;
    }

    ReferenceDetail::StoreReferenceDebugValueBatch<SharkFloatParams>(
        debugStates,
        grid,
        block,
        DebugStatePurpose::ReferenceEntryZReal,
        combo->ZReal,
        DebugStatePurpose::ReferenceEntryZImag,
        combo->ZImag,
        DebugStatePurpose::ReferenceEntryCReal,
        combo->CReal,
        DebugStatePurpose::ReferenceEntryCImag,
        combo->CImag);

    auto &workspace = *combo->Workspace;
    if constexpr (!HpShark::OrbitExecution<SharkFloatParams>::Pipeline) {
        // Preserve the original publication order and single plan. The leader
        // can write the next status immediately after the completed-step barrier.
        auto &slot = workspace.Iterations;
        for (uint64_t iteration = 0; iteration < combo->MaxRuntimeIters; ++iteration) {
            if (leader)
                ReferenceDetail::CheckPeriodicity<SharkFloatParams>(combo, iteration);
            if (leader && combo->PeriodicityStatus == PeriodicityResult::Continue)
                ReferenceDetail::PrepareReferenceIteration<SharkFloatParams>(
                    slot, combo, block.dim_threads().x);
            grid.sync();
            if (combo->PeriodicityStatus != PeriodicityResult::Continue)
                break;

            if (leader)
                ReferenceDetail::UpdateD2<SharkFloatParams>(combo);
            ReferenceDetail::ExecuteReferenceIteration<SharkFloatParams>(slot,
                                                                         grid,
                                                                         block,
                                                                         sharedData,
                                                                         sharedMemoryBytes,
                                                                         debugCombo,
                                                                         debugStates,
                                                                         carryPrefixShared,
                                                                         combo);
            grid.sync();
            if (leader)
                ++combo->OutputIterCount;
        }
    } else {
        // A fused matrix step publishes the next plan alongside its normalized
        // output. First steps and nonmatrix transitions keep the probe barrier.
        const auto prepare = [&](HpSharkIterationSlot<SharkFloatParams> &slot, uint64_t iteration) {
            ReferenceDetail::CheckPeriodicity<SharkFloatParams>(combo, iteration);
            if (combo->PeriodicityStatus == PeriodicityResult::Continue)
                ReferenceDetail::PrepareReferenceIteration<SharkFloatParams>(
                    slot, combo, block.dim_threads().x);
            slot.Status = combo->PeriodicityStatus;
        };
        bool prepared = false;
        for (uint64_t iteration = 0; iteration < combo->MaxRuntimeIters; ++iteration) {
            auto &current = (iteration & 1u) ? workspace.Iterations.Odd : workspace.Iterations.Even;
            if (!prepared) {
                if (leader)
                    prepare(current, iteration);
                grid.sync();
            }
            if (current.Status != PeriodicityResult::Continue)
                break;

            if (leader)
                ReferenceDetail::UpdateD2<SharkFloatParams>(combo);

            const auto &plan = current.Plan;
            prepared = !HpShark::DebugChecksums &&
                       plan.Kind == static_cast<uint32_t>(HpSharkReferenceIterationKind::Ntt) &&
                       plan.ActiveN > 1024u && workspace.Plans[plan.PlanSlot].b == 16 &&
                       iteration + 1u < combo->MaxRuntimeIters;
            ReferenceDetail::ExecuteReferenceIteration<SharkFloatParams>(current,
                                                                         grid,
                                                                         block,
                                                                         sharedData,
                                                                         sharedMemoryBytes,
                                                                         debugCombo,
                                                                         debugStates,
                                                                         carryPrefixShared,
                                                                         combo);
            if (leader) {
                ++combo->OutputIterCount;
                if (prepared)
                    prepare((iteration & 1u) ? workspace.Iterations.Even : workspace.Iterations.Odd,
                            iteration + 1u);
            }
            grid.sync();
        }
    }

    ReferenceDetail::StoreReferenceDebugValueBatch<SharkFloatParams>(
        debugStates,
        grid,
        block,
        DebugStatePurpose::ReferenceExitZReal,
        combo->ZReal,
        DebugStatePurpose::ReferenceExitZImag,
        combo->ZImag);
}

namespace ReferenceLaunchDetail {

inline void
CheckCuda(cudaError_t result, const char *SharkRestrict operation)
{
    if (result == cudaSuccess)
        return;
    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorString(result);
    throw FractalSharkSeriousException(message.str());
}

inline void
CheckLaunch(cudaError_t result,
            const char *SharkRestrict kernelName,
            const HpShark::LaunchParams &resolved)
{
    if (result == cudaSuccess)
        return;
    std::ostringstream message;
    message << "cudaLaunchCooperativeKernel(" << kernelName << ") failed: " << cudaGetErrorString(result)
            << " | blocks=" << resolved.NumBlocks << " threads=" << resolved.ThreadsPerBlock;
    throw FractalSharkSeriousException(message.str());
}

} // namespace ReferenceLaunchDetail

template <class SharkFloatParams>
void
ComputeHpSharkReferenceSetup(const HpShark::LaunchParams &launchParams,
                             cudaStream_t &stream,
                             void *kernelArgs[])
{
    constexpr auto SharedMemSize = 0u;
    const cudaError_t attribute = cudaFuncSetAttribute(HpSharkReferenceSetupKernel<SharkFloatParams>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       SharedMemSize);
    ReferenceLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkReferenceSetupKernel)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        const cudaError_t result =
            config.compute(reinterpret_cast<const void *>(HpSharkReferenceSetupKernel<SharkFloatParams>),
                           SharedMemSize,
                           resolved);
        ReferenceLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkReferenceSetupKernel)");
    }

    const cudaError_t launch = cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(HpSharkReferenceSetupKernel<SharkFloatParams>),
        dim3(resolved.NumBlocks),
        dim3(resolved.ThreadsPerBlock),
        kernelArgs,
        SharedMemSize,
        stream);
    ReferenceLaunchDetail::CheckLaunch(launch, "HpSharkReferenceSetupKernel", resolved);
    const cudaError_t immediate = cudaGetLastError();
    ReferenceLaunchDetail::CheckCuda(immediate,
                                     "cudaGetLastError() after HpSharkReferenceSetupKernel launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    ReferenceLaunchDetail::CheckCuda(synchronized,
                                     "cudaDeviceSynchronize() after HpSharkReferenceSetupKernel");
}

template <class SharkFloatParams>
void
ComputeHpSharkReferenceGpuLoop(const HpShark::LaunchParams &launchParams,
                               cudaStream_t &stream,
                               void *kernelArgs[])
{
    int device = 0;
    const cudaError_t getDevice = cudaGetDevice(&device);
    ReferenceLaunchDetail::CheckCuda(getDevice, "cudaGetDevice for HpSharkReferenceGpuLoop");

    cudaFuncAttributes functionAttributes{};
    const cudaError_t getFunctionAttributes =
        cudaFuncGetAttributes(&functionAttributes, HpSharkReferenceGpuLoop<SharkFloatParams>);
    ReferenceLaunchDetail::CheckCuda(getFunctionAttributes,
                                     "cudaFuncGetAttributes(HpSharkReferenceGpuLoop)");

    int maxSharedMemory = 0;
    const cudaError_t getSharedBlockLimit =
        cudaDeviceGetAttribute(&maxSharedMemory, cudaDevAttrMaxSharedMemoryPerBlock, device);
    ReferenceLaunchDetail::CheckCuda(getSharedBlockLimit,
                                     "cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlock)");
    int maxOptinSharedMemory = 0;
    const cudaError_t getOptinSharedLimit =
        cudaDeviceGetAttribute(&maxOptinSharedMemory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    ReferenceLaunchDetail::CheckCuda(getOptinSharedLimit,
                                     "cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlockOptin)");

    constexpr uint32_t SharedMemory48KiB = 48u * 1024u;
    constexpr uint32_t SharedMemory96KiB = 96u * 1024u;
    const size_t staticSharedMemory = functionAttributes.sharedSizeBytes;
    const int maxSharedMemoryPerBlock =
        maxOptinSharedMemory > maxSharedMemory ? maxOptinSharedMemory : maxSharedMemory;
    const size_t maxDynamicSharedMemory = static_cast<size_t>(maxSharedMemoryPerBlock);
    uint32_t sharedMemoryBytes = 0u;
    if (staticSharedMemory + SharedMemory96KiB <= maxDynamicSharedMemory) {
        sharedMemoryBytes = SharedMemory96KiB;
    } else if (staticSharedMemory + SharedMemory48KiB <= maxDynamicSharedMemory) {
        sharedMemoryBytes = SharedMemory48KiB;
    } else {
        std::ostringstream message;
        message << "HpSharkReferenceGpuLoop requires at least "
                << (staticSharedMemory + SharedMemory48KiB) << " bytes of shared memory including "
                << staticSharedMemory << " bytes of static storage, but device " << device
                << " supports at most " << maxSharedMemoryPerBlock << " bytes";
        throw FractalSharkSeriousException(message.str());
    }

    const cudaError_t attribute = cudaFuncSetAttribute(HpSharkReferenceGpuLoop<SharkFloatParams>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       sharedMemoryBytes);
    ReferenceLaunchDetail::CheckCuda(attribute, "cudaFuncSetAttribute(HpSharkReferenceGpuLoop)");

    HpShark::LaunchParams resolved{launchParams};
    if (resolved.NumBlocks == 0) {
        HpShark::CudaLaunchConfig config;
        const cudaError_t result =
            config.compute(reinterpret_cast<const void *>(HpSharkReferenceGpuLoop<SharkFloatParams>),
                           sharedMemoryBytes,
                           resolved);
        ReferenceLaunchDetail::CheckCuda(result, "LaunchConfig.compute(HpSharkReferenceGpuLoop)");
    } else {
        int maxThreadsPerBlock = 0;
        const cudaError_t getLimit =
            cudaDeviceGetAttribute(&maxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, device);
        ReferenceLaunchDetail::CheckCuda(getLimit,
                                         "cudaDeviceGetAttribute(cudaDevAttrMaxThreadsPerBlock)");

        if (resolved.NumBlocks < 1 || resolved.ThreadsPerBlock < 32 ||
            (resolved.ThreadsPerBlock & 31) != 0 || resolved.ThreadsPerBlock > maxThreadsPerBlock) {
            std::ostringstream message;
            message << "Invalid explicit HpSharkReferenceGpuLoop launch shape: blocks="
                    << resolved.NumBlocks << " threads=" << resolved.ThreadsPerBlock
                    << " (threads must be a warp multiple from 32 through the device maximum of "
                    << maxThreadsPerBlock << ")";
            throw FractalSharkSeriousException(message.str());
        }
    }

    kernelArgs[2] = &sharedMemoryBytes;
    const cudaError_t launch =
        cudaLaunchCooperativeKernel(reinterpret_cast<void *>(HpSharkReferenceGpuLoop<SharkFloatParams>),
                                    dim3(resolved.NumBlocks),
                                    dim3(resolved.ThreadsPerBlock),
                                    kernelArgs,
                                    sharedMemoryBytes,
                                    stream);
    ReferenceLaunchDetail::CheckLaunch(launch, "HpSharkReferenceGpuLoop", resolved);
    const cudaError_t immediate = cudaGetLastError();
    ReferenceLaunchDetail::CheckCuda(immediate,
                                     "cudaGetLastError() after HpSharkReferenceGpuLoop launch");
    const cudaError_t synchronized = cudaDeviceSynchronize();
    ReferenceLaunchDetail::CheckCuda(synchronized,
                                     "cudaDeviceSynchronize() after HpSharkReferenceGpuLoop");
}
