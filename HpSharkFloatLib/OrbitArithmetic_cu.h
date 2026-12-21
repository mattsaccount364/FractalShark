#pragma once

// Solver-independent field, tile, digit and twiddle operations. No iteration state or scheduling.
#include "DebugChecksum.h"
#include "Exceptions.h"
#include "HpSharkFloat.h"
#include "LaunchParams.h"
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

namespace OrbitArithmetic {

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

template <class SharkFloatParams, class Workspace>
__device__ void
GenerateCachedPlan(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   DebugGlobalCount<SharkFloatParams> *SharkRestrict debugCombo,
                   uint32_t activeN,
                   Workspace &workspace)
{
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
    MattsCudaAssert(coefficient <= (1ull << 24u));

    const uint64_t coefficient32 = static_cast<uint32_t>(coefficient);
    const uint64_t lowProduct = coefficient32 * static_cast<uint32_t>(scaleR);
    const uint64_t highProduct = coefficient32 * static_cast<uint32_t>(scaleR >> 32u);
    const uint64_t low = lowProduct + (highProduct << 32u);
    const uint64_t high = (highProduct >> 32u) + (low < lowProduct ? 1ull : 0ull);

    // The magnitude is at most 2^24, so the product fits in 88 bits. Fold the upper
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
        // This is an in-place layout change. Slot k was read by lane k % 16
        // but is overwritten by lane k / 2 in this half warp. Shuffles order
        // register exchange only. One warp-uniform wait covers both streams
        // and all five stages before the first shared-memory overwrite.
        __syncwarp();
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
        // Inverse changes ownership in the opposite direction. Every lane
        // of the warp executes this chunk. Order its adjacent loads before
        // the split stores without involving other warps or blocks.
        __syncwarp();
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
    return HpShark::TwoWayMatrix::DimensionBits;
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
PreferReversedMatrixSplit(uint32_t activeN, uint32_t stages, uint32_t dimensionCount)
{
    // In a two-dimensional transform the outer pass runs twice and the center
    // once. Reversing the split saves a round precisely when the larger tile
    // needs fewer grid waves. Equal scores keep the canonical diagonal cache.
    // More dimensions require different prefix indexing and are left alone.
    if (dimensionCount != 2u || (stages & 1u) == 0u)
        return false;
    const auto waves = [&](uint32_t bits) {
        const uint32_t length = 1u << bits;
        const uint32_t rows = activeN / length;
        const uint32_t perWave = gridDim.x * MatrixRowsPerTile<Mode>(length);
        return (rows + perWave - 1u) / perWave;
    };
    return waves(stages / 2u + 1u) < waves(stages / 2u);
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

} // namespace OrbitArithmetic
