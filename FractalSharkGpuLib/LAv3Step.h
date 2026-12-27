#pragma once
#include "LAstep.h"
#include "PixelEscape.h"

#include <bit>
#include <type_traits>

namespace FractalShark::LAv3 {

// Traversal and scalar perturbation have distinct screening proofs. The
// existing scalar HDR fast path stays enabled in every rendering policy.
struct ClassicPolicy {
    static constexpr bool DetectReset = false;
    static constexpr bool CarryReference = false;
    static constexpr bool ScreenTraversal = false;
    static constexpr bool ScreenTail = true;
};
struct UnscreenedTailPolicy : ClassicPolicy {
    static constexpr bool ScreenTail = false;
};
struct CarryReferencePolicy : ClassicPolicy {
    static constexpr bool CarryReference = true;
};
struct ScreenTraversalPolicy : ClassicPolicy {
    static constexpr bool ScreenTraversal = true;
};
template <class Base> struct WithResetCycle : Base {
    static constexpr bool DetectReset = true;
    // AT initialization and reset-only traversal have different entry states.
    using WithTransform = Base;
};
using ResetCyclePolicy = WithResetCycle<ClassicPolicy>;
using ResetCarryPolicy = WithResetCycle<CarryReferencePolicy>;

// Match the renderer's existing dispatch, including HDR and compression.
// Only specialize supported combinations after a differential render test.
template <class I, class T, class S, auto Extras> struct RenderPolicyFor : ClassicPolicy {};

// Compare the entire transformed representation before decoding. Floating
// equality would conflate signed zeros, and a decoded value loses low bits.
template <class T>
CUDA_CRAP bool
SameFinite(T x, T y)
{
    if constexpr (!std::is_floating_point_v<T>) {
        return x.getExp() == y.getExp() && SameFinite(x.getMantissa(), y.getMantissa());
    } else if constexpr (sizeof(T) == 4) {
#if defined(__CUDA_ARCH__)
        const auto a = __float_as_uint(x), b = __float_as_uint(y);
#else
        const auto a = std::bit_cast<uint32_t>(x), b = std::bit_cast<uint32_t>(y);
#endif
        return a == b && (a & 0x7f800000u) != 0x7f800000u;
    } else {
#if defined(__CUDA_ARCH__)
        const auto a = __double_as_longlong(x), b = __double_as_longlong(y);
#else
        const auto a = std::bit_cast<uint64_t>(x), b = std::bit_cast<uint64_t>(y);
#endif
        return a == b && (a & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
    }
}

// The transform and its guard are deterministic for one pixel. At a repeat
// every transition around the cycle has already passed the guard. Consume
// only whole periods, then run the residual returns at the same arithmetic site.
template <class I, class Complex> struct AtCycle {
    static constexpr I Warmup = 256;
    Complex Checkpoint{};
    I Saved{};

    CUDA_CRAP bool
    Matches(const Complex &state) const
    {
        const auto same = [](float x, float y) { return SameFinite(x, y); };
        if constexpr (requires { state.SamePairWords(Checkpoint, same); }) {
            return state.SamePairWords(Checkpoint, same);
        } else {
            return SameFinite(state.getRe(), Checkpoint.getRe()) &&
                   SameFinite(state.getIm(), Checkpoint.getIm());
        }
    }

    CUDA_CRAP I
    SkipReturns(I done, I limit, const Complex &state)
    {
        if (done < Warmup || Saved == limit)
            return 0;
        if (Saved && Matches(state)) {
            const I period = done - Saved;
            const I remaining = limit - done;
            Saved = limit;
            return remaining - remaining % period;
        }
        // Check before replacing, including when done is a power of two.
        if ((done & (done - 1)) == 0) {
            Checkpoint = state;
            Saved = done;
        }
        return 0;
    }
};

// ResetCycle.online_eq and ResetFrame.traverse_generated. An ordinal counts
// reset events within one stage. Saved is an absolute physical iteration.
// The state is compared only at slot zero, before replacing a checkpoint.
template <class I, class Complex> struct ResetCycle {
    Complex Checkpoint{};
    I Saved{};
    I Ordinal{};
    bool Taken{};

    CUDA_CRAP void
    Observe(I &count, I limit, const Complex &state)
    {
        if (Taken || count >= limit)
            return;
        if (Ordinal && count > Saved && SameFinite(state.getRe(), Checkpoint.getRe()) &&
            SameFinite(state.getIm(), Checkpoint.getIm())) {
            const I remaining = limit - count;
            count += remaining - remaining % (count - Saved);
            Taken = true;
            return;
        }
        ++Ordinal;
        if ((Ordinal & (Ordinal - 1)) == 0) {
            Saved = count;
            Checkpoint = state;
        }
    }
};

// AT has already initialized the pixel. A rejection descends to the
// corresponding child. At Stage 0 that child is the scalar orbit cursor.
// Only resets within LA may restart the current stage at its origin.
template <class Policy = ClassicPolicy, class TableType, class I, class Complex>
CUDA_CRAP void
Traverse(const TableType &table, I limit, const Complex &dc, I &count, I &cursor, Complex &delta)
{
    cursor = 0;
    auto &ref = table.source;
    if (!ref.IsValid() || count >= limit)
        return;

    I slot = 0;
    ResetCycle<I, Complex> cycle{};
    for (I level = ref.GetLAStageCount(); level > 0; --level) {
        const I stage = level - 1;
        const I size = ref.getMacroItCount(stage);
        if (!size || ref.IsLAStageInvalid(stage, dc))
            continue;
        cycle.Ordinal = 0;
        Complex previous{};
        bool consecutive = false;
        while (count < limit && slot < size) {
            const auto &row = table.Row(stage, slot);
            const auto &info = row.GetLAi();
            const I length = info.StepLength;
            // The representative row carries a step length shared by all
            // occurrences. Only a descent needs the occurrence-specific link.
            const auto fallback = [&]() -> I {
                if constexpr (requires { table.Fallback(stage, slot, info.NextStageLAIndex); })
                    return table.Fallback(stage, slot, info.NextStageLAIndex);
                else
                    return info.NextStageLAIndex;
            };
            // The diagnostics table observes the same row fetch as the
            // renderer. The ordinary table has no instrumentation methods.
            if constexpr (requires { table.Attempt(stage, slot); })
                table.Attempt(stage, slot);
            // Subtraction keeps the fuel check valid near the counter maximum.
            if (!length || length > limit - count ||
                FractalShark::LA::IsThresholdExceeded(dc, row.LAThresholdC)) {
                if constexpr (requires { table.RejectLimit(true); })
                    table.RejectLimit(!length || length > limit - count);
                slot = fallback();
                break;
            }
            const auto step = [&] {
                if constexpr (Policy::CarryReference) {
                    if (consecutive)
                        return FractalShark::LA::Prepare<decltype(row.Prepare(delta))>(
                            previous, delta, row.LAThreshold);
                }
                return row.Prepare(delta);
            }();
            if (step.unusable) {
                if constexpr (requires { table.RejectDelta(); })
                    table.RejectDelta();
                slot = fallback();
                break;
            }

            // Trial evaluation must not commit count, cursor or cycle state.
            // An escaping endpoint descends to the first child of this row.
            const auto nextDelta = row.Evaluate(step.newDzDeep, dc);
            const auto endpoint = table.Row(stage, slot + 1).getRef();
            const auto value = endpoint + nextDelta;
            auto squared = value.norm_squared();
            HdrReduce(squared);
            if (!WithinPixelBailout(squared)) {
                if constexpr (requires { table.RejectDelta(); })
                    table.RejectDelta();
                slot = fallback();
                break;
            }
            count += length;
            delta = nextDelta;
            ++slot;
            auto norm = value.chebychevNorm();
            auto deltaNorm = delta.chebychevNorm();
            // Execution.screen uses the actual reconstructed norms, including
            // rounding. A [1,2) mantissa needs no reduction. Unnormalized,
            // nonfinite and zero values all take the original comparison.
            bool separated = false;
            if constexpr (Policy::ScreenTraversal) {
                const auto x = norm.getMantissa();
                const auto d = deltaNorm.getMantissa();
                separated = x >= 1 && x < 2 && d >= 1 && d < 2 && norm.getExp() > deltaNorm.getExp();
            }
            bool reset = slot == size;
            if (!reset && !separated) {
                HdrReduce(norm);
                HdrReduce(deltaNorm);
                reset = HdrCompareToBothPositiveReducedLT(norm, deltaNorm);
            }
            if constexpr (requires { table.Accepted(stage, reset); })
                table.Accepted(stage, reset);
            if (reset) {
                delta = value;
                slot = 0;
                if constexpr (Policy::DetectReset)
                    cycle.Observe(count, limit, delta);
            }
            if constexpr (Policy::CarryReference) {
                consecutive = slot != 0;
                previous = endpoint;
            }
            if (count == limit)
                return;
        }
    }
    cursor = slot;
}

// Read just the exponent field. Sign and fraction do not affect the bin.
// Zeros (including stale exponents), subnormals and nonfinite values all
// fall outside the supported fields and use the original arithmetic.
template <class M>
CUDA_CRAP inline int
MantissaBin(M m)
{
    if constexpr (std::is_same_v<M, float>) {
#if defined(__CUDA_ARCH__)
        const auto bits = __float_as_uint(m);
#else
        const auto bits = std::bit_cast<uint32_t>(m);
#endif
        return static_cast<int>((bits >> 23) & 0xffu) - 127;
    } else {
        static_assert(std::is_same_v<M, double>);
#if defined(__CUDA_ARCH__)
        const auto high = static_cast<uint32_t>(__double2hiint(m));
#else
        const auto high = static_cast<uint32_t>(std::bit_cast<uint64_t>(m) >> 32);
#endif
        return static_cast<int>((high >> 20) & 0x7ffu) - 1023;
    }
}

enum class Decision { Skip, Representation, Range, Large, Close };

template <class M>
CUDA_CRAP inline Decision
Classify(const HDRFloat<M> &zx, const HDRFloat<M> &zy, const HDRFloat<M> &dx, const HDRFloat<M> &dy)
{
    // frexp reference samples may be in [1/2,1). Reduced deltas are
    // in [1,2). Interpret both using the exponent of the decoded value.
    const int bx = MantissaBin(zx.getMantissa()), by = MantissaBin(zy.getMantissa());
    if (bx < -1 || bx > 0 || by < -1 || by > 0 || MantissaBin(dx.getMantissa()) != 0 ||
        MantissaBin(dy.getMantissa()) != 0)
        return Decision::Representation;

    // Keep differences, doubled exponents and reduction shifts well clear
    // of signed overflow and of the HDR zero sentinel (-2^28).
    constexpr int floor = -(1 << 26);
    if (zx.getExp() < floor || zy.getExp() < floor || dx.getExp() < floor || dy.getExp() < floor ||
        zx.getExp() > 3 || zy.getExp() > 3 || dx.getExp() > 3 || dy.getExp() > 3)
        return Decision::Range;
    const int ex = zx.getExp() + bx, ey = zy.getExp() + by;
    const int e = ex > ey ? ex : ey;
    const int f = dx.getExp() > dy.getExp() ? dx.getExp() : dy.getExp();
    // With u=2^e <= 1/2, |Z|_inf is in [u,2u) and |delta|_inf < u/4.
    // FastTail.safe leaves rounding margins for both squared norm decisions.
    if (e > -1)
        return Decision::Large;
    return f + 3 <= e ? Decision::Skip : Decision::Close;
}

// PairScreen.Pass tests the stored words. Copying a CudaDblflt by
// value would renormalize the head and tail before testing the guard.
template <class Base> struct WithPairScreen : Base {
    template <class PairNumber>
    static CUDA_CRAP bool
    SkipPair(const PairNumber &zx, const PairNumber &zy, const PairNumber &dx, const PairNumber &dy)
    {
        const auto bin = [](const PairNumber &a) {
            constexpr int floor = -(1 << 26);
            constexpr float tailLimit = 0x1p-20f;
            const auto &m = a.mantissa.d;
            const int exponent = a.getExp();
            if (exponent < floor || exponent > 3 || !(fabsf(m.tail) <= tailLimit))
                return -128;
            return FractalShark::LAv3::MantissaBin(m.head);
        };
        const int x = bin(zx), y = bin(zy);
        if (x < -1 || x > 0 || y < -1 || y > 0 || bin(dx) != 0 || bin(dy) != 0)
            return false;
        const int ex = zx.getExp() + x, ey = zy.getExp() + y;
        const int e = ex > ey ? ex : ey;
        const int f = dx.getExp() > dy.getExp() ? dx.getExp() : dy.getExp();
        return e <= -1 && f + 3 <= e;
    }
};

// The native and paired mantissa shortcuts have separate guards.
template <class Policy, class Orbit, class IterType, class T>
CUDA_CRAP inline void
ScalarTail(Orbit &orbit,
           IterType limit,
           T offsetX,
           T offsetY,
           IterType &count,
           IterType &cursor,
           T &deltaX,
           T &deltaY)
{
    constexpr bool isHdr = Orbit::IsHDR;
    constexpr bool canScreen = std::is_same_v<T, HDRFloat<float>> || std::is_same_v<T, HDRFloat<double>>;
    // Scalar resets only rewind decompression. No lane can reenter the
    // hierarchy while its neighbors are executing the perturbation loop.
    if (count < limit) {
        typename Orbit::SeqWorkspace workspace{orbit, cursor};
        while (count < limit) {
            const T oldX{deltaX};
            const T oldY{deltaY};
            T tempMulX2 = workspace.zx * T{2};
            T tempMulY2 = workspace.zy * T{2};
            ++cursor;
            const auto tempSum1{tempMulY2 + oldY};
            const auto tempSum2{tempMulX2 + oldX};
            if constexpr (isHdr && !canScreen) {
                T::custom_perturb3(deltaX, deltaY, oldX, tempSum2, oldY, tempSum1, offsetX, offsetY);
            } else if constexpr (!isHdr) {
                deltaX = oldX * tempSum2 - oldY * tempSum1 + offsetX;
                HdrReduce(deltaX);
                deltaY = oldX * tempSum1 + oldY * tempSum2 + offsetY;
                HdrReduce(deltaY);
            } else {
                T::custom_perturb2(deltaX, deltaY, oldX, tempSum2, oldY, tempSum1, offsetX, offsetY);
            }
            orbit.GetIterSeq(workspace);
            if constexpr (requires { orbit.Predict(workspace, deltaX, deltaY, cursor); })
                orbit.Predict(workspace, deltaX, deltaY, cursor);
            if constexpr (requires { Policy::SkipPair(workspace.zx, workspace.zy, deltaX, deltaY); }) {
                // The paired-mantissa path has separate representation
                // and rounding hypotheses. Never bypass the terminal rebase.
                if (cursor < orbit.GetCountOrbitEntries() - 1 &&
                    Policy::SkipPair(workspace.zx, workspace.zy, deltaX, deltaY)) {
                    ++count;
                    continue;
                }
            } else if constexpr (Policy::ScreenTail && canScreen) {
                // The workspace already contains the successor, including any
                // compressed waypoint. The fast branch commits exactly this state.
                if (cursor < orbit.GetCountOrbitEntries() - 1 &&
                    Classify(workspace.zx, workspace.zy, deltaX, deltaY) == Decision::Skip) {
                    ++count;
                    continue;
                }
            }
            T tempVal1X = workspace.zx;
            T tempVal1Y = workspace.zy;
            const T tempZX{tempVal1X + deltaX};
            const T tempZY{tempVal1Y + deltaY};
            T normSquared;
            if constexpr (isHdr) {
                normSquared = {HdrReduce(tempZX.square() + tempZY.square())};
            } else {
                normSquared = {tempZX * tempZX + tempZY * tempZY};
            }
            if (WithinPixelBailout(normSquared)) {
                T deltaNormSquared;
                if constexpr (isHdr) {
                    deltaNormSquared = {HdrReduce(deltaX.square() + deltaY.square())};
                } else {
                    deltaNormSquared = {deltaX * deltaX + deltaY * deltaY};
                }

                if constexpr (requires { orbit.Outcome(true); })
                    orbit.Outcome(cursor < orbit.GetCountOrbitEntries() - 1 &&
                                  !HdrCompareToBothPositiveReducedLT(normSquared, deltaNormSquared));
                ++count;
                if (count == limit)
                    break;
                if (HdrCompareToBothPositiveReducedLT(normSquared, deltaNormSquared) ||
                    cursor >= orbit.GetCountOrbitEntries() - 1) {
                    if constexpr (requires {
                                      orbit.Record(true, count, cursor, offsetX, offsetY, oldX, oldY);
                                  })
                        orbit.Record(true, count - 1, cursor - 1, offsetX, offsetY, oldX, oldY);
                    cursor = 0;
                    deltaX = tempZX;
                    deltaY = tempZY;
                    workspace = {orbit, cursor};
                }
            } else {
                if constexpr (requires { orbit.Outcome(false); })
                    orbit.Outcome(false);
                if constexpr (requires {
                                  orbit.Record(false, count, cursor, offsetX, offsetY, oldX, oldY);
                              })
                    orbit.Record(false, count, cursor - 1, offsetX, offsetY, oldX, oldY);
                // The escaping attempt is excluded from the stored count.
                break;
            }
        }
    }
}

} // namespace FractalShark::LAv3
