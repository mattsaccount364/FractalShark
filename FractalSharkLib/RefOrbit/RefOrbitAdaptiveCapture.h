#pragma once

#include "DirectConvolutionSession.h"
#include "KernelInvoke.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitBlockWords.h"
#include "RefOrbit/RefOrbitPrecision.h"
#include "RefOrbit/RefOrbitPublication.h"
#include "ReturnMap/ReturnMapArithmetic.h"
#include "TaskWorkers.h"

#include <algorithm>
#include <bit>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace FractalShark {

// Measure the actual emitted dyadic sample, including a possible binade
// carry and any double-to-float rounding. Its distance from the unrounded
// selected full-width coordinate is at most |sample - center| + coordinateRadius.
// Compare with the smaller spacing if the enclosure crosses a power of
// two. A disk that might contain zero cannot establish the sign or scale.
class RefOrbitSampleEnvelope {
public:
    RefOrbitSampleEnvelope() : m_Scratch(2 * GMP_NUMB_BITS) {}

    // A frexp exponent e can normalize to e-1. That stored exponent
    // must remain strictly above the HDR zero sentinel even then.
    static constexpr int32_t MinimumHdrExponent = GenericHdrBase<double>::MIN_BIG_EXPONENT() + 2;

    // The same integer witness covers a word already on the prefix
    // tape and a word just projected from MPIR. Normal interior samples
    // need no scratch subtraction. A miss always uses the full gate.
    static bool
    Interior(uint64_t leading,
             int64_t exponent,
             bool negative,
             RefOrbitSampleFormat format,
             const HDRFloat<double> &word,
             ReturnMapErrorBound error)
    {
        const bool single =
            format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32;
        const int digits =
            single ? std::numeric_limits<float>::digits : std::numeric_limits<double>::digits;
        const auto raw = std::bit_cast<uint64_t>(word.getMantissa());
        const auto field =
            static_cast<int>((raw & ~RefOrbitPublication::Sign) >> RefOrbitPublication::FractionBits);
        if (((raw >> 63) != 0) != negative || !field || field == 2 * RefOrbitPublication::Bias + 1 ||
            int64_t(word.getExp()) + field - RefOrbitPublication::Bias + 1 != exponent)
            return false;
        // Subnormals, binade carries and exact powers of two take the
        // ordinary check, which knows the smaller spacing across a boundary.
        if ((format == RefOrbitSampleFormat::Native32 &&
             exponent < std::numeric_limits<float>::min_exponent) ||
            (format == RefOrbitSampleFormat::Native64 &&
             exponent < std::numeric_limits<double>::min_exponent))
            return false;

        // In units of 2^(exponent-64), the unseen suffix is strictly
        // smaller than one. Compare integer distances in this binade.
        // Leave one binary64 quantum for the intermediate conversion to
        // float. A midpoint always takes the normal path. An interior
        // word is at least one ULP from either binade edge. The half-ULP
        // capture test plus 1/8 ULP of propagated error therefore keeps
        // the full-width target in the same binade and within 5/8 ULP.
        const uint64_t unit = uint64_t{1} << (64 - digits);
        const uint64_t expected = RefOrbitPublication::Sign | ((raw & RefOrbitPublication::Fraction)
                                                               << RefOrbitPublication::GuardBits);
        if (expected == RefOrbitPublication::Sign || (expected & (unit - 1)) != 0)
            return false;
        const auto distance = leading < expected ? expected - leading : leading - expected;
        const auto guard = single ? uint64_t{1} << RefOrbitPublication::GuardBits : 0;
        if (distance >= unit / 2 - guard ||
            !ReturnMapErrorBound::Less(error,
                                       ReturnMapErrorBound::PowerOfTwo(int64_t(exponent) - digits - 3)))
            return false;
        return true;
    }

    bool
    Accept(mpf_srcptr center,
           RefOrbitSampleFormat format,
           ReturnMapErrorBound radius,
           RefOrbitReturnMapStats &stats)
    {
        if (center->_mp_size == 0 && radius.IsZero())
            return true;
        const auto fail = [&](const char *reason, ReturnMapErrorBound gap, ReturnMapErrorBound error) {
            stats.FailureBoundary = reason;
            stats.FailureErrorLog2 = error.Log2();
            stats.FailureGapLog2 = gap.Log2();
            return false;
        };
        const bool narrow =
            format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32;
        const bool native =
            format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Native64;
        const int digits =
            narrow ? std::numeric_limits<float>::digits : std::numeric_limits<double>::digits;
        const int64_t minSpacing = (narrow ? std::numeric_limits<float>::min_exponent
                                           : std::numeric_limits<double>::min_exponent) -
                                   digits;
        const auto leading = RefOrbitPublication::ReadLeadingBits(center);
        const auto exponent = leading.Exponent;
        if ((!native && exponent < MinimumHdrExponent) ||
            exponent < std::numeric_limits<int32_t>::min() + digits ||
            exponent >= std::numeric_limits<int32_t>::max())
            return fail("exponent range", ReturnMapErrorBound::FromMpfLower(center), radius);

        HDRFloat<double> sample;
        switch (format) {
            case RefOrbitSampleFormat::Hdr32:
                sample = HDRFloat<double>{ProjectRefOrbitSample<HDRFloat<float>>(center).Published};
                break;
            case RefOrbitSampleFormat::Hdr64:
                sample = ProjectRefOrbitSample<HDRFloat<double>>(center).Published;
                break;
            case RefOrbitSampleFormat::Native32:
                sample = HDRFloat<double>{
                    0, static_cast<double>(ProjectRefOrbitSample<float>(center).Published)};
                break;
            case RefOrbitSampleFormat::Native64:
                sample = HDRFloat<double>{0, ProjectRefOrbitSample<double>(center).Published};
                break;
        }
        if (center->_mp_size &&
            Interior(leading.Window, exponent, center->_mp_size < 0, format, sample, radius)) {
            // log2(8/5) > 1/2. Report a conservative lower bound.
            stats.MinimumHeadroom = std::min(stats.MinimumHeadroom, 0.5);
            return true;
        }
        const auto magnitude =
            center->_mp_size ? ReturnMapErrorBound::FromMpfLower(center) : ReturnMapErrorBound{};
        if (!ReturnMapErrorBound::Less(radius, magnitude) &&
            (!native || !ReturnMapErrorBound::Less(radius, ReturnMapErrorBound::PowerOfTwo(minSpacing))))
            return fail("zero crossing", magnitude, radius);
        const auto lower = ReturnMapErrorBound::PowerOfTwo(exponent - 1);
        const bool crosses =
            !ReturnMapErrorBound::Less(ReturnMapErrorBound::Add(lower, radius), magnitude);
        if (!std::isfinite(sample.getMantissa()) || (!native && !sample.getMantissa()))
            return fail("conversion range", magnitude, radius);
        // Native spacing stops shrinking at the least subnormal. A zero
        // produced by underflow still has to meet that same absolute bound.
        if (!sample.getMantissa()) {
            const auto distance = ReturnMapErrorBound::Add(
                radius,
                center->_mp_size ? ReturnMapErrorBound::FromMpfUpper(center) : ReturnMapErrorBound{});
            const auto unit = ReturnMapErrorBound::PowerOfTwo(minSpacing);
            return ReturnMapErrorBound::Less(distance, unit) || fail("native underflow", unit, distance);
        }
        // The emitted significand fits exactly in two MPIR limbs.
        sample.StoreToMpf(m_Scratch.Real());
        const auto rounding =
            ReturnMapErrorBound::SubtractError(center, m_Scratch.Real(), m_Scratch.Imag());
        mpf_sub(m_Scratch.Imag(), center, m_Scratch.Real());
        const auto distance = ReturnMapErrorBound::Add(
            radius,
            ReturnMapErrorBound::Add(rounding,
                                     m_Scratch.Imag()->_mp_size
                                         ? ReturnMapErrorBound::FromMpfUpper(m_Scratch.Imag())
                                         : ReturnMapErrorBound{}));
        const int64_t spacing = exponent - digits - int(crosses);
        const auto ulp =
            ReturnMapErrorBound::PowerOfTwo(native ? std::max(spacing, minSpacing) : spacing);
        if (!ReturnMapErrorBound::Less(distance, ulp))
            return fail("renderer ULP", ulp, distance);
        stats.MinimumHeadroom = std::min(stats.MinimumHeadroom, ulp.Log2() - distance.Log2());
        return true;
    }

private:
    ScopedMpirComplex m_Scratch;
};

constexpr uint32_t RefOrbitGpuLimbBits = 32;
constexpr uint32_t RefOrbitFitCeiling = HpShark::DirectConvolution::Policy::AutoMinimumBits;
constexpr size_t RefOrbitCaptureBatchSize =
    HpShark::HpSharkReferenceResults<HpShark::SharkParamsDbl1>::MaxOutputIters;

enum class RefOrbitProductRoute { Cpu, Direct, Transform };

// Already resident GPU work can contract to the smallest legal capture
// grid. A new CPU -> GPU transition uses the existing sustained crossover.
// This hysteresis uses only limb counts, never a clock or view identifier.
inline RefOrbitProductRoute
SelectRefOrbitProductRoute(uint32_t bits, bool resident)
{
    const auto limbs = (bits + RefOrbitGpuLimbBits - 1) / RefOrbitGpuLimbBits;
    if (resident ? limbs < HpShark::MinimumEffectiveLimbs(HpShark::MinSupportedLimbCount)
                 : bits < RefOrbitFitCeiling)
        return RefOrbitProductRoute::Cpu;
    return RefOrbitBackendPolicy::HybridProduct(limbs) == HpShark::OrbitProduct::Complete
               ? RefOrbitProductRoute::Direct
               : RefOrbitProductRoute::Transform;
}

// Compare the transform lengths available to the two grids, rather than
// rebuilding tables for every smaller limb count. The exact GPU planner
// still checks alignment, coefficient support and signed lift capacity.
inline uint32_t
RefOrbitTransformLength(uint32_t storage, uint32_t bits)
{
    uint32_t length = 4 * storage; // two 16-bit digits per limb, squared
    HpShark::DispatchByLimbCount<HpShark::SharkParamsDblFamily>(storage, [&]<class P>() {
        constexpr auto width = HpShark::NTT::ReferencePacking<P>::DigitBits;
        constexpr auto minimum = HpShark::NTT::ReferencePacking<P>::MinimumLength;
        if constexpr (minimum > HpShark::NTT::ReferencePacking<P>::WideThreshold &&
                      minimum <= HpShark::NTT::ReferencePacking<P>::DigitLengthLimit) {
            const auto digits =
                (bits + width - 1) / width + uint32_t(HpShark::NTT::ReferencePacking<P>::Balanced);
            if (2 * digits - 1 <= minimum && digits <= HpShark::NTT::ReferencePacking<P>::MaxDigits)
                length = minimum;
        }
    });
    return length;
}

// A later near-zero return can follow only a *part* of the original
// orbit. Track that prefix independently of the polynomial fit. Keep one
// issued pair per index (including earlier repeats) so restarting at any
// later return still takes a single lookup. The first differing pair is
// itself eligible to start the next run.
class RefOrbitProjectionPrefix {
public:
    size_t
    Size() const
    {
        return m_Words.Size();
    }

    size_t
    Bytes() const
    {
        return m_Words.Bytes();
    }

    RefOrbitSampleWords
    Get(size_t index) const
    {
        return m_Words.Get(index);
    }

    bool
    Active() const
    {
        return m_Anchor != 0;
    }

    RefOrbitSampleWords
    Expected() const
    {
        return Get(Size() - m_Anchor);
    }

    // Only at a proposed GPU downshift, look through the batch about
    // to run and the one it can queue. For G' = 1 + 2|Z|G the cumulative
    // product of 2|Z| predicts how much of the current gain can disappear.
    // Keep that many extra bits for a contraction inside either batch.
    // Never lower a request or increase it past the current grid here.
    // The forecast is optional. The running state, error and all restore
    // tests remain independent of whether the prefix actually continues.
    uint32_t
    GuardReduction(uint32_t requested, uint32_t active, uint64_t remaining) const
    {
        if (!Active() || requested >= active)
            return requested;
        const auto offset = Size() - m_Anchor;
        const auto history = m_Anchor - 1 - offset;
        const auto count = std::min<uint64_t>({remaining, history, 2 * RefOrbitCaptureBatchSize});
        auto factor = ReturnMapErrorBound::PowerOfTwo(0);
        int64_t extra = 0;
        for (size_t j = 0; j < count; ++j) {
            const auto word = Get(offset + j);
            const auto x = ReturnMapErrorBound::FromProjection(word.Real());
            const auto y = ReturnMapErrorBound::FromProjection(word.Imag());
            factor = ReturnMapErrorBound::Multiply(
                factor, ReturnMapErrorBound::Twice(ReturnMapErrorBound::Norm(x, y)));
            if (factor.IsZero() || !factor.IsFinite())
                return active;
            extra = std::max(extra, -factor.BinaryExponent());
            if (extra >= active - requested)
                return active;
        }
        return std::min(active, RoundToMpirLimbBits(requested + static_cast<uint32_t>(extra)));
    }

    // The source is frozen at the start of the run. Never accept a
    // prediction solely because its previous neighbors agreed. The caller
    // supplies either a newly checked word or a successful capture check.
    std::optional<size_t>
    Append(const RefOrbitSampleWords &word, ReturnMapErrorBound z, RefOrbitReturnMapStats &stats)
    {
        return Observe(word, z, stats, true);
    }

    // Preserve the logical prefix across an actual jump. A matched row
    // in this interval did not also require an ordinary GPU projection.
    void
    AppendJump(const RefOrbitSampleWords &word, ReturnMapErrorBound z, RefOrbitReturnMapStats &stats)
    {
        Observe(word, z, stats, false);
    }

private:
    std::optional<size_t>
    Observe(const RefOrbitSampleWords &word,
            ReturnMapErrorBound z,
            RefOrbitReturnMapStats &stats,
            bool ordinary)
    {
        const size_t index = Size() + 1;
        std::optional<size_t> source;
        if (Active() && word == Expected()) {
            const size_t length = index - m_Anchor;
            source = length - 1;
            stats.PrefixSamples += ordinary;
            if (length == 1)
                ++stats.PrefixRuns;
            if (length > stats.LongestPrefix) {
                stats.LongestPrefix = length;
                stats.LongestPrefixStart = m_Anchor;
            }
            if (length == m_Anchor - 1)
                m_Anchor = 0;
        } else {
            m_Anchor = 0;
        }
        m_Words.Append(word);
        if (!Active() && index >= MinimumReturnMapBlock && !z.IsZero() &&
            ReturnMapErrorBound::Less(z, ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth)))
            m_Anchor = index;
        return source;
    }

public:
    // Capture both components without constructing MPIR values. The
    // recurrence still advances at the selected width. Its own leading
    // words (never the lower precision template) bound the next error.
    static bool
    Check(const HpShark::CaptureWindow &window,
          size_t row,
          RefOrbitSampleFormat format,
          const RefOrbitSampleWords &word,
          ReturnMapErrorBound error,
          ReturnMapErrorBound &z)
    {
        if (window.Words < 2 || !window.Data)
            return false;
        const auto *data = window.Row(row);
        ReturnMapErrorBound x, y;
        if (!CheckComponent(data[0], data + window.Words, format, word.Real(), error, x) ||
            !CheckComponent(data[1], data + 2 * window.Words, format, word.Imag(), error, y))
            return false;
        z = ReturnMapErrorBound::Add(ReturnMapErrorBound::Norm(x, y), error);
        return InsideReturnMapDisk(z);
    }

private:
    static bool
    CheckComponent(uint32_t tag,
                   const uint32_t *top,
                   RefOrbitSampleFormat format,
                   const HDRFloat<double> &word,
                   ReturnMapErrorBound error,
                   ReturnMapErrorBound &upper)
    {
        const int32_t exponent = std::bit_cast<int32_t>(tag) >> 1;
        const uint64_t leading = (uint64_t(top[1]) << 32) | top[0];
        if (!(leading & RefOrbitPublication::Sign) ||
            exponent < HpShark::CaptureWindow::MinimumExponent ||
            exponent > HpShark::CaptureWindow::MaximumExponent)
            return false;

        if (!RefOrbitSampleEnvelope::Interior(leading, exponent, (tag & 1u) != 0, format, word, error))
            return false;
        upper = ReturnMapErrorBound::FromLeadingUpper(leading, exponent);
        return true;
    }

    ReturnMapScratchRows<RefOrbitSampleWords> m_Words;
    size_t m_Anchor{};
};

// Only the projected batch stays in host staging memory. A full-precision
// checkpoint is copied explicitly at a batch boundary. Both kernels present
// Z before the update, so a batch starting at i leaves the device at i+count.
// End markers do not carry that guarantee and must never become checkpoints.
class RefOrbitAdaptiveCapture {
public:
    static bool
    ValidSeed(mpf_srcptr value)
    {
        return mpf_sgn(value) == 0 ||
               (value->_mp_exp > HpShark::CaptureWindow::MinimumExponent / GMP_NUMB_BITS &&
                value->_mp_exp <= 1);
    }

    bool
    Start(RefOrbitGpuPlan gpu,
          mpf_srcptr cx,
          mpf_srcptr cy,
          const ScopedMpirComplex *state,
          uint32_t captureBits,
          bool sparse,
          bool forceDirect)
    {
        Stop();
        if (!HpShark::IsSupportedLimbCount(gpu.StorageLimbs) || !ValidSeed(cx) || !ValidSeed(cy) ||
            (state && (!ValidSeed(state->Real()) || !ValidSeed(state->Imag()))))
            return false;
        // Use whole MPIR limbs so a capture can be aligned with an exact
        // power-of-two shift. Only the low guard word can be discarded.
        m_Words = std::min(captureBits / RefOrbitGpuLimbBits, gpu.ActiveLimbs) & ~1u;
        if (!m_Words)
            return false;
        HpShark::DispatchByLimbCount<HpShark::SharkParamsDblFamily>(gpu.StorageLimbs, [&]<class P>() {
            auto x = std::make_unique<HpShark::HpSharkFloat<P>>();
            auto y = std::make_unique<HpShark::HpSharkFloat<P>>();
            x->MpfToHpGpu(cx, HpShark::InjectNoiseInLowOrder::Disable);
            y->MpfToHpGpu(cy, HpShark::InjectNoiseInLowOrder::Disable);
            HpShark::LaunchParams launch{0, 0};
            if constexpr (P::GlobalNumUint32 <= HpShark::DirectConvolution::MaxActive) {
                if (gpu.Arithmetic == HpShark::OrbitProduct::Complete) {
                    const auto plan =
                        HpShark::DirectConvolution::Session<P>::SelectCapture(gpu.ActiveLimbs);
                    if (plan.Blocks) {
                        launch.Arithmetic = HpShark::OrbitProduct::Complete;
                        m_Session.emplace<HpShark::DirectConvolution::Session<P>>(
                            launch, typename P::Float{0}, *x, *y, plan);
                    }
                }
            }
            if (!Active()) {
                if (forceDirect)
                    throw FractalSharkSeriousException(
                        "Insufficient cooperative capacity for Adaptive GPU Direct capture");
                gpu.Arithmetic = HpShark::OrbitProduct::Transform;
                launch.Arithmetic = gpu.Arithmetic;
                m_Session.emplace<HpShark::NTT::GpuOrbitSession<P>>(
                    launch, typename P::Float{0}, *x, *y, gpu.ActiveLimbs, nullptr);
            }
        });
        m_Gpu = gpu;
        if (state) {
            Visit([&](auto &session) {
                auto &endpoint = session.GetResults();
                // The constructor prepared tables and fixed addends from
                // the original c, independently of this resumed Z.
                endpoint.ZReal.MpfToHpGpu(state->Real(), HpShark::InjectNoiseInLowOrder::Disable);
                endpoint.ZImag.MpfToHpGpu(state->Imag(), HpShark::InjectNoiseInLowOrder::Disable);
                HpShark::RefOrbitArithmetic::UploadCaptureState(endpoint);
            });
        }
        // Capture complete MPIR limbs. A final unpaired GPU word, if
        // present, is included in the coordinate-local clip bound.
        m_AnchorWords = sparse ? (gpu.ActiveLimbs & ~1u) : 0;
        m_Buffer.resize(Window().Bytes(RefOrbitCaptureBatchSize) / sizeof(uint32_t));
        return true;
    }

    void
    Checkpoint(ScopedMpirComplex &out)
    {
        Visit([&](auto &session) {
            auto &state = session.GetResults();
            HpShark::RefOrbitArithmetic::DownloadCaptureState(state);
            // A batch can finish with more guard digits than the active
            // window. Preserve the whole bucket and allow a limb for the
            // exponent shift. A later widening must start at this same Z.
            out.SetWorkingBits(Storage() * RefOrbitGpuLimbBits + GMP_NUMB_BITS);
            state.ZReal.HpGpuToMpf(out.Real());
            state.ZImag.HpGpuToMpf(out.Imag());
        });
    }

    void
    Run(uint64_t first, uint64_t count, RefOrbitReturnMapStats &stats)
    {
        auto window = Window();
        m_First = first;
        Visit([&](auto &session) { m_Count = session.Capture(count, &window); });
        stats.GpuSamples += m_Count;
    }

    // While the CPU validates the current rows the GPU advances one more
    // batch on the same grid. Only that worker touches the session until
    // Wait. Readers keep using m_Buffer and the old indices in the meantime.
    void
    Queue(uint64_t count)
    {
        m_Spare.resize(m_Buffer.size());
        m_Pending.emplace(
            m_Workers,
            1,
            [this, count](size_t) {
                HpShark::CaptureWindow next{m_Spare.data(), m_Words, m_AnchorWords};
                Visit([&](auto &session) { m_Ready = session.Capture(count, &next); });
            },
            nullptr);
    }

    bool
    HasNext() const
    {
        return m_Pending.has_value() || m_Ready != 0;
    }

    void
    Wait(RefOrbitReturnMapStats &stats)
    {
        if (m_Pending) {
            m_Pending->Wait();
            m_Pending.reset();
            stats.GpuSamples += m_Ready;
        }
    }

    void
    Consume(RefOrbitReturnMapStats &stats)
    {
        Wait(stats);
        m_First = End();
        m_Count = std::exchange(m_Ready, 0);
        m_Buffer.swap(m_Spare);
    }

    uint64_t
    First() const
    {
        return m_First;
    }
    uint64_t
    End() const
    {
        return m_First + m_Count;
    }
    bool
    Active() const
    {
        return m_Session.index() != 0;
    }
    uint32_t
    Bits() const
    {
        return static_cast<uint32_t>(m_Gpu.WorkingBits());
    }
    uint32_t
    WindowBits() const
    {
        return m_Words * RefOrbitGpuLimbBits;
    }
    uint32_t
    Storage() const
    {
        return m_Gpu.StorageLimbs;
    }
    RefOrbitProductRoute
    Route() const
    {
        return m_Gpu.Arithmetic == HpShark::OrbitProduct::Transform ? RefOrbitProductRoute::Transform
                                                                    : RefOrbitProductRoute::Direct;
    }

    bool
    Match(uint64_t index,
          RefOrbitSampleFormat format,
          const RefOrbitSampleWords &word,
          ReturnMapErrorBound error,
          ReturnMapErrorBound &z)
    {
        return index >= First() && index < End() &&
               RefOrbitProjectionPrefix::Check(Window(), index - First(), format, word, error, z);
    }

    const char *
    Read(uint64_t index, ScopedMpirComplex &out, ReturnMapErrorBound &clipX, ReturnMapErrorBound &clipY)
    {
        if (index < First() || index >= End())
            throw FractalSharkSeriousException("Invalid hybrid capture cursor");
        const auto *row = Window().Row(index - m_First);
        out.SetWorkingBits(WindowBits() + GMP_NUMB_BITS);
        if (!DecodeComponent(out.Real(), row[0], row + 2, m_Words, clipX))
            return "real capture";
        if (!DecodeComponent(out.Imag(), row[1], row + 2 + m_Words, m_Words, clipY))
            return "imaginary capture";
        return nullptr;
    }

    // Called only for a row already checked by the ordinary path. Never
    // import prefetched, rejected or out-of-range state as training data.
    bool
    ReadAnchor(uint64_t index, ScopedMpirComplex &out, ReturnMapErrorBound &radius) const
    {
        if (!m_AnchorWords || index < First() || index >= End() || index - First() != m_Buffer[0])
            return false;
        const auto *row = m_Buffer.data() + 2;
        ReturnMapErrorBound x, y;
        out.SetWorkingBits(m_AnchorWords * RefOrbitGpuLimbBits + GMP_NUMB_BITS);
        if (!DecodeComponent(out.Real(), row[0], row + 2, m_AnchorWords, x) ||
            !DecodeComponent(out.Imag(), row[1], row + 2 + m_AnchorWords, m_AnchorWords, y))
            return false;
        radius = ReturnMapErrorBound::Add(radius, ReturnMapErrorBound::Add(x, y));
        return radius.IsFinite();
    }

    void
    Stop()
    {
        if (m_Pending)
            throw FractalSharkSeriousException("Releasing an in-flight hybrid capture");
        m_Ready = 0;
        m_Session.emplace<std::monostate>();
        m_First = 0;
        m_Count = 0;
    }

private:
    template <class F>
    void
    Visit(F &&fn)
    {
        std::visit(
            [&](auto &session) {
                if constexpr (!std::is_same_v<std::decay_t<decltype(session)>, std::monostate>)
                    fn(session);
                else
                    throw FractalSharkSeriousException("Inactive hybrid capture");
            },
            m_Session);
    }

    HpShark::CaptureWindow
    Window()
    {
        return {m_Buffer.data(), m_Words, m_AnchorWords};
    }

    static bool
    DecodeComponent(
        mpf_ptr out, uint32_t tag, const uint32_t *words, uint32_t width, ReturnMapErrorBound &clip)
    {
        static_assert(std::endian::native == std::endian::little && GMP_NUMB_BITS == 64);
        // Zero has no leading bit. An all-zero row without its tag remains a stop marker.
        if (tag == HpShark::CaptureWindow::ZeroTag) {
            mpf_set_ui(out, 0);
            clip = {};
            return true;
        }
        const int exponent = std::bit_cast<int32_t>(tag) >> 1;
        if (!(words[width - 1] >> 31) || exponent < HpShark::CaptureWindow::MinimumExponent ||
            exponent > HpShark::CaptureWindow::MaximumExponent)
            return false;
        // Exact normalized dyadic import. The preceding allocation owns an
        // extra limb for the unaligned shift on either platform.
        const int n = static_cast<int>(width / 2);
        std::memcpy(out->_mp_d, words, width * sizeof(uint32_t));
        out->_mp_size = (tag & 1u) ? -n : n;
        out->_mp_exp = n;
        const int64_t shift = int64_t(width) * RefOrbitGpuLimbBits - exponent;
        mpf_div_2exp(out, out, static_cast<mp_bitcnt_t>(shift));
        clip = ReturnMapErrorBound::PowerOfTwo(-shift);
        return true;
    }

    std::variant<std::monostate,
                 HpShark::DirectConvolution::Session<HpShark::SharkParamsDbl1>,
                 HpShark::DirectConvolution::Session<HpShark::SharkParamsDbl2>,
                 HpShark::DirectConvolution::Session<HpShark::SharkParamsDbl3>,
                 HpShark::DirectConvolution::Session<HpShark::SharkParamsDbl4>,
                 HpShark::DirectConvolution::Session<HpShark::SharkParamsDbl5>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl1>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl2>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl3>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl4>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl5>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl6>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl7>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl8>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl9>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl10>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl11>,
                 HpShark::NTT::GpuOrbitSession<HpShark::SharkParamsDbl12>>
        m_Session;
    RefOrbitGpuPlan m_Gpu{};
    std::vector<uint32_t> m_Buffer;
    uint32_t m_Words{};
    uint32_t m_AnchorWords{};
    uint64_t m_First{};
    size_t m_Count{};
    std::vector<uint32_t> m_Spare;
    size_t m_Ready{};
    Platform::TaskWorkers m_Workers;
    // Last member so destruction joins before releasing either buffer or
    // the CUDA session, including when the consumer cancels or throws.
    std::optional<Platform::TaskWorkers::Batch> m_Pending;
};

} // namespace FractalShark
