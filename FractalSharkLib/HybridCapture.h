#pragma once

#include "DirectConvolutionSession.h"
#include "KernelInvoke.h"
#include "OrbitStorageWords.h"
#include "RefOrbitBackendPolicy.h"
#include "ReturnMapArithmetic.h"
#include "TaskWorkers.h"

#include <algorithm>
#include <bit>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace FractalShark::ReturnMap {

constexpr uint32_t GpuLimbBits = 32;
constexpr uint32_t FitCeiling = HpShark::DirectConvolution::Policy::AutoMinimumBits;
constexpr size_t BatchSize = HpShark::HpSharkReferenceResults<HpShark::SharkParamsDbl1>::MaxOutputIters;

enum class ProductRoute { Cpu, Direct, Transform };

// Already resident GPU work can contract to the smallest legal capture
// grid. A new CPU -> GPU transition uses the existing sustained crossover.
// This hysteresis uses only limb counts, never a clock or view identifier.
inline ProductRoute
RouteForBits(uint32_t bits, bool resident)
{
    const auto limbs = (bits + GpuLimbBits - 1) / GpuLimbBits;
    if (resident ? limbs < HpShark::MinimumEffectiveLimbs(HpShark::MinSupportedLimbCount)
                 : bits < FitCeiling)
        return ProductRoute::Cpu;
    return RefOrbitBackendPolicy::HybridProduct(limbs) == HpShark::OrbitProduct::Complete
               ? ProductRoute::Direct
               : ProductRoute::Transform;
}

// Compare the transform lengths available to the two grids, rather than
// rebuilding tables for every smaller limb count. The exact GPU planner
// still checks alignment, coefficient support and signed lift capacity.
inline uint32_t
TransformLength(uint32_t storage, uint32_t bits)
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
class ProjectionPrefix {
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

    OrbitStorage::Blocks::Sample
    Get(size_t index) const
    {
        return m_Words.Get(index);
    }

    bool
    Active() const
    {
        return m_Anchor != 0;
    }

    OrbitStorage::Blocks::Sample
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
        const auto count = std::min<uint64_t>({remaining, history, 2 * BatchSize});
        auto factor = RefOrbitErrorBound::PowerOfTwo(0);
        int64_t extra = 0;
        for (size_t j = 0; j < count; ++j) {
            const auto word = Get(offset + j);
            const auto x = RefOrbitErrorBound::FromProjection(word.X, word.Ex);
            const auto y = RefOrbitErrorBound::FromProjection(word.Y, word.Ey);
            factor = Product(factor, Twice(RefOrbitErrorBound::Norm(x, y)));
            if (factor.IsZero() || !factor.IsFinite())
                return active;
            extra = std::max(extra, -factor.BinaryExponent());
            if (extra >= active - requested)
                return active;
        }
        return std::min(active, WholeLimbs(requested + static_cast<uint32_t>(extra)));
    }

    // The source is frozen at the start of the run. Never accept a
    // prediction solely because its previous neighbors agreed. The caller
    // supplies either a newly checked word or a successful capture check.
    std::optional<size_t>
    Append(const OrbitStorage::Blocks::Sample &word, RefOrbitErrorBound z, RefOrbitReturnMapStats &stats)
    {
        return Observe(word, z, stats, true);
    }

    // Preserve the logical prefix across an actual jump. A matched row
    // in this interval did not also require an ordinary GPU projection.
    void
    AppendJump(const OrbitStorage::Blocks::Sample &word,
               RefOrbitErrorBound z,
               RefOrbitReturnMapStats &stats)
    {
        Observe(word, z, stats, false);
    }

private:
    std::optional<size_t>
    Observe(const OrbitStorage::Blocks::Sample &word,
            RefOrbitErrorBound z,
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
        if (!Active() && index >= MinimumBlock && !z.IsZero() &&
            RefOrbitErrorBound::Less(z, RefOrbitErrorBound::PowerOfTwo(-MinimumDepth)))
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
          const OrbitStorage::Blocks::Sample &word,
          RefOrbitErrorBound error,
          RefOrbitErrorBound &z)
    {
        if (window.Words < 2 || !window.Data)
            return false;
        const auto *data = window.Row(row);
        RefOrbitErrorBound x, y;
        if (!CheckComponent(data[0], data + window.Words, format, word.X, word.Ex, error, x) ||
            !CheckComponent(data[1], data + 2 * window.Words, format, word.Y, word.Ey, error, y))
            return false;
        z = Sum(RefOrbitErrorBound::Norm(x, y), error);
        return Inside(z);
    }

private:
    static bool
    CheckComponent(uint32_t tag,
                   const uint32_t *top,
                   RefOrbitSampleFormat format,
                   double word,
                   int32_t scale,
                   RefOrbitErrorBound error,
                   RefOrbitErrorBound &upper)
    {
        const int32_t exponent = std::bit_cast<int32_t>(tag) >> 1;
        const uint64_t leading = (uint64_t(top[1]) << 32) | top[0];
        if (!(leading & OrbitPublication::Sign) || exponent < HpShark::CaptureWindow::MinimumExponent ||
            exponent > HpShark::CaptureWindow::MaximumExponent)
            return false;

        const bool single =
            format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32;
        const int digits =
            single ? std::numeric_limits<float>::digits : std::numeric_limits<double>::digits;
        const auto raw = std::bit_cast<uint64_t>(word);
        const auto field =
            static_cast<int>((raw & ~OrbitPublication::Sign) >> OrbitPublication::FractionBits);
        if ((raw >> 63) != (tag & 1u) || !field || field == 2 * OrbitPublication::Bias + 1 ||
            int64_t(scale) + field - OrbitPublication::Bias + 1 != exponent)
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
        // the finite ST value in the same binade and within 5/8 ULP.
        const uint64_t unit = uint64_t{1} << (64 - digits);
        const uint64_t expected =
            OrbitPublication::Sign | ((raw & OrbitPublication::Fraction) << OrbitPublication::GuardBits);
        if (expected == OrbitPublication::Sign || (expected & (unit - 1)) != 0)
            return false;
        const auto distance = leading < expected ? expected - leading : leading - expected;
        const auto guard = single ? uint64_t{1} << OrbitPublication::GuardBits : 0;
        if (distance >= unit / 2 - guard ||
            !RefOrbitErrorBound::Less(error,
                                      RefOrbitErrorBound::PowerOfTwo(int64_t(exponent) - digits - 3)))
            return false;
        upper = RefOrbitErrorBound::FromLeadingUpper(leading, exponent);
        return true;
    }

    ScratchRows<OrbitStorage::Blocks::Sample> m_Words;
    size_t m_Anchor{};
};

// Only the projected batch stays in host staging memory. A full-precision
// checkpoint is copied explicitly at a batch boundary. Both kernels present
// Z before the update, so a batch starting at i leaves the device at i+count.
// End markers do not carry that guarantee and must never become checkpoints.
class Capture {
public:
    static bool
    ValidSeed(mpf_srcptr value)
    {
        return mpf_sgn(value) != 0 &&
               value->_mp_exp > HpShark::CaptureWindow::MinimumExponent / GMP_NUMB_BITS &&
               value->_mp_exp <= 1;
    }

    bool
    Start(RefOrbitGpuPlan gpu,
          mpf_srcptr cx,
          mpf_srcptr cy,
          const Pair *state,
          uint32_t captureBits,
          bool sparse,
          bool forceDirect)
    {
        Stop();
        if (!HpShark::IsSupportedLimbCount(gpu.StorageLimbs) || !ValidSeed(cx) || !ValidSeed(cy) ||
            (state && (!ValidSeed(state->X) || !ValidSeed(state->Y))))
            return false;
        // Use whole MPIR limbs so a capture can be aligned with an exact
        // power-of-two shift. Only the low guard word can be discarded.
        m_Words = std::min(captureBits / GpuLimbBits, gpu.ActiveLimbs) & ~1u;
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
                endpoint.ZReal.MpfToHpGpu(state->X, HpShark::InjectNoiseInLowOrder::Disable);
                endpoint.ZImag.MpfToHpGpu(state->Y, HpShark::InjectNoiseInLowOrder::Disable);
                HpShark::OrbitArithmetic::UploadCaptureState(endpoint);
            });
        }
        // Capture complete MPIR limbs. A final unpaired GPU word, if
        // present, is included in the coordinate-local clip bound.
        m_AnchorWords = sparse ? (gpu.ActiveLimbs & ~1u) : 0;
        m_Buffer.resize(Window().Bytes(BatchSize) / sizeof(uint32_t));
        return true;
    }

    void
    Checkpoint(Pair &out)
    {
        Visit([&](auto &session) {
            auto &state = session.GetResults();
            HpShark::OrbitArithmetic::DownloadCaptureState(state);
            // A batch can finish with more guard digits than the active
            // window. Preserve the whole bucket and allow a limb for the
            // exponent shift. A later widening must start at this same Z.
            out.Target(Storage() * GpuLimbBits + GMP_NUMB_BITS);
            state.ZReal.HpGpuToMpf(out.X);
            state.ZImag.HpGpuToMpf(out.Y);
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
        return m_Words * GpuLimbBits;
    }
    uint32_t
    Storage() const
    {
        return m_Gpu.StorageLimbs;
    }
    ProductRoute
    Route() const
    {
        return m_Gpu.Arithmetic == HpShark::OrbitProduct::Transform ? ProductRoute::Transform
                                                                    : ProductRoute::Direct;
    }

    bool
    Match(uint64_t index,
          RefOrbitSampleFormat format,
          const OrbitStorage::Blocks::Sample &word,
          RefOrbitErrorBound error,
          RefOrbitErrorBound &z)
    {
        return index >= First() && index < End() &&
               ProjectionPrefix::Check(Window(), index - First(), format, word, error, z);
    }

    const char *
    Read(uint64_t index, Pair &out, RefOrbitErrorBound &clipX, RefOrbitErrorBound &clipY)
    {
        if (index < First() || index >= End())
            throw FractalSharkSeriousException("Invalid hybrid capture cursor");
        const auto *row = Window().Row(index - m_First);
        out.Target(WindowBits() + GMP_NUMB_BITS);
        if (!DecodeComponent(out.X, row[0], row + 2, m_Words, clipX))
            return "real capture";
        if (!DecodeComponent(out.Y, row[1], row + 2 + m_Words, m_Words, clipY))
            return "imaginary capture";
        return nullptr;
    }

    // Called only for a row already checked by the ordinary path. Never
    // import prefetched, rejected or out-of-range state as training data.
    bool
    ReadAnchor(uint64_t index, Pair &out, RefOrbitErrorBound &radius) const
    {
        if (!m_AnchorWords || index < First() || index >= End() || index - First() != m_Buffer[0])
            return false;
        const auto *row = m_Buffer.data() + 2;
        RefOrbitErrorBound x, y;
        out.Target(m_AnchorWords * GpuLimbBits + GMP_NUMB_BITS);
        if (!DecodeComponent(out.X, row[0], row + 2, m_AnchorWords, x) ||
            !DecodeComponent(out.Y, row[1], row + 2 + m_AnchorWords, m_AnchorWords, y))
            return false;
        radius = Sum(radius, Sum(x, y));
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
        mpf_ptr out, uint32_t tag, const uint32_t *words, uint32_t width, RefOrbitErrorBound &clip)
    {
        static_assert(std::endian::native == std::endian::little && GMP_NUMB_BITS == 64);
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
        const int64_t shift = int64_t(width) * GpuLimbBits - exponent;
        mpf_div_2exp(out, out, static_cast<mp_bitcnt_t>(shift));
        clip = RefOrbitErrorBound::PowerOfTwo(-shift);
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

} // namespace FractalShark::ReturnMap
