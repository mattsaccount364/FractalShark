#pragma once

#include "DirectConvolutionSession.h"
#include "HybridArithmetic.h"
#include "KernelInvoke.h"
#include "RefOrbitBackendPolicy.h"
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
    Start(RefOrbitGpuPlan gpu, mpf_srcptr cx, mpf_srcptr cy, const Pair *state, uint32_t captureBits)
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
        m_Buffer.resize(2 * (m_Words + 1) * BatchSize);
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
                HpShark::CaptureWindow next{m_Spare.data(), m_Words};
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

    const char *
    Read(uint64_t index, Pair &out, RefOrbitErrorBound &clipX, RefOrbitErrorBound &clipY)
    {
        if (index < First() || index >= End())
            throw FractalSharkSeriousException("Invalid hybrid capture cursor");
        const auto *row = Window().Row(index - m_First);
        out.Target(WindowBits() + GMP_NUMB_BITS);
        if (!DecodeComponent(out.X, row[0], row + 2, clipX))
            return "real capture";
        if (!DecodeComponent(out.Y, row[1], row + 2 + m_Words, clipY))
            return "imaginary capture";
        return nullptr;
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
        return {m_Buffer.data(), m_Words};
    }

    bool
    DecodeComponent(mpf_ptr out, uint32_t tag, const uint32_t *words, RefOrbitErrorBound &clip) const
    {
        static_assert(std::endian::native == std::endian::little && GMP_NUMB_BITS == 64);
        const int exponent = std::bit_cast<int32_t>(tag) >> 1;
        if (!(words[m_Words - 1] >> 31) || exponent < HpShark::CaptureWindow::MinimumExponent ||
            exponent > HpShark::CaptureWindow::MaximumExponent)
            return false;
        // Exact normalized dyadic import. The preceding allocation owns an
        // extra limb for the unaligned shift on either platform.
        const int n = static_cast<int>(m_Words / 2);
        std::memcpy(out->_mp_d, words, m_Words * sizeof(uint32_t));
        out->_mp_size = (tag & 1u) ? -n : n;
        out->_mp_exp = n;
        const int64_t shift = int64_t(WindowBits()) - exponent;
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
