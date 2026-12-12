#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace FractalShark {

// Each component is an exact integer times a power of two. Limbs are
// least-significant first. Capture copies values while the renderer owns them.
struct CpuTraceNumber {
    std::vector<uint64_t> m_Limbs;
    int64_t m_Exponent{};
    bool m_Negative{};
    bool m_Finite{true};

    template <class T>
    static CpuTraceNumber
    Capture(const T &value)
    {
        if constexpr (requires {
                          value.getMantissa();
                          value.getExp();
                      }) {
            auto number = Capture(value.getMantissa());
            if (!number.m_Limbs.empty()) {
                number.m_Exponent += value.getExp();
            }
            return number;
        } else {
            static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
            using Bits = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
            constexpr int fractionBits = std::numeric_limits<T>::digits - 1;
            constexpr int exponentBits = std::numeric_limits<Bits>::digits - fractionBits - 1;
            constexpr Bits exponentMask = (Bits{1} << exponentBits) - 1;
            constexpr Bits fractionMask = (Bits{1} << fractionBits) - 1;
            constexpr int bias = (1 << (exponentBits - 1)) - 1;
            const Bits bits = std::bit_cast<Bits>(value);
            const Bits biased = (bits >> fractionBits) & exponentMask;
            const Bits fraction = bits & fractionMask;
            if (biased == exponentMask) {
                CpuTraceNumber number;
                number.m_Finite = false;
                return number;
            }
            if (biased == 0 && fraction == 0) {
                return {};
            }
            const uint64_t mantissa = biased == 0 ? fraction : fraction | (Bits{1} << fractionBits);
            const int exponent = (biased == 0 ? 1 : static_cast<int>(biased)) - bias - fractionBits;
            return {{mantissa}, exponent, (bits >> (fractionBits + exponentBits)) != 0, true};
        }
    }
};

struct CpuTraceComplex {
    CpuTraceNumber m_Real;
    CpuTraceNumber m_Imag;

    template <class T>
    static CpuTraceComplex
    Capture(const T &value)
    {
        return {CpuTraceNumber::Capture(value.getRe()), CpuTraceNumber::Capture(value.getIm())};
    }
};

struct CpuTraceRow {
    uint64_t m_Length{};
    uint64_t m_Fallback{};
    CpuTraceComplex m_Reference;
    CpuTraceComplex m_ZCoeff;
    CpuTraceComplex m_CCoeff;
    CpuTraceNumber m_Threshold;
    CpuTraceNumber m_OffsetThreshold;
};

struct CpuTraceStage {
    CpuTraceNumber m_Threshold;
    std::vector<CpuTraceRow> m_Rows;
};

// Retain the displacement before reconstruction, which can absorb a tiny delta.
struct CpuTraceLaState {
    CpuTraceComplex m_Incoming;
    CpuTraceComplex m_Prepared;
    CpuTraceComplex m_Output;
    CpuTraceComplex m_Carried;
    bool m_Reset{};
};

struct CpuTraceEvent {
    enum class Kind { Scalar, LA, AT, BLA };

    Kind m_Kind{};
    uint64_t m_Begin{};
    uint64_t m_Length{};
    uint64_t m_Reference{};
    uint64_t m_Stage{};
    uint64_t m_Slot{};
    CpuTraceComplex m_Value;
    std::optional<CpuTraceLaState> m_La;
    CpuTraceNumber m_Magnitude;
    bool m_HasMagnitude{};
    bool m_Escaped{};
};

struct CpuTracePixel {
    CpuTraceComplex m_Offset;
    std::vector<CpuTraceEvent> m_Events;
    uint64_t m_Count{};
    bool m_Escaped{};
    bool m_Complete{};
};

struct CpuTraceImport {
    struct Waypoint {
        uint64_t m_Index{};
        bool m_Rebase{};
    };

    std::vector<Waypoint> m_Waypoints;
    std::vector<uint64_t> m_Rebases;
    std::vector<std::optional<uint64_t>> m_Reads;
    std::vector<CpuTraceNumber> m_CorrectionDenominators;
    std::vector<CpuTraceComplex> m_FinalSamples;
};

struct CpuRenderTrace {
    uint64_t m_Columns{};
    uint64_t m_Rows{};
    uint64_t m_Limit{};
    CpuTraceComplex m_Min;
    CpuTraceComplex m_Max;
    CpuTraceComplex m_Anchor;
    std::vector<CpuTraceComplex> m_Reference;
    std::vector<CpuTraceStage> m_Stages;
    std::vector<CpuTracePixel> m_Pixels;
    std::optional<CpuTraceImport> m_Import;
};

// Installation is scoped to the initiating thread. The native dispatch reads
// it once and gives each render worker ownership of its own claimed rows.
class ScopedCpuRenderTrace {
public:
    explicit ScopedCpuRenderTrace(CpuRenderTrace &trace) : m_Previous{s_Trace} { s_Trace = &trace; }
    ~ScopedCpuRenderTrace() { s_Trace = m_Previous; }
    ScopedCpuRenderTrace(const ScopedCpuRenderTrace &) = delete;
    ScopedCpuRenderTrace &operator=(const ScopedCpuRenderTrace &) = delete;

    static CpuRenderTrace *
    Get()
    {
        return s_Trace;
    }

private:
    inline static thread_local CpuRenderTrace *s_Trace{};
    CpuRenderTrace *m_Previous;
};

struct CpuTraceJumpObserver {
    CpuTracePixel &m_Pixel;
    CpuTraceLaState m_State{};

    template <class Complex>
    void
    LaInput(const Complex &incoming, const Complex &prepared)
    {
        m_State.m_Incoming = CpuTraceComplex::Capture(incoming);
        m_State.m_Prepared = CpuTraceComplex::Capture(prepared);
    }

    template <class Complex>
    void
    LaOutput(const Complex &output, const Complex &value, bool reset)
    {
        auto &state = *m_Pixel.m_Events.back().m_La;
        state.m_Reset = reset;
        state.m_Output = CpuTraceComplex::Capture(output);
        state.m_Carried = CpuTraceComplex::Capture(reset ? value : output);
    }

    template <class Complex>
    void
    LaJump(uint64_t stage, uint64_t slot, uint64_t begin, uint64_t length, const Complex &value)
    {
        CpuTraceEvent event;
        event.m_Kind = CpuTraceEvent::Kind::LA;
        event.m_La = std::move(m_State);
        event.m_Begin = begin;
        event.m_Length = length;
        event.m_Stage = stage;
        event.m_Slot = slot;
        event.m_Value = CpuTraceComplex::Capture(value);
        m_Pixel.m_Events.push_back(std::move(event));
    }

    template <class Complex>
    void
    AtReturn(uint64_t begin, uint64_t length, const Complex &value)
    {
        CpuTraceEvent event;
        event.m_Kind = CpuTraceEvent::Kind::AT;
        event.m_Begin = begin;
        event.m_Length = length;
        event.m_Value = CpuTraceComplex::Capture(value);
        m_Pixel.m_Events.push_back(std::move(event));
    }
};

} // namespace FractalShark
