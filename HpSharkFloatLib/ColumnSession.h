#pragma once

#include "GpuPrecisionDispatch.h"
#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <memory>
#include <type_traits>

namespace HpShark::Columns {
// Through the last bucket whose carry pairs fit the portable
// 48-KiB dynamic shared-memory limit without an opt-in allocation.
constexpr int MaxActive = 4096;

// Prices are for the whole cooperative recurrence, including carry and
// synchronization. The slopes (ns per extra active word per step) round
// up the adverse direct-minus-transform rates in the transition bucket.
// Both solvers credit only 20 ms of avoided table preparation. Newton
// reserves the rest of its larger setup saving for possible table reuse.
struct Policy {
    static constexpr uint32_t AutoMinimumBits = 384u * 32u;
    static constexpr uint64_t SetupCreditNs = 20'000'000;
    struct Rate {
        uint32_t SustainedWords;
        uint32_t ExtraWordNs;
    };
    static constexpr Rate Render{2240, 16};
    static constexpr Rate Newton{2176, 48};

    static constexpr Product
    Select(ReferenceConsumer consumer, uint32_t active, uint64_t remaining, OrbitTables tables)
    {
        if (consumer == ReferenceConsumer::Diagnostic ||
            active < MinimumEffectiveLimbs(MinSupportedLimbCount) || active > MaxActive)
            return Product::Transform;
        const auto rate = consumer == ReferenceConsumer::Newton ? Newton : Render;
        if (active <= rate.SustainedWords)
            return Product::Complete;
        // The call may be a resumed solve. Never multiply a 64-bit
        // iteration budget by the price or count an already prepared table.
        const uint64_t extraNs = (active - rate.SustainedWords) * rate.ExtraWordNs;
        return tables == OrbitTables::Fresh && remaining <= (SetupCreditNs - 1) / extraNs
                   ? Product::Complete
                   : Product::Transform;
    }
};

struct Report {
    unsigned SeparateSteps;
    // Unsigned deltas remain defined across a 32-bit rollover.
    unsigned Repairs;
    unsigned Replays;
    unsigned GuardedSteps;
};

// A synchronous test-runner selection scoped to the thread evaluating a
// reference or a Newton refinement. The normal application never sets it.
class Trial {
    inline static thread_local Trial *s_Current{};
    Trial *m_Previous;

public:
    const Product Strategy;
    unsigned Transforms{};
    unsigned Sessions{};
    unsigned MaxWords{};
    uint64_t GuardedSteps{};
    uint64_t Repairs{};
    uint64_t SeparateSteps{};
    uint64_t Chunks{};
    explicit Trial(Product strategy) : m_Previous{s_Current}, Strategy{strategy} { s_Current = this; }
    ~Trial() { s_Current = m_Previous; }
    Trial(const Trial &) = delete;
    Trial &operator=(const Trial &) = delete;
    static Trial *
    Current()
    {
        return s_Current;
    }
};

template <class P>
using Endpoint =
    std::conditional_t<P::EnableNewtonRaphson, HpSharkNewtonResults<P>, HpSharkReferenceResults<P>>;

// Typed host interface for the two independent cooperative loops.
// Exponent separation and ambiguous high products are handled inside
// the original launch. Only completed checkpoints cross back to the host.
template <class P> class Session {
    struct Storage;
    std::unique_ptr<Storage> m_Storage;

public:
    // A zero-block plan means choose the transform before allocating
    // either engine. A positive plan belongs to this device and width.
    struct Plan {
        int Active{};
        int Blocks{};
        size_t Shared{};
        const void *Kernel{};
    };

private:
    static Plan Prepare(int active, Product strategy);

public:
    static Plan Select(uint32_t active, uint64_t remaining, OrbitTables tables, Product requested);
    Session(const HpShark::LaunchParams &launch,
            typename P::Float radius,
            const HpSharkFloat<P> &x,
            const HpSharkFloat<P> &y,
            const Plan &plan);
    // Forced direct-product comparisons in the CUDA test runner.
    Session(const HpShark::LaunchParams &launch,
            typename P::Float radius,
            const HpSharkFloat<P> &x,
            const HpSharkFloat<P> &y,
            int active,
            Product strategy);
    ~Session();
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;
    Endpoint<P> &GetResults();
    const Report &GetReport() const;
    bool Advance(uint64_t count);
    void InvokeRenderChunk(uint64_t count);
    // The compact endpoint has already been read back by Advance.
    void
    Publish()
    {
    }
};

} // namespace HpShark::Columns
