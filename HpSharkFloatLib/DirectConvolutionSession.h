#pragma once

#include "GpuPrecisionDispatch.h"
#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <algorithm>
#include <memory>
#include <type_traits>

namespace HpShark::DirectConvolution {
// Through the last bucket whose carry pairs fit the portable
// 48-KiB dynamic shared-memory limit without an opt-in allocation.
constexpr int MaxActive = 4096;
constexpr int AlignmentWords = 8;
constexpr int Warp = 32;
constexpr int Threads = 256;
constexpr int Warps = Threads / Warp;

constexpr int
ColumnCount(int active)
{
    // Include the headroom for a shifted addend, carry and sign extension.
    return 2 * (active + AlignmentWords) + 4;
}

// Occupancy is measured for the actual compiled kernel and dynamic shared allocation.
// Never launch more blocks than there are columns for the warps to produce.
constexpr int
ResidentBlocks(int active, int warpsPerColumn, int sms, int blocksPerSm)
{
    const int needed = (warpsPerColumn * ColumnCount(active) + Warps - 1) / Warps;
    const int blocks = std::min(sms * blocksPerSm, needed);
    return blocks >= 2 ? blocks : 0; // one carry block per component
}

constexpr DirectLayout
ChooseLayout(int active, int parallelBlocks, int pairedBlocks)
{
    // Once a single warp per column can keep as many useful warps busy as
    // the split kernel, retain the four input limbs for both products.
    // Exclude the empty high columns that only write padding zeros.
    const int products = 2 * (active + AlignmentWords) - 1;
    const int parallel = std::min(2 * products, parallelBlocks * Warps);
    const int paired = std::min(products, pairedBlocks * Warps);
    if (paired && paired >= parallel)
        return DirectLayout::Paired;
    return parallel ? DirectLayout::Parallel : DirectLayout::Automatic;
}

// Prices are for the whole cooperative recurrence, including carry and
// synchronization. The slopes (ns per extra active word per step) round
// up the adverse direct-minus-transform rates in the transition bucket.
// A fresh transform can avoid 40 ms of table preparation by using Direct.
// A compatible, already prepared Newton table receives no setup credit.
struct Policy {
    static constexpr uint32_t AutoMinimumBits = 384u * 32u;
    static constexpr uint64_t SetupCreditNs = 40'000'000;
    struct Rate {
        uint32_t SustainedWords;
        uint32_t ExtraWordNs;
    };
    static constexpr Rate Render{2240, 16};
    static constexpr Rate Newton{2176, 48};

    static constexpr OrbitProduct
    Select(ReferenceConsumer consumer, uint32_t active, uint64_t remaining, OrbitTables tables)
    {
        if (active < MinimumEffectiveLimbs(MinSupportedLimbCount) || active > MaxActive)
            return OrbitProduct::Transform;
        const auto rate = consumer == ReferenceConsumer::Newton ? Newton : Render;
        if (active <= rate.SustainedWords)
            return OrbitProduct::Complete;
        // The call may be a resumed solve. Never multiply a 64-bit
        // iteration budget by the price or count an already prepared table.
        const uint64_t extraNs = (active - rate.SustainedWords) * rate.ExtraWordNs;
        return tables == OrbitTables::Fresh && remaining <= (SetupCreditNs - 1) / extraNs
                   ? OrbitProduct::Complete
                   : OrbitProduct::Transform;
    }
};

template <class P>
using Endpoint =
    std::conditional_t<P::EnableNewtonRaphson, HpSharkNewtonResults<P>, HpSharkReferenceResults<P>>;

// Typed host interface for the two independent cooperative loops.
// Exponent separation stays inside the original launch. Only completed
// checkpoints cross back to the host.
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
        DirectLayout Layout{DirectLayout::Automatic};
    };

private:
    static Plan Prepare(int active, DirectLayout layout);

public:
    static Plan Select(uint32_t active,
                       uint64_t remaining,
                       OrbitTables tables,
                       OrbitProduct requested,
                       DirectLayout layout);
    Session(const HpShark::LaunchParams &launch,
            typename P::Float radius,
            const HpSharkFloat<P> &x,
            const HpSharkFloat<P> &y,
            const Plan &plan);
    ~Session();
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;
    Endpoint<P> &GetResults();
    bool Advance(uint64_t count);
    void InvokeRenderChunk(uint64_t count);
    // The compact endpoint has already been read back by Advance.
    void
    Publish()
    {
    }
};

} // namespace HpShark::DirectConvolution
