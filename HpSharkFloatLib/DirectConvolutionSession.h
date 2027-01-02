#pragma once

#include "Exceptions.h"
#include "GpuPrecisionDispatch.h"
#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <algorithm>
#include <memory>
#include <type_traits>

namespace HpShark {
struct FeatureFinderWindow;
}

namespace HpShark::DirectConvolution {
// Through the last bucket whose carry pairs fit the portable
// 48-KiB dynamic shared-memory limit without an opt-in allocation.
constexpr int MaxActive = 4096;
constexpr int AlignmentWords = 8;
constexpr int Warp = 32;
constexpr int Threads = 256;
constexpr int Warps = Threads / Warp;

// Newton updates the two components of Z and its complex derivative.
constexpr int FeatureFinderComponents = 4;
// The staged Newton kernel dedicates whole blocks to X^2 - Y^2, 2XY and
// the four signed products in 2 Z D. Each role only needs two inputs.
enum class FeatureFinderRole : int { Real, Imag, XU, YV, XV, YU, Count };
constexpr int FeatureFinderRoles = int(FeatureFinderRole::Count);

CUDA_CRAP_BOTH constexpr int
ColumnCount(int active)
{
    // Include the headroom for a shifted addend, carry and sign extension.
    return 2 * (active + AlignmentWords) + 4;
}

// Render warps alternate the low and high ends of the padded stream.
// The even and odd ranks cover disjoint halves of the columns.
CUDA_CRAP_BOTH constexpr int
RenderColumn(int index, int span)
{
    return index & 1 ? (span - 1 - index / 2) : index / 2;
}

struct ColumnStripe {
    int First;
    int Step;
};

// In Newton one group of warps produces all channels for a column. Distribute short
// outer columns and long central ones across a block's groups. Odd grid
// widths already alternate parity. For even widths, swap neighboring
// blocks on alternate stripes to spread the extra diagonal products.
// The swap permutes each stripe, including a partially occupied last one.
template <int channels>
CUDA_CRAP_BOTH constexpr ColumnStripe
Stripe(int block, int blocks, int warp)
{
    static_assert(Warps % channels == 0);
    const int group = warp / channels;
    const int owner = block ^ (group & ~blocks & 1);
    return {owner + group * blocks, (Warps / channels) * blocks};
}

// A device can have an uneven number of blocks per role. Interleaving
// roles assigns the remainder to the first roles without dropping columns.
CUDA_CRAP_BOTH constexpr ColumnStripe
FeatureFinderStripe(int block, int blocks, int warp)
{
    const int role = block % FeatureFinderRoles;
    const int roleBlocks = (blocks + FeatureFinderRoles - 1 - role) / FeatureFinderRoles;
    return Stripe<1>(block / FeatureFinderRoles, roleBlocks, warp);
}

constexpr int
StagedFeatureFinderBlocks(int active, int capacity)
{
    const int perRole = (ColumnCount(active) + Warps - 1) / Warps;
    const int blocks = std::min(capacity, FeatureFinderRoles * perRole);
    return blocks >= FeatureFinderRoles ? blocks : 0;
}

// A render warp produces both components. Newton needs four warps per
// column and enough threads to capture all aligned words before its first barrier.
constexpr int
ResidentBlocks(int active, ReferenceConsumer consumer, int capacity)
{
    const bool newton = consumer == ReferenceConsumer::FeatureFinder;
    const int work = ColumnCount(active) * (newton ? FeatureFinderComponents : 1);
    const int blocks = std::min(capacity, (work + Warps - 1) / Warps);
    if (newton)
        return blocks >= FeatureFinderComponents && blocks * Threads >= active + AlignmentWords ? blocks
                                                                                                : 0;
    return blocks >= 2 ? blocks : 0; // one carry block per component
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
    static constexpr Rate FeatureFinder{2176, 48};

    static constexpr OrbitProduct
    Select(ReferenceConsumer consumer, uint32_t active, uint64_t remaining, OrbitTables tables)
    {
        if (active < MinimumEffectiveLimbs(MinSupportedLimbCount) || active > MaxActive)
            return OrbitProduct::Transform;
        const auto rate = consumer == ReferenceConsumer::FeatureFinder ? FeatureFinder : Render;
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
using Endpoint = std::
    conditional_t<P::EnableFeatureFinder, HpSharkFeatureFinderResults<P>, HpSharkReferenceResults<P>>;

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
        bool Capture{};
    };

private:
    static Plan DeviceCapacity(uint32_t active, const void *kernel);

public:
    static Plan Select(uint32_t active, uint64_t remaining, OrbitTables tables, OrbitProduct requested);
    // Capture uses its own occupancy query. The CPU owns *all* stopping
    // decisions, including when it discards the unused end of a batch.
    // Capture returns the window count. Full endpoints stay on the
    // device until an explicit DownloadCaptureState at a batch boundary.
    static Plan SelectCapture(uint32_t active);
    size_t Capture(uint64_t count, CaptureWindow *output);

    // Separate cooperative launch shape for the observed Newton specialization.
    static Plan SelectHierarchicalFeatureFinder(uint32_t active)
    requires(P::EnableFeatureFinder);
    void AdvanceHierarchicalFeatureFinder(uint32_t count, FeatureFinderWindow window)
    requires(P::EnableFeatureFinder);

    // Only explicit Newton comparisons use the staged kernel.
    static Plan SelectStagedFeatureFinder(uint32_t active)
    requires(P::EnableFeatureFinder);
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

    // Clang and NVCC can mangle the requires clause differently. Keep this
    // wrapper visible to the caller so only unconstrained methods cross the CUDA boundary.
    void
    InvokeRenderChunk(uint64_t count)
    requires(!P::EnableFeatureFinder)
    {
        if (!Advance(count) && GetResults().PeriodicityStatus == PeriodicityResult::Continue)
            throw FractalShark::FractalSharkSeriousException("Column render failed to advance");
    }

    // The compact endpoint has already been read back by Advance.
    void
    Publish()
    {
    }
};

} // namespace HpShark::DirectConvolution
