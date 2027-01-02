#include "DirectConvolutionSession_cu.h"
#include "FeatureFinderObservations.h"
#include "RefOrbitRecurrence_cu.h"

namespace HpShark::DirectConvolution {
// This compiler budget leaves room for four 256-thread blocks in a 64-K
// register file. Launch planning checks actual residency at the active width.
constexpr int CaptureRegisterLimit = 64;

template <class P, class... Windows>
__global__ void
__maxnreg__(CaptureRegisterLimit)
    FeatureFinder(Endpoint<P> *state, Workspace *work, int active, int count, Windows... windows)
{
    extern __shared__ uint64_t scratch[];
    auto grid = cooperative_groups::this_grid();
    const bool leader = grid.thread_rank() == 0;
    if (leader) {
        state->Status = FeatureFinderPlanStatus::Ready;
        state->OutputIterCount = 0;
    }
    for (int step = 0; step < count; ++step) {
        auto &slot = step & 1 ? work->Odd : work->Even;
        if (leader)
            HpShark::RefOrbitArithmetic::UpdateD2<P>(state);
        Capture<P>(*state, slot, active);
        grid.sync();
        // Any observed step can terminate a batch. Clear inactive words
        // there too, so downloading a short endpoint never copies stale data.
        const int required = sizeof...(Windows) || step + 1 == count ? int(P::GlobalNumUint32) : active;
        CompleteStep<P>(grid, *state, *work, slot, active, required, scratch);
        if (leader)
            ++state->OutputIterCount;
        if constexpr (sizeof...(Windows) != 0) {
            if ((HpShark::RefOrbitArithmetic::ObserveFeatureFinder(*state, uint32_t(step), windows) ||
                 ...))
                break;
        }
    }
}

template <class P>
typename Session<P>::Plan
Session<P>::SelectHierarchicalFeatureFinder(uint32_t active)
requires(P::EnableFeatureFinder)
{
    auto plan =
        DeviceCapacity(active, reinterpret_cast<const void *>(FeatureFinder<P, FeatureFinderWindow>));
    plan.Blocks = ResidentBlocks(plan.Active, ReferenceConsumer::FeatureFinder, plan.Blocks);
    return plan;
}

template <class P>
void
Session<P>::AdvanceHierarchicalFeatureFinder(uint32_t count, FeatureFinderWindow window)
requires(P::EnableFeatureFinder)
{
    auto &s = *m_Storage;
    int steps = int(count);
    auto *device = s.Device.get();
    auto *work = s.Work.get();
    void *args[]{&device, &work, &s.Active, &steps, &window};
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaLaunchCooperativeKernel(s.Kernel, s.Blocks, Threads, args, s.Shared, nullptr),
        "cudaLaunchCooperativeKernel(Hierarchical Newton columns)");
    // The common capture owner waits for progress before reading any row.
}

// Let Z = X + iY and D = U + iV. Every block holds just two aligned
// operands in the same space later used by Finish. The two orbit roles
// share X, Y. The remaining roles form 2XU, -2YV, 2XV and 2YU.
template <class P>
__device__ inline InputPair
StageFeatureFinderPair(
    const Endpoint<P> &state, Snapshot &slot, FeatureFinderRole role, int active, uint64_t *scratch)
{
    const auto shifts = PlanInputs<P>(state, slot, active);
    const bool orbit = role == FeatureFinderRole::Real || role == FeatureFinderRole::Imag;
    const bool useY = role == FeatureFinderRole::YV || role == FeatureFinderRole::YU;
    const bool useV = role == FeatureFinderRole::YV || role == FeatureFinderRole::XV;
    const auto &left = useY ? state.ZImag : state.ZReal;
    const auto &right = orbit ? state.ZImag : (useV ? state.DzdcImag : state.DzdcReal);
    auto pair = StagePair(left,
                          right,
                          useY ? shifts.Y : shifts.X,
                          orbit ? shifts.Y : (useV ? shifts.Dy : shifts.Dx),
                          active,
                          shifts.Mode,
                          scratch);
    // The imaginary product path attaches the two signs after reduction.
    // Reversing one sign supplies the subtraction in the real derivative.
    if (role == FeatureFinderRole::YV)
        pair.YNegative = !pair.YNegative;
    return pair;
}

__device__ inline void
FormFeatureFinderColumns(
    Workspace &work, const InputPair &pair, FeatureFinderRole role, ColumnStripe stripe, int active)
{
    const int length = active + AlignmentWords;
    const int span = ColumnCount(active);
    if (role == FeatureFinderRole::Real) {
        for (int column = stripe.First; column < span; column += stripe.Step) {
            if (pair.Mode == Alignment::Common)
                Convolve<ReferenceConsumer::FeatureFinder, Component::Real, Alignment::Common>(
                    pair, work.Columns, work.Second, column, length);
            else
                Convolve<ReferenceConsumer::FeatureFinder, Component::Real, Alignment::Separate>(
                    pair, work.Columns, work.Second, column, length);
        }
        return;
    }

    // All five remaining products are doubled and signed. Each has a
    // single origin even when the two terms of a slope are far apart.
    const auto component = role == FeatureFinderRole::Imag ? Component::Imag
                           : role == FeatureFinderRole::XU || role == FeatureFinderRole::YV
                               ? Component::SlopeReal
                               : Component::SlopeImag;
    const bool second = role == FeatureFinderRole::YV || role == FeatureFinderRole::YU;
    auto *dest = (second ? work.Second : work.Columns) + int(component) * MaxColumns;
    for (int column = stripe.First; column < span; column += stripe.Step)
        Convolve<ReferenceConsumer::FeatureFinder, Component::Imag, Alignment::Common>(
            pair, dest, nullptr, column, length);
}

// Explicit comparison kernel. Each block stages its own two inputs, so
// no grid capture barrier or cross-block shared-memory access is needed.
template <class P>
__global__ void
FeatureFinderStaged(Endpoint<P> *state, Workspace *work, int active, int count)
{
    extern __shared__ uint64_t scratch[];
    auto grid = cooperative_groups::this_grid();
    const bool leader = grid.thread_rank() == 0;
    const auto role = FeatureFinderRole(blockIdx.x % FeatureFinderRoles);
    const auto stripe = FeatureFinderStripe(blockIdx.x, gridDim.x, threadIdx.x / Warp);
    auto &slot = work->Even;
    for (int step = 0; step < count; ++step) {
        if (leader)
            HpShark::RefOrbitArithmetic::UpdateD2<P>(state);
        const auto pair = StageFeatureFinderPair<P>(*state, slot, role, active, scratch);
        __syncthreads();
        FormFeatureFinderColumns(*work, pair, role, stripe, active);
        grid.sync(); // All reads of old Z,D and writes of columns and origins are complete.

        const bool last = step + 1 == count;
        const int required = last ? int(P::GlobalNumUint32) : active;
        if (pair.Mode == Alignment::Common)
            FinishComponents<P, Alignment::Common, true>(*state, *work, slot, active, required, scratch);
        else
            FinishComponents<P, Alignment::Separate, true>(
                *state, *work, slot, active, required, scratch);
        if (!last)
            grid.sync(); // Publish all four outputs before the next step reuses the slot.
    }
    // Newton has no in-kernel early stop. Kernel completion precedes
    // endpoint readback, including every block's final digit stores.
    if (leader) {
        state->Status = FeatureFinderPlanStatus::Ready;
        state->OutputIterCount = count;
    }
}

// The staged comparison assigns each of its six roles at least one
// block. Production Select never needs to query this kernel's occupancy.
template <class P>
typename Session<P>::Plan
Session<P>::SelectStagedFeatureFinder(uint32_t active)
requires(P::EnableFeatureFinder)
{
    auto plan = DeviceCapacity(active, reinterpret_cast<const void *>(FeatureFinderStaged<P>));
    plan.Blocks = StagedFeatureFinderBlocks(plan.Active, plan.Blocks);
    if (!plan.Blocks)
        throw FractalShark::FractalSharkSeriousException(
            "Insufficient cooperative capacity for staged Newton");
    return plan;
}

} // namespace HpShark::DirectConvolution

namespace HpShark {

template class HpShark::DirectConvolution::Session<SharkParamsFeatureFinder1>;
template class HpShark::DirectConvolution::Session<SharkParamsFeatureFinder2>;
template class HpShark::DirectConvolution::Session<SharkParamsFeatureFinder3>;
template class HpShark::DirectConvolution::Session<SharkParamsFeatureFinder4>;
template class HpShark::DirectConvolution::Session<SharkParamsFeatureFinder5>;

} // namespace HpShark
