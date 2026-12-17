#include "ColumnSession_cu.h"
#include "KernelHpSharkReferenceOrbit_cu.h"

namespace HpShark::Columns {
// Keep the two recurrences separate. The render probe observes z before
// multiplication, and can request publication of the previous full state.
template <class P, Product Strategy>
__global__ void
Render(Endpoint<P> *state, Workspace *work, int active, int count)
{
    extern __shared__ uint64_t scratch[];
    auto grid = cooperative_groups::this_grid();
    const bool leader = grid.thread_rank() == 0;
    if (leader) {
        state->PeriodicityStatus = PeriodicityResult::Continue;
        state->OutputIterCount = 0;
    }
    for (int step = 0; step < count; ++step) {
        auto &slot = step & 1 ? work->Odd : work->Even;
        if (leader)
            OrbitArithmetic::ReferenceDetail::CheckPeriodicity<P>(state, step);
        Capture<P>(*state, slot, active);
        grid.sync();
        if (state->PeriodicityStatus != PeriodicityResult::Continue) {
            // The probe read only the two certified most significant words.
            // Recreate the entire checkpoint without running the probe twice.
            if (step && (active < P::GlobalNumUint32 || Skip<Strategy>(active, active))) {
                auto &previous = step & 1 ? work->Even : work->Odd;
                CompleteStep<P>(grid, *state, *work, previous, active, P::GlobalNumUint32, scratch);
                if (leader)
                    ++work->Counters.Replays;
            }
            return;
        }
        Advance<P, Strategy>(grid, *state, *work, slot, active, step + 1 == count, scratch);
        if (leader)
            ++state->OutputIterCount;
    }
}

} // namespace HpShark::Columns

template class HpShark::Columns::Session<SharkParams1>;
template class HpShark::Columns::Session<SharkParams2>;
template class HpShark::Columns::Session<SharkParams3>;
template class HpShark::Columns::Session<SharkParams4>;
template class HpShark::Columns::Session<SharkParams5>;
template class HpShark::Columns::Session<SharkParamsDbl1>;
template class HpShark::Columns::Session<SharkParamsDbl2>;
template class HpShark::Columns::Session<SharkParamsDbl3>;
template class HpShark::Columns::Session<SharkParamsDbl4>;
template class HpShark::Columns::Session<SharkParamsDbl5>;
template class HpShark::Columns::Session<SharkParamsDbf1>;
template class HpShark::Columns::Session<SharkParamsDbf2>;
template class HpShark::Columns::Session<SharkParamsDbf3>;
template class HpShark::Columns::Session<SharkParamsDbf4>;
template class HpShark::Columns::Session<SharkParamsDbf5>;
