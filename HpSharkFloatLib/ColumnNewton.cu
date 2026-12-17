#include "ColumnSession_cu.h"
#include "KernelHpSharkNewton_cu.h"

namespace HpShark::Columns {
template <class P>
__global__ void
Newton(Endpoint<P> *state, Workspace *work, int active, int count)
{
    extern __shared__ uint64_t scratch[];
    auto grid = cooperative_groups::this_grid();
    const bool leader = grid.thread_rank() == 0;
    if (leader) {
        state->Status = NewtonPlanStatus::Ready;
        state->OutputIterCount = 0;
    }
    for (int step = 0; step < count; ++step) {
        auto &slot = step & 1 ? work->Odd : work->Even;
        if (leader)
            OrbitArithmetic::NewtonDetail::UpdateD2<P>(state);
        Capture<P>(*state, slot, active);
        grid.sync();
        const int required = step + 1 == count ? int(P::GlobalNumUint32) : active;
        CompleteStep<P>(grid, *state, *work, slot, active, required, scratch);
        if (leader)
            ++state->OutputIterCount;
    }
}

} // namespace HpShark::Columns

template class HpShark::Columns::Session<SharkParamsNR1>;
template class HpShark::Columns::Session<SharkParamsNR2>;
template class HpShark::Columns::Session<SharkParamsNR3>;
template class HpShark::Columns::Session<SharkParamsNR4>;
template class HpShark::Columns::Session<SharkParamsNR5>;
