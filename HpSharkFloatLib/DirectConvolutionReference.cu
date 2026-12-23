#include "DirectConvolutionSession_cu.h"
#include "OrbitRecurrence_cu.h"

namespace HpShark::DirectConvolution {
// The original three-barrier schedule remains selectable for direct comparisons.
template <class P>
__global__ void
RenderLegacy(Endpoint<P> *state, Workspace *work, int active, int count)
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
            HpShark::OrbitArithmetic::CheckPeriodicity<P>(state, step);
        Capture<P>(*state, slot, active);
        grid.sync();
        // All capture reads are complete. Both an ordinary convolution
        // and a terminal checkpoint replay synchronize before replacing Z.
        if constexpr (HpSharkReferenceResults<P>::PublishesBinary64) {
            if (HpShark::OrbitArithmetic::OwnsPublication())
                HpShark::OrbitArithmetic::RepairPublication(state, step);
        }
        if (state->PeriodicityStatus != PeriodicityResult::Continue) {
            // The probe read only the two most significant words.
            // Recreate the entire checkpoint without running the probe twice.
            if (step && active < P::GlobalNumUint32) {
                auto &previous = step & 1 ? work->Even : work->Odd;
                CompleteStep<P>(grid, *state, *work, previous, active, P::GlobalNumUint32, scratch);
            }
            return;
        }
        const int required = step + 1 == count ? int(P::GlobalNumUint32) : active;
        CompleteStep<P>(grid, *state, *work, slot, active, required, scratch);
        if (leader)
            ++state->OutputIterCount;
    }
}

// The two carry blocks read the same origin that was used to form the
// selected column pair. A stop can select the other pair, whose alignment
// may differ from that of the speculative product just discarded.
template <class P, Alignment mode>
__device__ inline void
FinishRender(Endpoint<P> &state,
             Workspace &work,
             const Snapshot &slot,
             int firstStream,
             int active,
             int required,
             ConstantWindow addend,
             uint64_t *scratch)
{
    const bool real = blockIdx.x == 0;
    Finish<P, mode>(Component(blockIdx.x),
                    slot,
                    firstStream + int(blockIdx.x),
                    work,
                    active,
                    required,
                    2 * slot.StateExponent,
                    real ? &state.CReal : &state.CImag,
                    addend,
                    real ? state.ZReal : state.ZImag,
                    scratch);
}

template <class P, DirectLayout layout>
__global__ void
Render(
    Endpoint<P> *state, Workspace *work, int active, int count, ConstantWindow real, ConstantWindow imag)
{
    extern __shared__ uint64_t scratch[];
    constexpr int components = 2;
    constexpr int channels = P::template Direct<layout>::WarpsPerColumn;
    constexpr int storage = P::GlobalNumUint32;
    auto grid = cooperative_groups::this_grid();
    const bool leader = grid.thread_rank() == 0;
    if (leader) {
        state->PeriodicityStatus = PeriodicityResult::Continue;
        state->OutputIterCount = 0;
    }
    for (int step = 0; step < count; ++step) {
        if (leader)
            HpShark::OrbitArithmetic::CheckPeriodicity<P>(state, step);
        const int bank = step & 1;
        auto &slot = bank ? work->Odd : work->Even;
        const auto inputs = StageInputs<P>(*state, slot, active, scratch, real, imag);

        // Only block zero needs the provisional sample for warp-one repair.
        // On entry an immediate stop has no preceding product, so publish
        // the decision to the full grid before doing any multiplication.
        if (step == 0)
            grid.sync();
        else
            __syncthreads();
        if constexpr (HpSharkReferenceResults<P>::PublishesBinary64) {
            if (HpShark::OrbitArithmetic::OwnsPublication())
                HpShark::OrbitArithmetic::RepairPublication(state, step);
        }
        if (step == 0 && state->PeriodicityStatus != PeriodicityResult::Continue)
            return;

        // All blocks still see the old Z. Later probes may stop, but no
        // block acts on their status until the product barrier publishes
        // it together with the columns and the saved origin.
        if (inputs.Mode == Alignment::Common)
            FormColumns<channels, Alignment::Common>(*work, inputs, active, bank * components);
        else
            FormColumns<channels, Alignment::Separate>(*work, inputs, active, bank * components);
        grid.sync();

        const bool stopped = state->PeriodicityStatus != PeriodicityResult::Continue;
        const bool last = stopped || step + 1 == count;
        if (blockIdx.x < components && (!stopped || active < storage)) {
            // A stopping probe has already counted its sample. Complete
            // the preceding partial result from its intact columns without
            // a second convolution, derivative update or iteration credit.
            const int selected = stopped ? 1 - bank : bank;
            const auto &source = selected ? work->Odd : work->Even;
            const int required = last ? storage : active;
            const auto addend = blockIdx.x == 0 ? real : imag;
            if (source.Mode == Alignment::Common)
                FinishRender<P, Alignment::Common>(
                    *state, *work, source, selected * components, active, required, addend, scratch);
            else
                FinishRender<P, Alignment::Separate>(
                    *state, *work, source, selected * components, active, required, addend, scratch);
        }
        if (leader && !stopped)
            ++state->OutputIterCount;
        if (last)
            return;  // Kernel completion orders the host's checkpoint copy.
        grid.sync(); // Both normalized components must be visible to the next probe and every block.
    }
}

} // namespace HpShark::DirectConvolution

template class HpShark::DirectConvolution::Session<SharkParams1>;
template class HpShark::DirectConvolution::Session<SharkParams2>;
template class HpShark::DirectConvolution::Session<SharkParams3>;
template class HpShark::DirectConvolution::Session<SharkParams4>;
template class HpShark::DirectConvolution::Session<SharkParams5>;
template class HpShark::DirectConvolution::Session<SharkParamsDbl1>;
template class HpShark::DirectConvolution::Session<SharkParamsDbl2>;
template class HpShark::DirectConvolution::Session<SharkParamsDbl3>;
template class HpShark::DirectConvolution::Session<SharkParamsDbl4>;
template class HpShark::DirectConvolution::Session<SharkParamsDbl5>;
template class HpShark::DirectConvolution::Session<SharkParamsDbf1>;
template class HpShark::DirectConvolution::Session<SharkParamsDbf2>;
template class HpShark::DirectConvolution::Session<SharkParamsDbf3>;
template class HpShark::DirectConvolution::Session<SharkParamsDbf4>;
template class HpShark::DirectConvolution::Session<SharkParamsDbf5>;
