#include "DirectConvolutionSession_cu.h"
#include "RefOrbitRecurrence_cu.h"

namespace HpShark::DirectConvolution {
// The two carry blocks read the same origin that was used to form the
// selected column pair. A stop can select the other pair, whose alignment
// may differ from that of the speculative product just discarded.
template <class P, Alignment mode, bool capture>
__device__ inline void
FinishRender(Endpoint<P> &state,
             Workspace &work,
             const Snapshot &slot,
             int firstStream,
             int active,
             int origin,
             int required,
             ConstantWindow addend,
             uint64_t *scratch)
{
    const bool real = blockIdx.x == 0;
    Finish<P, mode, false, capture>(Component(blockIdx.x),
                                    slot,
                                    firstStream + int(blockIdx.x),
                                    work,
                                    active,
                                    required,
                                    origin,
                                    real ? &state.CReal : &state.CImag,
                                    addend,
                                    real ? state.ZReal : state.ZImag,
                                    scratch);
}

template <class P, bool capture>
__global__ void
Render(Endpoint<P> *state,
       Workspace *work,
       int active,
       int count,
       ConstantWindow real,
       ConstantWindow imag,
       CaptureWindow points)
{
    extern __shared__ uint64_t scratch[];
    constexpr int components = 2;
    constexpr int storage = P::GlobalNumUint32;
    auto grid = cooperative_groups::this_grid();
    const bool leader = grid.thread_rank() == 0;
    if (leader) {
        state->PeriodicityStatus = PeriodicityResult::Continue;
        state->OutputIterCount = capture ? count : 0;
    }
    for (int step = 0; step < count; ++step) {
        if constexpr (capture) {
            HpShark::RefOrbitArithmetic::CaptureLeadingPair(*state, points, step);
            // Z is immutable across the grid until the product barrier.
            // Every block sees the same end marker. A short capture has no
            // resumable endpoint, so no previous column bank needs repair.
            if (HpShark::RefOrbitArithmetic::EndCapture(*state)) {
                if (leader) {
                    state->OutputIterCount = step + 1;
                    state->PeriodicityStatus = PeriodicityResult::Escaped;
                }
                return;
            }
        } else if (leader) {
            HpShark::RefOrbitArithmetic::CheckPeriodicity<P>(state, step);
        }
        const int bank = capture ? 0 : (step & 1);
        auto &slot = bank ? work->Odd : work->Even;
        int origin;
        const auto inputs = StageInputs<capture, P>(*state, slot, active, scratch, real, imag, origin);

        // Only block zero needs the provisional sample for warp-one repair.
        // On entry an immediate stop has no preceding product, so publish
        // the decision to the full grid before doing any multiplication.
        if (!capture && step == 0)
            grid.sync();
        else
            __syncthreads();
        if constexpr (!capture && HpSharkReferenceResults<P>::PublishesBinary64) {
            if (HpShark::RefOrbitArithmetic::OwnsPublication())
                HpShark::RefOrbitArithmetic::RepairPublication(state, step);
        }
        if (!capture && step == 0 && state->PeriodicityStatus != PeriodicityResult::Continue)
            return;

        // All blocks still see the old Z. Later probes may stop, but no
        // block acts on their status until the product barrier publishes
        // it together with the columns and the saved origin.
        if (inputs.Mode == Alignment::Common)
            FormColumns<Alignment::Common, capture>(*work, inputs, active, bank * components);
        else
            FormColumns<Alignment::Separate, capture>(*work, inputs, active, bank * components);
        grid.sync();

        const bool stopped = !capture && state->PeriodicityStatus != PeriodicityResult::Continue;
        const bool last = stopped || step + 1 == count;
        if (blockIdx.x < components && (!stopped || active < storage)) {
            // A stopping probe has already counted its sample. Complete
            // the preceding partial result from its intact columns without
            // a second convolution, derivative update or iteration credit.
            const int selected = stopped ? 1 - bank : bank;
            const auto &source = selected ? work->Odd : work->Even;
            const int required = last ? storage : active;
            const auto addend = blockIdx.x == 0 ? real : imag;
            if constexpr (!capture)
                origin = 2 * source.StateExponent;
            if ((capture ? inputs.Mode : source.Mode) == Alignment::Common)
                FinishRender<P, Alignment::Common, capture>(*state,
                                                            *work,
                                                            source,
                                                            selected * components,
                                                            active,
                                                            origin,
                                                            required,
                                                            addend,
                                                            scratch);
            else
                FinishRender<P, Alignment::Separate, capture>(*state,
                                                              *work,
                                                              source,
                                                              selected * components,
                                                              active,
                                                              origin,
                                                              required,
                                                              addend,
                                                              scratch);
        }
        if (!capture && leader && !stopped)
            ++state->OutputIterCount;
        if (last)
            return;  // Kernel completion orders the host's checkpoint copy.
        grid.sync(); // Both normalized components must be visible to the next probe and every block.
    }
}

} // namespace HpShark::DirectConvolution

namespace HpShark {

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

} // namespace HpShark
