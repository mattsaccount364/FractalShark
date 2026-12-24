#pragma once
#include <cstddef>
#include <optional>

namespace FractalShark {

struct ItersMemoryContainer;
class PointZoomBBConverter;

// Per-call context for CalcFractal, bundling mutable state that
// was previously swapped in/out on Fractal (m_Ptz, m_CurIters).
// Each worker thread constructs its own CalcContext so that
// multiple CalcFractal calls can execute in parallel.
struct CalcContext {
    // Synchronous calculation borrows the worker snapshot or the direct caller's view.
    // Frames that outlive the calculation still own independent copies.
    const PointZoomBBConverter &Ptz;
    ItersMemoryContainer &ItersMemory;
    bool ResetStopCalculatingBeforeRender = true;
    std::optional<size_t> OrbitGeneration{};
};

} // namespace FractalShark
