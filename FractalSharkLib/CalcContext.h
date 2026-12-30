#pragma once
#include <cstddef>
#include <optional>

namespace FractalShark {

struct ItersMemoryContainer;
struct RefOrbitProgressSink;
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
    bool ResetStopCalculatingBeforeRender;
    // An export computes even when the window is clean and never consumes
    // pending UI changes. Failed launches must never publish stale counts.
    bool Export = false;
    bool Failed = false;
    std::optional<size_t> OrbitGeneration{};
    const RefOrbitProgressSink *Progress{};
};

} // namespace FractalShark
