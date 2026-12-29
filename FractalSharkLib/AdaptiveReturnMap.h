#pragma once

#include "RefOrbitBackendPolicy.h"
#include "RefOrbitPrecision.h"
#include "TaskWorkers.h"

#include <memory>

namespace FractalShark::ReturnMap {

// Independent of the ordinary ST/MT3/GPU publishing loops. A successful
// attempt checks its rounded sample against the finite full-width ST state.
class AdaptiveReference {
public:
    enum class Source { Direct, Repeat, Endpoint, Cancelled, Restart };
    struct Sample {
        Source From;
        size_t Offset;
        mpf_srcptr X;
        mpf_srcptr Y;
    };

    AdaptiveReference(mpf_srcptr cx,
                      mpf_srcptr cy,
                      uint64_t limit,
                      RefOrbitSampleFormat format,
                      const RefOrbitDecision &decision,
                      Platform::TaskWorkers *workers);
    ~AdaptiveReference();
    AdaptiveReference(const AdaptiveReference &) = delete;
    AdaptiveReference &operator=(const AdaptiveReference &) = delete;

    // One-based sequential input. Pointers are borrowed until the next call.
    // Restart discards the unpublished prefix and has no sample coordinates.
    Sample Next(uint64_t index);
    RefOrbitReturnMapStats Finish() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark::ReturnMap
