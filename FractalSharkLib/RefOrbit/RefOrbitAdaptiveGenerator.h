#pragma once

#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitPrecision.h"
#include "TaskWorkers.h"

#include <memory>

namespace FractalShark {

enum class RefOrbitAdaptiveSource { Direct, Repeat, Endpoint, Cancelled, Restart };

// Direct and Endpoint borrow the generator's current operands. Repeat uses
// a previously published sample at Offset. Neither failure status has data.
struct RefOrbitAdaptiveSample {
    RefOrbitAdaptiveSource From;
    size_t Offset;
    mpf_srcptr X;
    mpf_srcptr Y;
    // Additional consecutive offsets in this accepted interior, excluding
    // the endpoint. Scalar readers may ignore the offer. No row is counted
    // until the publisher has applied its own stopping rule.
    size_t FollowingRepeats{};
};

// Independent of the ordinary publishing loops. Check projected words
// against the finite full-width arithmetic of the starting engine even
// after a change of precision, engine, or representation.
class RefOrbitAdaptiveGenerator {
public:
    RefOrbitAdaptiveGenerator(mpf_srcptr cx,
                              mpf_srcptr cy,
                              uint64_t limit,
                              RefOrbitSampleFormat format,
                              const RefOrbitDecision &decision,
                              Platform::TaskWorkers *workers);
    ~RefOrbitAdaptiveGenerator();
    RefOrbitAdaptiveGenerator(const RefOrbitAdaptiveGenerator &) = delete;
    RefOrbitAdaptiveGenerator &operator=(const RefOrbitAdaptiveGenerator &) = delete;

    // One-based sequential input. Pointers are borrowed until the next call.
    // Restart discards the unpublished prefix and has no sample coordinates.
    RefOrbitAdaptiveSample NextRefOrbitSample(uint64_t index);
    // Commit only the extra repeats actually consumed from the last offer.
    // The next sample index advances by this count as well as the first word.
    void ConsumeRefOrbitRepeats(size_t count);
    RefOrbitReturnMapStats FinishRefOrbit() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark
