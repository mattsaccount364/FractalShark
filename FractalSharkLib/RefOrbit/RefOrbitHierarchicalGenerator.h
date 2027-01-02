#pragma once

#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitPrecision.h"
#include "TaskWorkers.h"

#include <memory>
#include <utility>

namespace FractalShark {

struct RefOrbitProgressSink;

enum class RefOrbitHierarchicalSource { Direct, Repeat, Endpoint, Cancelled, Restart };

// Direct and Endpoint borrow the generator's current operands. Repeat uses
// a previously published sample at Offset. Neither failure status has data.
struct RefOrbitHierarchicalSample {
    RefOrbitHierarchicalSource From;
    size_t Offset;
    mpf_srcptr X;
    mpf_srcptr Y;
    // Additional consecutive offsets in this accepted interior, excluding
    // the endpoint. Scalar readers may ignore the offer. No row is counted
    // until the publisher has applied its own stopping rule.
    size_t FollowingRepeats{};
    // The sequential caller may ignore either scheduling opportunity.
    enum class CpuAction { None, PreviewReturn, Stream } Next{CpuAction::None};
};

// Independent of the ordinary publishing loops. Check projected words
// against the finite full-width arithmetic of the starting engine even
// after a change of precision, engine, or representation.
class RefOrbitHierarchicalGenerator {
public:
    RefOrbitHierarchicalGenerator(mpf_srcptr cx,
                                  mpf_srcptr cy,
                                  uint64_t limit,
                                  RefOrbitSampleFormat format,
                                  const RefOrbitDecision &decision,
                                  Platform::TaskWorkers *workers,
                                  const RefOrbitProgressSink *progress);
    ~RefOrbitHierarchicalGenerator();
    RefOrbitHierarchicalGenerator(const RefOrbitHierarchicalGenerator &) = delete;
    RefOrbitHierarchicalGenerator &operator=(const RefOrbitHierarchicalGenerator &) = delete;

    // One-based sequential input. Pointers are borrowed until the next call.
    // Restart discards the unpublished prefix and has no sample coordinates.
    RefOrbitHierarchicalSample NextRefOrbitSample(uint64_t index);
    // Commit only the extra repeats actually consumed from the last offer.
    // The next sample index advances by this count as well as the first word.
    void ConsumeRefOrbitRepeats(size_t count);
    // A forecast can only defer fitting. Every accepted row still uses
    // the original projection, stopping rule and error contract.
    void DeferCpuFit();
    // The callback consumes borrowed operands synchronously, returning true
    // to stop. False from StreamCpu means NextRefOrbitSample must resume at
    // the first unpublished index. No engine or storage ownership changes.
    template <class Publish>
    bool
    StreamCpu(uint64_t first, Publish &publish)
    {
        return StreamCpuRange(
            first,
            [](void *p, mpf_srcptr x, mpf_srcptr y) { return (*static_cast<Publish *>(p))(x, y); },
            &publish);
    }
    // Current recurrence engine and active bit width, for a live preview.
    std::pair<RefOrbitBackend, uint32_t> CurrentProgress() const;
    RefOrbitReturnMapStats FinishRefOrbit() const;

private:
    using PublishSample = bool (*)(void *, mpf_srcptr, mpf_srcptr);
    bool StreamCpuRange(uint64_t first, PublishSample publish, void *context);
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark
