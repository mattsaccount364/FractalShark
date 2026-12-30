#pragma once
#include "CudaDblflt.h"
#include "CustomFormula.h"
#include "GPU_ReferenceIter.h"
#include "Vectors.h"

namespace FractalShark {
class PointZoomBBConverter;
struct RefOrbitProgressSink;

namespace Formula {
CudaDblflt<MattDblflt> ProjectPair(const HighPrecision &value, HighPrecision &scratch);
struct OrbitRequest {
    const ReferenceProgram &Reference;
    const PointZoomBBConverter &View;
    uint64_t Limit;
    uint64_t OverrideBits;
    AddPointOptions Storage;
    const RefOrbitProgressSink *Progress;
};

// Borrowed until the next update. Samples include the initial value, so
// a sequence of N steps occupies N+1 pairs of native coordinates.
template <class T> struct OrbitView {
    const HighPrecision &X;
    const HighPrecision &Y;
    std::span<const GPUReferenceIter<T, PerturbExtras::Disable>> Samples;
    size_t Generation;
};

// Single writer under the render pool calculation lock. Only copied details
// may escape to the presenter. No MPIR scratch is allocated in direct mode.
class MpirRefOrbitCalc {
public:
    explicit MpirRefOrbitCalc(uint64_t commitLimit);
    ~MpirRefOrbitCalc();
    template <class T>
    const OrbitView<T> *GetUsefulPerturbationResults(const OrbitRequest &request) const;
    template <class T>
    const OrbitView<T> *GetAndCreateUsefulPerturbationResults(const OrbitRequest &request);
    void ClearPerturbationResults();
    std::string GetSomeDetails() const;

private:
    struct Cache;
    std::unique_ptr<Cache> m_Cache;
    size_t m_Generation{};
    uint64_t m_CommitLimit;
    const char *m_Action{};
};
} // namespace Formula
} // namespace FractalShark
