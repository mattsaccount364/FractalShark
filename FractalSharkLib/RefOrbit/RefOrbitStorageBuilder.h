#pragma once

#include "RefOrbit/RefOrbitStorageLayout.h"
#include "RefOrbit/RefOrbitVectorCursor.h"

#include <cmath>

namespace FractalShark {

// A producer publishes the same pair of words regardless of storage.
// InitResults owns the origin. Each Append consumes exactly one subsequent
// logical sample. The state survives CPU pipeline and GPU batch boundaries.
template <class Results> class RefOrbitStorageBuilder {
public:
    RefOrbitStorageBuilder(Results &results, int32_t) : m_Results(results) {}

    void
    Append(const typename Results::Type &x, const typename Results::Type &y)
    {
        if constexpr (Results::LocalPExtras == PerturbExtras::Bad) {
            // Only scaled arithmetic updates this flag, after publication.
            m_Results.AddUncompressedIteration({x, y, false});
        } else {
            // The result owns either the vector or a streaming block writer.
            static_assert(Results::LocalPExtras == PerturbExtras::Disable);
            m_Results.AddUncompressedIteration({x, y});
        }
    }

private:
    Results &m_Results;
};

// A waypoint is emitted when squared distance times 10^e reaches the
// squared norm of the incoming sample. Continue from the corrected point.
// Reuse the reader recurrence so prediction has the same reduction order.
template <class Results>
requires(Results::LocalPExtras == PerturbExtras::SimpleCompression)
class RefOrbitStorageBuilder<Results> {
    using T = typename Results::Type;
    using I = typename Results::LocalIterType;

public:
    RefOrbitStorageBuilder(Results &results, int32_t exponent)
        : m_Results(results), m_Error(static_cast<T>(std::pow(10, exponent)))
    {
        m_Results.m_CompressionErrorExp = exponent;
        m_Prediction.zx = results.m_OrbitXLow;
        m_Prediction.zy = results.m_OrbitYLow;
    }

    void
    Append(const T &x, const T &y)
    {
        const auto dx = m_Prediction.zx - x;
        const auto dy = m_Prediction.zy - y;
        auto norm = x * x + y * y;
        HdrReduce(norm);
        auto error = (dx * dx + dy * dy) * m_Error;
        HdrReduce(error);
        if (HdrCompareToBothPositiveReducedGE(error, norm)) {
            m_Results.m_FullOrbit.PushBack(
                {x, y, static_cast<IterTypeFull>(m_Results.m_UncompressedItersInOrbit)});
            m_Prediction.zx = x;
            m_Prediction.zy = y;
        }
        m_Prediction.Reconstruct(m_Results.m_OrbitXLow, m_Results.m_OrbitYLow);
        ++m_Results.m_UncompressedItersInOrbit;
    }

private:
    Results &m_Results;
    T m_Error;
    RefOrbitStorageCursor<RefOrbitStorageMode::LossyRC, I, T> m_Prediction{};
};

} // namespace FractalShark
