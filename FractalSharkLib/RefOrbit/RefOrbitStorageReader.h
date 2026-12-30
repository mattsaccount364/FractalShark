#pragma once

#include "RefOrbit/RefOrbitBlockCursor.h"
#include "RefOrbit/RefOrbitStorageLayout.h"
#include "RefOrbit/RefOrbitVectorCursor.h"

#include <limits>

namespace FractalShark {
template <typename I, class T, PerturbExtras Extras> class PerturbationResults;

// The host and device block readers use the same exact word reconstruction.
// The CPU specialization understands both flat and shared blocks. CUDA can
// additionally omit span tracking entirely on a flat upload.
template <RefOrbitStorageMode Method, class I, class T>
requires(IsPackedRefOrbit(Method))
struct RefOrbitStorageCursor<Method, I, T> {
    using Source = std::conditional_t<RefOrbitUsesFloat<T>, float, double>;
    using Path = RefOrbitPredictiveAccess<Method, RefOrbitBlockAddress::Shared>;
    RefOrbitBlockCursor<Source> State{};

    void
    Read(const RefOrbitBlockView &view, I index, T &x, T &y)
    {
        const auto sample = State.template ReadAs<Path>(view, index);
        PublishRefOrbitComponent(sample.X, sample.Ex, x);
        PublishRefOrbitComponent(sample.Y, sample.Ey, y);
    }
};

// A waypoint cursor may cheaply advance from either of the two most recent
// positions. LA often reads the previous point again immediately after a jump.
// This cache never speculates beyond the physical waypoint allocation.
template <class I, class T> class RefOrbitWaypointCache {
    using State = RefOrbitStorageCursor<RefOrbitStorageMode::LossyRC, I, T>;

public:
    template <class Points>
    void
    Read(const Points &points, I stored, I count, I index, const T &cx, const T &cy, T &x, T &y)
    {
        if (index >= count) {
            x = {};
            y = {};
            return;
        }
        if (m_Previous.Index == index) {
            x = m_Previous.zx;
            y = m_Previous.zy;
            return;
        }
        if (m_Current.Index != index) {
            if (index && m_Current.Index == index - 1) {
                m_Previous = m_Current;
                m_Current.Advance(points, stored, cx, cy);
            } else if (index && m_Previous.Index == index - 1) {
                m_Current = m_Previous;
                m_Current.Advance(points, stored, cx, cy);
            } else {
                m_Previous = m_Current;
                m_Current.Seek(points, stored, count, index, cx, cy);
            }
        }
        x = m_Current.zx;
        y = m_Current.zy;
    }

private:
    // No valid logical index can equal the largest representable count.
    State m_Current{0, std::numeric_limits<I>::max()};
    State m_Previous{0, std::numeric_limits<I>::max()};
};

// A borrowed view for a sealed orbit. Create once per pixel worker. All
// storage decisions are compile-time constants in the inner loop.
template <RefOrbitStorageMode Method, class I, class T> class RefOrbitPixelReader {
    using Results = PerturbationResults<I, T, RefOrbitStorageLayout<Method>>;
    using State = std::conditional_t<Method == RefOrbitStorageMode::LossyRC,
                                     RefOrbitWaypointCache<I, T>,
                                     RefOrbitStorageCursor<Method, I, T>>;

public:
    explicit RefOrbitPixelReader(const Results &results) : m_Results(results)
    {
        if constexpr (IsPackedRefOrbit(Method))
            m_Blocks = &results.GetBlocks()->GetView();
    }

    void
    Read(I index, T &x, T &y)
    {
        if constexpr (IsPackedRefOrbit(Method)) {
            m_State.Read(*m_Blocks, index, x, y);
        } else if constexpr (Method == RefOrbitStorageMode::LossyRC) {
            m_State.Read(m_Results.m_FullOrbit,
                         static_cast<I>(m_Results.m_FullOrbit.GetSize()),
                         m_Results.m_UncompressedItersInOrbit,
                         index,
                         m_Results.m_OrbitXLow,
                         m_Results.m_OrbitYLow,
                         x,
                         y);
        } else {
            m_State.Seek(m_Results.m_FullOrbit,
                         0,
                         m_Results.m_UncompressedItersInOrbit,
                         index,
                         m_Results.m_OrbitXLow,
                         m_Results.m_OrbitYLow);
            x = m_State.zx;
            y = m_State.zy;
        }
    }

private:
    const Results &m_Results;
    const RefOrbitBlockView *m_Blocks{};
    State m_State{};
};

// General host reader for LA construction, progress, conversion and tools.
// Unlike RefOrbitPixelReader it also works during construction, including a partially
// written block and the transition to the sealed span map.
template <typename I, class T, PerturbExtras Extras> class RefOrbitStorageReader {
    using Results = PerturbationResults<I, T, Extras>;
    static constexpr bool Waypoints =
        Extras == PerturbExtras::SimpleCompression || Extras == PerturbExtras::MaxCompression;

public:
    explicit RefOrbitStorageReader(const PerturbationResults<I, T, Extras> &results) : m_Results(results)
    {
    }

    void
    Read(size_t index, T &x, T &y)
    {
        if constexpr (Waypoints) {
            m_State.Read(m_Results.m_FullOrbit,
                         static_cast<I>(m_Results.m_FullOrbit.GetSize()),
                         m_Results.m_UncompressedItersInOrbit,
                         static_cast<I>(index),
                         m_Results.m_OrbitXLow,
                         m_Results.m_OrbitYLow,
                         x,
                         y);
        } else {
            if constexpr (Results::CanStoreBlocks) {
                if (const auto *blocks = m_Results.GetBlocks()) {
                    const auto sample = blocks->Read(m_State, index);
                    if constexpr (RefOrbitUsesFloat<T>) {
                        PublishRefOrbitComponent(RestoreRefOrbitFloat(sample.X), sample.Ex, x);
                        PublishRefOrbitComponent(RestoreRefOrbitFloat(sample.Y), sample.Ey, y);
                    } else {
                        PublishRefOrbitComponent(sample.X, sample.Ex, x);
                        PublishRefOrbitComponent(sample.Y, sample.Ey, y);
                    }
                    return;
                }
            }
            x = m_Results.m_FullOrbit[index].x;
            y = m_Results.m_FullOrbit[index].y;
        }
    }

private:
    const Results &m_Results;
    std::conditional_t<Waypoints, RefOrbitWaypointCache<I, T>, RefOrbitHostBlockCursor> m_State{};
};

} // namespace FractalShark
