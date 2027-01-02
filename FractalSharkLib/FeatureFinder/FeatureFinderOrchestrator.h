#pragma once

#include "TaskWorkers.h"

#include "FeatureFinder/FeatureFinderMode.h"
#include "HighPrecision.h"

#include <memory>
#include <optional>
#include <vector>

namespace FractalShark {

class Fractal;
class FeatureSummary;

// Orchestrates periodic-point(feature) finding, storage, and zoom-to-feature
// operations.  The mathematical core lives in FeatureFinder<>; this class
// handles screen↔calc coordinate conversion, algorithm dispatch, perturbation
// result acquisition, scan grids, and feature lifecycle management.
class FeatureFinderOrchestrator {
public:
    explicit FeatureFinderOrchestrator(Fractal &fractal);

    // Find periodic points near screen pixel (scrnX, scrnY).
    // Clears any previously found features.  In scan mode (e.g.
    // DirectScan, PTScan, LAScan), searches a grid of screen locations.
    void TryFindPeriodicPoint(size_t scrnX, size_t scrnY, FeatureFinderMode mode);

    // Discard all found features and mark the window dirty for repaint.
    void ClearAllFoundFeatures();

    // Return the feature closest to a client-relative screen position,
    // or nullptr if no features have been found.
    FeatureSummary *ChooseClosestFeatureToScreenPoint(int clientX, int clientY) const;

    // Refine the feature (if still a candidate) and optionally zoom
    // to it at the given zoom factor.  Pass nullptr to refine only.
    bool ZoomToFoundFeature(FeatureSummary &feature,
                            const HighPrecision *zoomFactor,
                            FeatureFinderCheckpointSavePolicy checkpointSavePolicy =
                                FeatureFinderCheckpointSavePolicy::Save);

    // Choose the closest feature to a client-relative screen position and
    // zoom to it at the feature's computed intrinsic-radius zoom depth.
    bool ZoomToFoundFeature(int clientX,
                            int clientY,
                            FeatureFinderCheckpointSavePolicy checkpointSavePolicy =
                                FeatureFinderCheckpointSavePolicy::Save);

    // Resume NR refinement from a saved checkpoint file.
    // Creates a synthetic FeatureSummary and proceeds to Phase B + navigation.
    bool ResumeFromCheckpoint();

    FeatureFinderBackend
    GetFeatureFinderBackend() const
    {
        return m_FeatureFinderBackend;
    }
    void
    SetFeatureFinderBackend(FeatureFinderBackend v)
    {
        m_FeatureFinderBackend = v;
    }

    const std::vector<std::unique_ptr<FeatureSummary>> &
    GetFeatureSummaries() const
    {
        return m_FeatureSummaries;
    }

    FeatureFinderExecution
    GetLastExecution() const
    {
        return m_LastExecution;
    }

    std::optional<FeatureFinderHierarchicalStats>
    GetLastFeatureFinderHierarchicalStats() const
    {
        return m_LastHierarchicalFeatureFinder;
    }

private:
    // Dispatch TryFindPeriodicPoint across the render-algorithm switch
    // for a given IterType (uint32_t or uint64_t).
    template <typename IterType>
    void TryFindPeriodicPointIterType(size_t scrnX, size_t scrnY, FeatureFinderMode mode);

    // Core implementation: creates a FeatureFinder, acquires perturbation
    // results / LA data as needed, and runs the search (single point or grid).
    template <typename IterType, typename RenderAlg>
    void TryFindPeriodicPointTemplate(size_t scrnX, size_t scrnY, FeatureFinderMode mode);

    template <typename IterType, typename T, PerturbExtras PExtras>
    void TryFindPeriodicPointSearch(size_t scrnX, size_t scrnY, FeatureFinderMode mode);

    Fractal &m_Fractal;
    // Scans and checkpoint resumes can replace the typed finder between refinements.
    Platform::TaskWorkers m_RefinementWorkers;
    std::vector<std::unique_ptr<FeatureSummary>> m_FeatureSummaries;
    FeatureFinderBackend m_FeatureFinderBackend = FeatureFinderBackend::Auto;
    FeatureFinderExecution m_LastExecution{};
    std::optional<FeatureFinderHierarchicalStats> m_LastHierarchicalFeatureFinder;
};

} // namespace FractalShark
