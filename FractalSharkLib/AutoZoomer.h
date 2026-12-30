#pragma once

#include "Fractal.h"

namespace FractalShark {

class FeatureSummary;

class AutoZoomer {
public:
    explicit AutoZoomer(Fractal &fractal);

    template <Fractal::AutoZoomHeuristic h> void Run();
    void RunFeatureAtPoint(int clientX,
                           int clientY,
                           FeatureFinderCheckpointSavePolicy checkpointSavePolicy =
                               FeatureFinderCheckpointSavePolicy::Save);

private:
    struct FeatureZoomStep {
        PointZoomBBConverter Ptz;
        IterTypeFull NumIterations;
    };

    struct FeatureZoomSetup {
        std::vector<FeatureZoomStep> Steps;
        FractalShark::FeatureAutoZoomSpeed Speed = FractalShark::DefaultFeatureAutoZoomSpeed;
        bool Failed = false;
    };

    static void ApplyFeatureZoomStep(Fractal &f, const FeatureZoomStep &step);
    void SetupFeatureZoom(Fractal &f,
                          FeatureZoomSetup &out,
                          int clientX,
                          int clientY,
                          FeatureFinderCheckpointSavePolicy checkpointSavePolicy);
    bool RunFeatureZoomPipeline(const FeatureZoomSetup &setup);
    void RestoreLastPresentedView();

    Fractal &m_Fractal;
};

} // namespace FractalShark
