#pragma once

#include "BenchmarkData.h"

namespace FractalShark {

class BenchmarkDataCollection {
public:
    BenchmarkData m_Overall;
    BenchmarkData m_PerPixel;
    BenchmarkData m_RefOrbitSave;
    BenchmarkData m_RefOrbitLoad;
    BenchmarkData m_FeatureFinder;
    BenchmarkData m_FeatureFinderHP;
};

} // namespace FractalShark
