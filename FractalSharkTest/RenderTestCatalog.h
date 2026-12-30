#pragma once

#include "Fractal.h"
#include "TestFramework.h"

#include <string>
#include <vector>

namespace FractalShark::Tests {

namespace RenderTests {
enum class Scenario { Basic, ReferenceSave, Compression, Reuse, Imagina, ReferenceBackend, HardView };

struct RenderCase {
    Scenario Kind = Scenario::Basic;
    RenderAlgorithm Algorithm;
    RefOrbitStorageMode Orbit{RefOrbitStorageMode::Uncompressed};
    LAParameters::Grouping StepSize{LAParameters::Grouping::Fine};
    bool AutoGpu = false;
    size_t View = 0;
    IterTypeEnum Bits = IterTypeEnum::Bits32;
    AddPointOptions Storage = AddPointOptions::DontSave;
    RefOrbitCalc::PerturbationAlg Reference = RefOrbitCalc::PerturbationAlg::STPeriodicity;
    uint32_t Antialiasing = 1;
    uint32_t Step = 1;
    uint64_t IterationLimit = 0;
    int32_t Compression = 20;
    enum class LASetting { Standard, Relaxed, AdjustedDetector };
    LASetting LA = LASetting::Standard;
    LAParameters::LAThreadingAlgorithm Threading = LAParameters::LAThreadingAlgorithm::MultiThreaded;
    ImaginaSettings LoadSettings = ImaginaSettings::ConvertToCurrent;
    std::wstring Fixture;
    std::string Name;
    std::string DisabledReason;
};

const std::vector<RenderCase> &Cases();
void Execute(const RenderCase &test);
} // namespace RenderTests

} // namespace FractalShark::Tests
