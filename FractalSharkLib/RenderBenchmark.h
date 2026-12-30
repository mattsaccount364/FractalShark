#pragma once
#include "RefOrbit/RefOrbitCalc.h"
namespace FractalShark {

class Fractal;

} // namespace FractalShark
namespace FractalShark {
void BenchmarkFractal(Fractal &fractal, RefOrbitCalc::PerturbationResultType type);
}
