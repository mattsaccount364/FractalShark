#include "GPU_RenderLAv2.cuh"
#include "GPU_RenderLAv3.cuh"
#include "PerturbResultsCollection.cuh"

namespace FractalShark {
namespace {
using IterType = uint32_t;
} // namespace

#include "GPU_RenderLA.inc"
} // namespace FractalShark
