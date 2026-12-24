// Compile one family per translation unit to bound peak nvcc memory.
#include "../GpuPrecisionDispatch.h"

#define HP_SHARK_FAMILY HpShark::SharkParamsBaseFamily
#include "HpSharkReference.inc"
#undef HP_SHARK_FAMILY
