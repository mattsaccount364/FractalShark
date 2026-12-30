#include "../GpuPrecisionDispatch.h"

#define HP_SHARK_FIRST_SLOT 5
#define HP_SHARK_FAMILY HpShark::SharkParamsFeatureFinderFamily
#include "FeatureFinderGpuLoop.inc"
#undef HP_SHARK_FAMILY
#undef HP_SHARK_FIRST_SLOT
