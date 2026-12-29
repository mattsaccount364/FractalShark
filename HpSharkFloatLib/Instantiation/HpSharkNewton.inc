#include "../KernelInvokeNewton_cu.h"

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template class AdaptiveNewtonSession<SharkFloatParams>;                                            \
    template class HpShark::NTT::GpuNewtonSession<SharkFloatParams>;                                    \
    template uint64_t EvaluateCriticalOrbitAndDerivs_GPU<SharkFloatParams>(                             \
        const mpf_t,                                                                                    \
        const mpf_t,                                                                                    \
        uint64_t,                                                                                       \
        mpf_t,                                                                                          \
        mpf_t,                                                                                          \
        mpf_t,                                                                                          \
        mpf_t,                                                                                          \
        FractalShark::HDRFloat<double> &,                                                                             \
        FractalShark::HDRFloat<double> &,                                                                             \
        const HpShark::LaunchParams &,                                                                  \
        HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *,                                      \
        uint64_t,                                                                                       \
        bool (*)(),                                                                                     \
        void (*)(uint64_t, void *),                                                                     \
        void *);                                                                                        \
    template uint64_t EvaluateCriticalOrbitAndDerivs_GPU<SharkFloatParams>(                             \
        const mpf_t,                                                                                    \
        const mpf_t,                                                                                    \
        uint64_t,                                                                                       \
        mpf_t,                                                                                          \
        mpf_t,                                                                                          \
        mpf_t,                                                                                          \
        mpf_t,                                                                                          \
        FractalShark::HDRFloat<double> &,                                                                             \
        FractalShark::HDRFloat<double> &,                                                                             \
        const HpShark::LaunchParams &,                                                                  \
        uint32_t,                                                                                       \
        uint64_t,                                                                                       \
        bool (*)(),                                                                                     \
        void (*)(uint64_t, void *),                                                                     \
        void *);                                                                                        \
    /* end */

namespace HpShark {
#include "Slots.inc"
} // namespace HpShark

#undef ExplicitlyInstantiate
