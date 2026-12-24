#include "../ReferenceNTT_cu.h"

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template uint64_t MontgomeryMul<SharkFloatParams>(uint64_t a, uint64_t b);                          \
    template uint64_t MontgomeryMul<SharkFloatParams>(                                                  \
        DebugHostCombo<SharkFloatParams> & debugCombo, uint64_t a, uint64_t b);                         \
    template uint64_t ToMontgomery<SharkFloatParams>(uint64_t value);                                   \
    template uint64_t ToMontgomery<SharkFloatParams>(DebugHostCombo<SharkFloatParams> & debugCombo,     \
                                                     uint64_t value);                                   \
    template uint64_t FromMontgomery<SharkFloatParams>(uint64_t value);                                 \
    template uint64_t FromMontgomery<SharkFloatParams>(DebugHostCombo<SharkFloatParams> & debugCombo,   \
                                                       uint64_t value);                                 \
    template uint64_t MontgomeryPow<SharkFloatParams>(uint64_t value, uint64_t exponent);               \
    template uint64_t MontgomeryPow<SharkFloatParams>(                                                  \
        DebugHostCombo<SharkFloatParams> & debugCombo, uint64_t value, uint64_t exponent);              \
    /* end */

namespace HpShark::NTT {
#include "Slots.inc"
} // namespace HpShark::NTT

#undef ExplicitlyInstantiate
