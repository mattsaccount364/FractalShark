#pragma once

#include "MpirComplex.h"

#include <array>
#include <type_traits>

namespace FractalShark {

// The checkpoint reader, writer and backend can all fail after allocation.
// Keep each group of equal-precision temporaries alive until its last user
// (in particular the checkpoint writer) has stopped, including on exception.
template <class Value, size_t Count> struct NewtonTemporaries {
    std::array<Value, Count> m_Values;

    explicit NewtonTemporaries(mp_bitcnt_t bits)
    {
        for (auto &value : m_Values) {
            if constexpr (std::is_same_v<Value, mpf_complex>)
                mpf_complex_init(value, bits);
            else
                mpf_init2(value, bits);
        }
    }

    ~NewtonTemporaries()
    {
        for (auto &value : m_Values) {
            if constexpr (std::is_same_v<Value, mpf_complex>)
                mpf_complex_clear(value);
            else
                mpf_clear(value);
        }
    }

    NewtonTemporaries(const NewtonTemporaries &) = delete;
    NewtonTemporaries &operator=(const NewtonTemporaries &) = delete;
};

} // namespace FractalShark
