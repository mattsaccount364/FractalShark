#pragma once

#include "Crc64Ecma.h"

#include <string>

namespace FractalShark::Tests {

class Crc64 {
public:
    static uint64_t
    Compute(const void *data, size_t len)
    {
        return FractalShark::Crc64Ecma::Update(0, data, len);
    }

    static std::string
    ToHex(uint64_t value)
    {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(16, '0');
        for (int i = 15; i >= 0; --i) {
            out[i] = kHex[value & 0xF];
            value >>= 4;
        }
        return out;
    }
};

} // namespace FractalShark::Tests
