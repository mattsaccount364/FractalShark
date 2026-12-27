#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace FractalShark {

// CRC-64/ECMA-182, with initial state zero and no final XOR. Updating
// consecutive buffers has the same result as hashing their concatenation.
class Crc64Ecma {
public:
    static uint64_t
    Update(uint64_t crc, const void *data, size_t len)
    {
        const uint64_t *table = Table();
        const auto *p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < len; ++i) {
            crc = table[static_cast<uint8_t>(crc >> 56) ^ p[i]] ^ (crc << 8);
        }
        return crc;
    }

private:
    static const uint64_t *
    Table()
    {
        static const auto table = []() {
            std::array<uint64_t, 256> t{};
            constexpr uint64_t kPoly = 0x42F0E1EBA9EA3693ULL;
            for (uint32_t i = 0; i < 256; ++i) {
                uint64_t c = static_cast<uint64_t>(i) << 56;
                for (int k = 0; k < 8; ++k) {
                    if (c & (1ULL << 63)) {
                        c = (c << 1) ^ kPoly;
                    } else {
                        c <<= 1;
                    }
                }
                t[i] = c;
            }
            return t;
        }();
        return table.data();
    }
};

} // namespace FractalShark
