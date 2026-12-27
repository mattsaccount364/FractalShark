#pragma once

#include "Exceptions.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace FractalShark::OrbitStorage {

// The renderer selects the arithmetic. Storage selects how its published
// samples are represented. These values are private to the current build,
// independent of both the Imagina wire tags and the renderer enumeration.
enum class Mode : uint8_t { Uncompressed, LossyRC, LosslessFma, LosslessFmaBitmap, LosslessFixedBitmap };

enum class Dictionary : uint8_t { Automatic, Packed, Direct };

// A block starts with a literal anchor. The maximum is also the scratch
// capacity and bounds a seek to 127 recurrence steps.
inline constexpr uint32_t MaxBlockSize = 128;

struct Options {
    Mode Method{Mode::Uncompressed};
    Dictionary Upload{Dictionary::Automatic};
    uint32_t BlockSize{64};
    bool operator==(const Options &) const = default;
};

struct Description {
    Mode Method;
    const char *Name;
    const char *Key;
};

inline constexpr std::array Methods{
    Description{Mode::Uncompressed, "Uncompressed", "uncompressed"},
    Description{Mode::LossyRC, "Lossy RC", "lossy-rc"},
    Description{Mode::LosslessFma, "Lossless FMA", "lossless-fma"},
    Description{Mode::LosslessFmaBitmap, "Lossless FMA bitmap", "lossless-fma-bitmap"},
    Description{Mode::LosslessFixedBitmap, "Lossless fixed bitmap", "lossless-fixed-bitmap"}};

constexpr const Description &
Describe(Mode method)
{
    for (const auto &entry : Methods)
        if (entry.Method == method)
            return entry;
    throw FractalSharkSeriousException("Invalid orbit storage method");
}

constexpr std::optional<Mode>
Parse(std::string_view key)
{
    for (const auto &entry : Methods)
        if (entry.Key == key)
            return entry.Method;
    return std::nullopt;
}

constexpr bool
IsPacked(Mode method)
{
    return method == Mode::LosslessFma || method == Mode::LosslessFmaBitmap ||
           method == Mode::LosslessFixedBitmap;
}

// Storage fidelity and provenance are distinct. An approximate import is
// still approximate after being placed in an exact representation.
constexpr bool
IsExact(Mode method)
{
    return method == Mode::Uncompressed || IsPacked(method);
}

constexpr bool
ValidBlockOptions(Options options)
{
    return IsPacked(options.Method) && options.Upload <= Dictionary::Direct &&
           (options.BlockSize == 32 || options.BlockSize == 64 || options.BlockSize == MaxBlockSize);
}

// Only the packed methods have a dictionary upload policy and block size.
// Canonicalization keeps irrelevant settings out of cache comparisons.
constexpr Options
Normalize(Options options)
{
    if (!IsPacked(options.Method)) {
        if (options.Method != Mode::Uncompressed && options.Method != Mode::LossyRC)
            throw FractalSharkSeriousException("Invalid orbit storage method");
        return {options.Method};
    }
    if (!ValidBlockOptions(options))
        throw FractalSharkSeriousException("Invalid orbit storage options");
    return options;
}

// Select a specialization once, outside a loop that reads or writes samples.
template <class Function>
decltype(auto)
Visit(Mode method, Function &&function)
{
    switch (method) {
        case Mode::Uncompressed:
            return function.template operator()<Mode::Uncompressed>();
        case Mode::LossyRC:
            return function.template operator()<Mode::LossyRC>();
        case Mode::LosslessFma:
            return function.template operator()<Mode::LosslessFma>();
        case Mode::LosslessFmaBitmap:
            return function.template operator()<Mode::LosslessFmaBitmap>();
        case Mode::LosslessFixedBitmap:
            return function.template operator()<Mode::LosslessFixedBitmap>();
    }
    throw FractalSharkSeriousException("Invalid orbit storage method");
}

template <Mode Method, class I, class T> struct Cursor;

} // namespace FractalShark::OrbitStorage
