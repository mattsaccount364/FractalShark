#pragma once

#include "Exceptions.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace FractalShark {

// The renderer selects the arithmetic. Storage selects how its published
// samples are represented. These values are private to the current build,
// independent of both the Imagina wire tags and the renderer enumeration.
enum class RefOrbitStorageMode : uint8_t {
    Uncompressed,
    LossyRC,
    LosslessFma,
    LosslessFmaBitmap,
    LosslessFixedBitmap
};

enum class RefOrbitDictionaryPolicy : uint8_t { Automatic, Packed, Direct };

// A block starts with a literal anchor. The maximum is also the scratch
// capacity and bounds a seek to 127 recurrence steps.
inline constexpr uint32_t MaxRefOrbitBlockSize = 128;

struct RefOrbitStorageOptions {
    RefOrbitStorageMode Method{RefOrbitStorageMode::Uncompressed};
    RefOrbitDictionaryPolicy Upload{RefOrbitDictionaryPolicy::Automatic};
    uint32_t BlockSize{64};
    bool operator==(const RefOrbitStorageOptions &) const = default;
};

struct RefOrbitStorageDescription {
    RefOrbitStorageMode Method;
    const char *Name;
    const char *Key;
};

inline constexpr std::array RefOrbitStorageMethods{
    RefOrbitStorageDescription{RefOrbitStorageMode::Uncompressed, "Uncompressed", "uncompressed"},
    RefOrbitStorageDescription{RefOrbitStorageMode::LossyRC, "Lossy RC", "lossy-rc"},
    RefOrbitStorageDescription{RefOrbitStorageMode::LosslessFma, "Lossless FMA", "lossless-fma"},
    RefOrbitStorageDescription{
        RefOrbitStorageMode::LosslessFmaBitmap, "Lossless FMA bitmap", "lossless-fma-bitmap"},
    RefOrbitStorageDescription{
        RefOrbitStorageMode::LosslessFixedBitmap, "Lossless fixed bitmap", "lossless-fixed-bitmap"}};

constexpr const RefOrbitStorageDescription &
DescribeRefOrbitStorage(RefOrbitStorageMode method)
{
    for (const auto &entry : RefOrbitStorageMethods)
        if (entry.Method == method)
            return entry;
    throw FractalSharkSeriousException("Invalid orbit storage method");
}

constexpr std::optional<RefOrbitStorageMode>
ParseRefOrbitStorage(std::string_view key)
{
    for (const auto &entry : RefOrbitStorageMethods)
        if (entry.Key == key)
            return entry.Method;
    return std::nullopt;
}

constexpr bool
IsPackedRefOrbit(RefOrbitStorageMode method)
{
    return method == RefOrbitStorageMode::LosslessFma ||
           method == RefOrbitStorageMode::LosslessFmaBitmap ||
           method == RefOrbitStorageMode::LosslessFixedBitmap;
}

// Storage fidelity and provenance are distinct. An approximate import is
// still approximate after being placed in an exact representation.
constexpr bool
IsExactRefOrbit(RefOrbitStorageMode method)
{
    return method == RefOrbitStorageMode::Uncompressed || IsPackedRefOrbit(method);
}

constexpr bool
ValidRefOrbitBlockOptions(RefOrbitStorageOptions options)
{
    return IsPackedRefOrbit(options.Method) && options.Upload <= RefOrbitDictionaryPolicy::Direct &&
           (options.BlockSize == 32 || options.BlockSize == 64 ||
            options.BlockSize == MaxRefOrbitBlockSize);
}

// Only the packed methods have a dictionary upload policy and block size.
// Canonicalization keeps irrelevant settings out of cache comparisons.
constexpr RefOrbitStorageOptions
NormalizeRefOrbitStorage(RefOrbitStorageOptions options)
{
    if (!IsPackedRefOrbit(options.Method)) {
        if (options.Method != RefOrbitStorageMode::Uncompressed &&
            options.Method != RefOrbitStorageMode::LossyRC)
            throw FractalSharkSeriousException("Invalid orbit storage method");
        return {options.Method};
    }
    if (!ValidRefOrbitBlockOptions(options))
        throw FractalSharkSeriousException("Invalid orbit storage options");
    return options;
}

// Select a specialization once, outside a loop that reads or writes samples.
template <class Function>
decltype(auto)
VisitRefOrbitStorage(RefOrbitStorageMode method, Function &&function)
{
    switch (method) {
        case RefOrbitStorageMode::Uncompressed:
            return function.template operator()<RefOrbitStorageMode::Uncompressed>();
        case RefOrbitStorageMode::LossyRC:
            return function.template operator()<RefOrbitStorageMode::LossyRC>();
        case RefOrbitStorageMode::LosslessFma:
            return function.template operator()<RefOrbitStorageMode::LosslessFma>();
        case RefOrbitStorageMode::LosslessFmaBitmap:
            return function.template operator()<RefOrbitStorageMode::LosslessFmaBitmap>();
        case RefOrbitStorageMode::LosslessFixedBitmap:
            return function.template operator()<RefOrbitStorageMode::LosslessFixedBitmap>();
    }
    throw FractalSharkSeriousException("Invalid orbit storage method");
}

template <RefOrbitStorageMode Method, class I, class T> struct RefOrbitStorageCursor;

} // namespace FractalShark
