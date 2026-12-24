#include "stdafx.h"
#include "ViewInput.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fstream>

namespace FractalShark::Cli {
bool
ParseHighPrecision(const std::string &text,
                   HighPrecision &value,
                   const char *flag,
                   bool requirePositive,
                   uint64_t minimumBits,
                   std::string &error)
{
    const size_t exponentMarker = text.find_first_of("eE@");
    if (exponentMarker != std::string::npos) {
        std::string_view exponent{text.data() + exponentMarker + 1, text.size() - exponentMarker - 1};
        if (!exponent.empty() && (exponent.front() == '+' || exponent.front() == '-')) {
            exponent.remove_prefix(1);
        }
        if (exponent.empty() || !std::all_of(exponent.begin(), exponent.end(), [](char digit) {
                return digit >= '0' && digit <= '9';
            })) {
            error = std::string(flag) + " exponent must be an integer";
            return false;
        }

        errno = 0;
        std::strtol(text.c_str() + exponentMarker + 1, nullptr, 10);
        if (errno == ERANGE) {
            error = std::string(flag) + " exponent is out of range";
            return false;
        }
    }

    // Four bits per input character conservatively cover decimal significant
    // digits. Parse the canonical coordinate before view setup lowers the
    // process default; reject unsupported requests instead of truncating them.
    constexpr size_t MaximumInputCharacters = 15'999'000;
    if (text.size() > MaximumInputCharacters) {
        error = std::string(flag) + " exceeds supported input precision";
        return false;
    }
    const auto inputBits = static_cast<uint64_t>(text.size()) * 4 + 256;
    HighPrecision parsed{HighPrecision::SetPrecision::True, std::max(inputBits, minimumBits)};
    if (mpf_set_str(parsed.backend(), text.c_str(), 10) != 0) {
        error = std::string(flag) + " is not a valid high-precision decimal";
        return false;
    }
    MpfNormalize(parsed.backend());
    if (requirePositive && mpf_sgn(parsed.backend()) <= 0) {
        error = std::string(flag) + " must be greater than zero";
        return false;
    }
    value = std::move(parsed);
    return true;
}

SavedLocation
ResolveSavedLocation(const std::filesystem::path &path, size_t index)
{
    std::ifstream input(path);
    if (!input)
        throw FractalSharkSeriousException("Cannot open saved locations: " + path.string());
    // Keep only the selected row. Empty descriptions must never consume the next record.
    SavedLocation location;
    size_t count = 0;
    while (input >> std::ws && !input.eof()) {
        if (!location.Parse(input)) {
            throw FractalSharkSeriousException("Invalid saved location " + std::to_string(count) +
                                               " in " + path.string());
        }
        if (count++ == index)
            return location;
    }
    if (index == SIZE_MAX && count != 0)
        return location;
    throw FractalSharkSeriousException("Saved location index out of range in " + path.string());
}
} // namespace FractalShark::Cli
