#pragma once
#include "HighPrecision.h"
#include "SavedLocation.h"
#include <filesystem>

namespace FractalShark::Cli {
bool ParseHighPrecision(const std::string &text,
                        HighPrecision &value,
                        const char *flag,
                        bool requirePositive,
                        uint64_t minimumBits,
                        std::string &error);
// A missing index selects the final record, as in single-image mode.
SavedLocation ResolveSavedLocation(const std::filesystem::path &path, size_t index);
} // namespace FractalShark::Cli
