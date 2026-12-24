#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace FractalShark::Cli {

struct BatchImage {
    std::string Name;
    std::vector<std::string> Arguments;
    std::string Output;
    std::string Error;
    bool Skipped = false;
};

struct BatchFile {
    std::vector<BatchImage> Images;
};

bool LoadBatchFile(const std::filesystem::path &path, BatchFile &batch, std::string &error);

} // namespace FractalShark::Cli
