#pragma once

#include "HighPrecision.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace FractalShark {

class Fractal;

} // namespace FractalShark

namespace FractalShark {

struct SavedLocation {
    size_t Width = 0;
    size_t Height = 0;
    HighPrecision MinX;
    HighPrecision MinY;
    HighPrecision MaxX;
    HighPrecision MaxY;
    IterTypeFull NumIterations = 0;
    uint32_t Antialiasing = 0;
    std::string Description;

    static SavedLocation Capture(const Fractal &fractal, bool scaleToMaximum);
    std::string Serialize() const;
    // Leave this record unchanged when extraction fails.
    bool Parse(std::istream &input);
    std::string_view DisplayLabel() const;
    void Enqueue(Fractal &fractal) const;
};

struct EnteredLocation {
    std::string Real;
    std::string Imaginary;
    std::string Zoom;
    IterTypeFull NumIterations = 0;

    static EnteredLocation Capture(const Fractal &fractal);
    void Enqueue(Fractal &fractal) const;
};

inline constexpr const char *kSavedLocationsFilename = "locations.txt";

inline constexpr size_t SavedLocationMenuLimit = 30;

class SavedLocationFile {
public:
    explicit SavedLocationFile(std::string filename) : m_Filename(std::move(filename)) {}
    std::string Append(const Fractal &fractal, bool scaleToMaximum) const;
    std::vector<SavedLocation> Read(size_t maximumCount) const;

private:
    std::string m_Filename;
};

// Stream entry points remain usable without a file or a renderer.
inline std::string
SerializeSavedLocation(const SavedLocation &location)
{
    return location.Serialize();
}
inline bool
ParseSavedLocation(std::istream &input, SavedLocation &location)
{
    return location.Parse(input);
}
std::vector<SavedLocation> ReadSavedLocations(std::istream &input, size_t maximumCount);
std::vector<std::string> BuildSavedLocationLabels(const std::vector<SavedLocation> &locations);
} // namespace FractalShark
