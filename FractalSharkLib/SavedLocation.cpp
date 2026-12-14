#include "stdafx.h"

#include "SavedLocation.h"

#include "Exceptions.h"
#include "Fractal.h"
#include "PointZoomBBConverter.h"

#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace FractalShark {

SavedLocation
SavedLocation::Capture(const Fractal &fractal, bool scaleToMaximum)
{
    SavedLocation result;
    result.Width = fractal.GetRenderWidth();
    result.Height = fractal.GetRenderHeight();
    if (scaleToMaximum && result.Width != 0 && result.Height != 0) {
        constexpr size_t maximumDimension = 16384;
        if (result.Width > result.Height) {
            result.Height = maximumDimension * result.Height / result.Width;
            result.Width = maximumDimension;
        } else if (result.Height > result.Width) {
            result.Width = maximumDimension * result.Width / result.Height;
            result.Height = maximumDimension;
        }
    }

    result.MinX = fractal.GetMinX();
    result.MinY = fractal.GetMinY();
    result.MaxX = fractal.GetMaxX();
    result.MaxY = fractal.GetMaxY();
    result.NumIterations = fractal.GetNumIterations<IterTypeFull>();
    result.Antialiasing = fractal.GetGpuAntialiasing();
    result.Description = "FractalTrayDestination";
    return result;
}

std::string
SavedLocation::Serialize() const
{
    std::ostringstream output;
    output << Width << ' ' << Height << ' ';
    output << std::setprecision(std::numeric_limits<HighPrecision>::max_digits10);
    output << MinX << ' ' << MinY << ' ' << MaxX << ' ' << MaxY << ' ' << NumIterations << ' '
           << Antialiasing << ' ' << Description;
    return std::move(output).str();
}

bool
SavedLocation::Parse(std::istream &input)
{
    SavedLocation parsed;
    if (!(input >> parsed.Width >> parsed.Height >> parsed.MinX >> parsed.MinY >> parsed.MaxX >>
          parsed.MaxY >> parsed.NumIterations >> parsed.Antialiasing)) {
        return false;
    }
    while (input.peek() == ' ' || input.peek() == '\t') {
        input.get();
    }
    std::getline(input, parsed.Description);
    if (!parsed.Description.empty() && parsed.Description.back() == '\r') {
        parsed.Description.pop_back();
    }
    *this = std::move(parsed);
    return true;
}

std::vector<SavedLocation>
ReadSavedLocations(std::istream &input, size_t maximumCount)
{
    std::vector<SavedLocation> locations;
    while (locations.size() < maximumCount) {
        SavedLocation location;
        if (!location.Parse(input)) {
            break;
        }
        locations.push_back(std::move(location));
    }
    return locations;
}

std::string
SavedLocationFile::Append(const Fractal &fractal, bool scaleToMaximum) const
{
    const SavedLocation location = SavedLocation::Capture(fractal, scaleToMaximum);
    const std::string serialized = location.Serialize();

    std::ofstream file(m_Filename, std::ios::app);
    if (!file || !(file << serialized << "\r\n")) {
        throw FractalSharkSeriousException("Could not append to locations.txt");
    }
    return serialized;
}

std::vector<SavedLocation>
SavedLocationFile::Read(size_t maximumCount) const
{
    std::ifstream input(m_Filename);
    if (!input) {
        throw FractalSharkSeriousException("Could not open locations.txt for reading");
    }
    return ReadSavedLocations(input, maximumCount);
}

std::string_view
SavedLocation::DisplayLabel() const
{
    return Description.empty() ? std::string_view{"(unnamed)"} : std::string_view{Description};
}

std::vector<std::string>
BuildSavedLocationLabels(const std::vector<SavedLocation> &locations)
{
    std::vector<std::string> labels;
    labels.reserve(locations.size());
    for (const SavedLocation &location : locations) {
        labels.emplace_back(location.DisplayLabel());
    }
    return labels;
}

void
SavedLocation::Enqueue(Fractal &fractal) const
{
    PointZoomBBConverter view{MinX, MinY, MaxX, MaxY, PointZoomBBConverter::TestMode::Enabled};
    const IterTypeFull numIterations = NumIterations;
    const uint32_t antialiasing = Antialiasing;
    fractal.EnqueueCommand("load saved location",
                           [view = std::move(view), numIterations, antialiasing](Fractal &f) {
                               f.RecenterViewCalc(view);
                               f.SetNumIterations<IterTypeFull>(numIterations);
                               f.ResetDimensions(SIZE_MAX, SIZE_MAX, antialiasing);
                           });
}

EnteredLocation
EnteredLocation::Capture(const Fractal &fractal)
{
    PointZoomBBConverter view{fractal.GetMinX(),
                              fractal.GetMinY(),
                              fractal.GetMaxX(),
                              fractal.GetMaxY(),
                              PointZoomBBConverter::TestMode::Enabled};
    return {view.GetPtX().str(),
            view.GetPtY().str(),
            view.GetZoomFactor().str(),
            fractal.GetNumIterations<IterTypeFull>()};
}

void
EnteredLocation::Enqueue(Fractal &fractal) const
{
    HighPrecision::defaultPrecisionInBits(FractalLimits::MaxPrecisionLame);
    PointZoomBBConverter view{HighPrecision(Real),
                              HighPrecision(Imaginary),
                              HighPrecision(Zoom),
                              PointZoomBBConverter::TestMode::Enabled};
    const IterTypeFull numIterations = NumIterations;
    fractal.EnqueueCommand("load entered location", [view = std::move(view), numIterations](Fractal &f) {
        f.RecenterViewCalc(view);
        f.SetNumIterations<IterTypeFull>(numIterations);
    });
}

} // namespace FractalShark
