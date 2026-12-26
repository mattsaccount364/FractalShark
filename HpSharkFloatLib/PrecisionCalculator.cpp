#include "PrecisionCalculator.h"
#include "CudaDblflt.h"
#include "HDRFloat.h"
#include "PointZoomBBConverter.h"
#include "dblflt.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace FractalShark {

namespace PrecisionCalculator {

uint64_t
GetPrecision(const PointZoomBBConverter &converter, bool requiresReuse)
{
    return GetPrecision(converter.GetMinX(),
                        converter.GetMinY(),
                        converter.GetMaxX(),
                        converter.GetMaxY(),
                        requiresReuse);
}

uint64_t
GetPrecision(const HighPrecision &minX,
             const HighPrecision &minY,
             const HighPrecision &maxX,
             const HighPrecision &maxY,
             bool requiresReuse)
{
    // The differences already own storage at the precision of their left
    // operands. Taking their magnitudes in place keeps the same rounding.
    auto deltaX = maxX - minX;
    auto deltaY = maxY - minY;
    mpf_abs(deltaX.backend(), deltaX.backend());
    mpf_abs(deltaY.backend(), deltaY.backend());

    return GetPrecision(deltaX, deltaY, requiresReuse);
}

uint64_t
GetPrecision(const HighPrecision &deltaX, const HighPrecision &deltaY, bool requiresReuse)
{
    HDRFloat<double> tempX{deltaX};
    HDRFloat<double> tempY{deltaY};

    return GetPrecision(tempX, tempY, requiresReuse);
}

template <typename T> struct UnsupportedType {
    static void
    trigger()
    {
        static_assert(!std::is_same_v<T, T>, "Unsupported type for GetPrecision: ");
    }
};

template <typename T>
uint64_t
GetPrecision(const T &radiusX, const T &radiusY, bool requiresReuse)
{
    int tempExpX;
    int tempExpY;

    if constexpr (!std::is_same_v<T, HDRFloat<float>> && !std::is_same_v<T, HDRFloat<double>> &&
                  !std::is_same_v<T, float> && !std::is_same_v<T, double> &&
                  !std::is_same_v<T, CudaDblflt<MattDblflt>> &&
                  !std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>>>) {
        UnsupportedType<T>::trigger();
    }

    if constexpr (std::is_same_v<T, HDRFloat<float>> || std::is_same_v<T, HDRFloat<double>>) {
        tempExpX = radiusX.getExp();
        tempExpY = radiusY.getExp();
    } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        std::ignore = std::frexp(radiusX, &tempExpX);
        std::ignore = std::frexp(radiusY, &tempExpY);
    } else if constexpr (std::is_same_v<T, CudaDblflt<MattDblflt>>) {
        std::ignore = std::frexp(radiusX.d.head, &tempExpX);
        std::ignore = std::frexp(radiusY.d.head, &tempExpY);
    } else if constexpr (std::is_same_v<HDRFloat<CudaDblflt<MattDblflt>>, T>) {
        tempExpX = radiusX.getExp();
        tempExpY = radiusY.getExp();
    }

    uint64_t larger = static_cast<uint64_t>(std::max(std::abs(tempExpX), std::abs(tempExpY)));

    if (requiresReuse) {
        larger += AuthoritativeReuseExtraPrecisionInBits;
    } else {
        larger += AuthoritativeMinExtraPrecisionInBits;
    }
    return larger;
}

template uint64_t GetPrecision(const HDRFloat<double> &radiusX,
                               const HDRFloat<double> &radiusY,
                               bool requiresReuse);
template uint64_t GetPrecision(const HDRFloat<float> &radiusX,
                               const HDRFloat<float> &radiusY,
                               bool requiresReuse);
template uint64_t GetPrecision(const HDRFloat<CudaDblflt<MattDblflt>> &radiusX,
                               const HDRFloat<CudaDblflt<MattDblflt>> &radiusY,
                               bool requiresReuse);
template uint64_t GetPrecision(const double &radiusX, const double &radiusY, bool requiresReuse);
template uint64_t GetPrecision(const float &radiusX, const float &radiusY, bool requiresReuse);
template uint64_t GetPrecision(const CudaDblflt<MattDblflt> &radiusX,
                               const CudaDblflt<MattDblflt> &radiusY,
                               bool requiresReuse);
} // namespace PrecisionCalculator

} // namespace FractalShark
