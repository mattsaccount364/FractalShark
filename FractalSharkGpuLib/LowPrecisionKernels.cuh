#pragma once
#include "PixelEscape.h"

namespace FractalShark {

// Unit steps credit only accepted candidates. The optional coarse modes
// deliberately count the entire last group, including a failing endpoint.
// The public limit is at most INT{32,64}_MAX-1, leaving room for 15 more.
template <int batchSize, class IterType, class Step, class Inside>
__device__ IterType
DirectCount(IterType limit, Step step, Inside inside)
{
    static_assert(batchSize > 0 && batchSize <= 16);
    IterType count = 0;
    while (count < limit) {
#pragma unroll
        for (int j = 0; j < batchSize; ++j)
            step();
        if constexpr (batchSize == 1) {
            if (!inside())
                break;
            ++count;
        } else {
            if (count > std::numeric_limits<IterType>::max() - batchSize)
                return std::numeric_limits<IterType>::max();
            count += batchSize;
            if (!inside())
                break;
        }
    }
    return count;
}

template <typename IterType>
__global__ void
mandel_4x_float(IterType *OutputIterMatrix,
                AntialiasedColors OutputColorMatrix,
                int width,
                int height,
                GQF::gqf_real cx,
                GQF::gqf_real cy,
                GQF::gqf_real dx,
                GQF::gqf_real dy,
                IterType limit)
{

    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, height - Y - 1, width);

    GQF::gqf_real x = GQF::make_qf(0.0f, 0.0f, 0.0f, 0.0f);
    GQF::gqf_real y = GQF::make_qf(0.0f, 0.0f, 0.0f, 0.0f);

    GQF::gqf_real y0;
    GQF::gqf_real yQf = GQF::make_qf(Y, 0.0f, 0.0f, 0.0f);
    y0 = GQF::operator+(cy, GQF::operator*(dy, yQf));

    GQF::gqf_real x0;
    GQF::gqf_real xQf = GQF::make_qf(X, 0.0f, 0.0f, 0.0f);
    x0 = GQF::operator+(cx, GQF::operator*(dx, xQf));

    GQF::gqf_real zrsqr = GQF::sqr(x);
    GQF::gqf_real zisqr = GQF::sqr(y);
    auto step = [&]() {
        y = GQF::operator*(x, y);
        y = GQF::mul_pwr2(y, 2.0f); // Multiply by two
        y = GQF::operator+(y, y0);
        x = GQF::operator+(GQF::operator-(zrsqr, zisqr), x0);
        zrsqr = GQF::sqr(x);
        zisqr = GQF::sqr(y);
    };
    OutputIterMatrix[idx] = DirectCount<1>(limit, step, [&] {
        const auto norm = GQF::operator+(zrsqr, zisqr);
        return isfinite(norm.x) && isfinite(norm.y) && isfinite(norm.z) && isfinite(norm.w) &&
               !GQF::operator<=(GQF::make_qf(PixelBailoutSquared, 0, 0, 0), norm);
    });
}

template <typename IterType>
__global__ void
mandel_4x_double(IterType *OutputIterMatrix,
                 AntialiasedColors OutputColorMatrix,
                 int width,
                 int height,
                 GQD::gqd_real cx,
                 GQD::gqd_real cy,
                 GQD::gqd_real dx,
                 GQD::gqd_real dy,
                 IterType limit)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, height - Y - 1, width);

    GQD::gqd_real x = GQD::make_qd(0, 0, 0, 0);
    GQD::gqd_real y = GQD::make_qd(0, 0, 0, 0);
    GQD::gqd_real y0;
    y0 = GQD::operator+(cy, GQD::operator*(dy, Y));

    GQD::gqd_real x0;
    x0 = GQD::operator+(cx, GQD::operator*(dx, X));

    GQD::gqd_real zrsqr = GQD::operator*(x, x);
    GQD::gqd_real zisqr = GQD::operator*(y, y);
    auto step = [&]() {
        y = GQD::operator*(x, y);
        y = GQD::operator*(y, 2.0); // Multiply by two
        y = GQD::operator+(y, y0);
        x = GQD::operator+(GQD::operator-(zrsqr, zisqr), x0);
        zrsqr = GQD::operator*(x, x);
        zisqr = GQD::operator*(y, y);
    };
    OutputIterMatrix[idx] = DirectCount<1>(limit, step, [&] {
        const auto norm = GQD::operator+(zrsqr, zisqr);
        return isfinite(norm.x) && isfinite(norm.y) && isfinite(norm.z) && isfinite(norm.w) &&
               !GQD::operator<=(GQD::make_qd(PixelBailoutSquared, 0, 0, 0), norm);
    });
}

template <typename IterType>
__global__ void
mandel_2x_double(IterType *OutputIterMatrix,
                 AntialiasedColors OutputColorMatrix,
                 int width,
                 int height,
                 dbldbl cx,
                 dbldbl cy,
                 dbldbl dx,
                 dbldbl dy,
                 IterType limit)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, height - Y - 1, width);

    dbldbl cx2 = add_double_to_dbldbl(cx.y, cx.x);
    dbldbl cy2 = add_double_to_dbldbl(cy.y, cy.x);

    dbldbl dx2 = add_double_to_dbldbl(dx.y, dx.x);
    dbldbl dy2 = add_double_to_dbldbl(dy.y, dy.x);

    dbldbl X2 = add_double_to_dbldbl(X, 0);
    dbldbl Y2 = add_double_to_dbldbl(Y, 0);

    dbldbl x0;
    x0 = add_dbldbl(cx2, mul_dbldbl(dx2, X2));

    dbldbl y0 = add_dbldbl(cy2, mul_dbldbl(dy2, Y2));

    dbldbl x = add_double_to_dbldbl(0, 0);
    dbldbl y = add_double_to_dbldbl(0, 0);

    dbldbl xtemp;
    const dbldbl two = add_double_to_dbldbl(2.0, 0);

    dbldbl zrsqr = sqr_dbldbl(x);
    dbldbl zisqr = sqr_dbldbl(y);

    auto step = [&]() {
        xtemp = add_dbldbl(sub_dbldbl(zrsqr, zisqr), x0);
        y = add_dbldbl(mul_dbldbl(two, mul_dbldbl(x, y)), y0);
        x = xtemp;
        zrsqr = sqr_dbldbl(x);
        zisqr = sqr_dbldbl(y);
    };
    OutputIterMatrix[idx] = DirectCount<1>(limit, step, [&] {
        const auto norm = add_dbldbl(zrsqr, zisqr);
        return WithinPixelBailout(norm.y, norm.x);
    });
}

template <typename IterType, int batchSize>
__global__ void
mandel_1x_double(IterType *OutputIterMatrix,
                 AntialiasedColors OutputColorMatrix,
                 int width,
                 int height,
                 double cx,
                 double cy,
                 double dx,
                 double dy,
                 IterType limit)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, height - Y - 1, width);

    double x0 = cx + dx * X;
    double y0 = cy + dy * Y;

    double x = 0.0;
    double y = 0.0;

    double xtemp, xtemp2;
    double ytemp;

    auto step = [&]() {
        ytemp = __fma_rd(-y, y, x0);
        xtemp = __fma_rd(x, x, ytemp);
        xtemp2 = 2.0 * x;
        y = __fma_rd(xtemp2, y, y0);
        x = xtemp;
    };

    OutputIterMatrix[idx] =
        DirectCount<batchSize>(limit, step, [&] { return WithinPixelBailout(x * x + y * y); });
}

template <typename IterType, int batchSize>
__global__ void
mandel_2x_float(IterType *OutputIterMatrix,
                AntialiasedColors OutputColorMatrix,
                int width,
                int height,
                dblflt cx,
                dblflt cy,
                dblflt dx,
                dblflt dy,
                IterType limit)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, height - Y - 1, width);

    dblflt cx2 = add_float_to_dblflt(cx.head, cx.tail);
    dblflt cy2 = add_float_to_dblflt(cy.head, cy.tail);

    dblflt dx2 = add_float_to_dblflt(dx.head, dx.tail);
    dblflt dy2 = add_float_to_dblflt(dy.head, dy.tail);

    dblflt X2 = add_float_to_dblflt(X, 0);
    dblflt Y2 = add_float_to_dblflt(Y, 0);

    dblflt x0;
    x0 = add_dblflt(cx2, mul_dblflt(dx2, X2));

    dblflt y0;
    y0 = add_dblflt(cy2, mul_dblflt(dy2, Y2));

    dblflt x = {};
    dblflt y = {};

    dblflt zrsqr = {};
    dblflt zisqr = {};

    auto step = [&]() {
        y = mul_dblflt2x(x, y);
        y = add_dblflt(y, y0);
        x = sub_dblflt(zrsqr, zisqr);
        x = add_dblflt(x, x0);
        zrsqr = sqr_dblflt(x);
        zisqr = sqr_dblflt(y);
    };

    OutputIterMatrix[idx] = DirectCount<batchSize>(limit, step, [&] {
        const auto norm = add_dblflt(zrsqr, zisqr);
        return WithinPixelBailout(norm.head, norm.tail);
    });
}

template <typename IterType, int batchSize>
__global__ void
mandel_hdr_float(IterType *OutputIterMatrix,
                 AntialiasedColors OutputColorMatrix,
                 int width,
                 int height,
                 HDRFloat<CudaDblflt<dblflt>> cx,
                 HDRFloat<CudaDblflt<dblflt>> cy,
                 HDRFloat<CudaDblflt<dblflt>> dx,
                 HDRFloat<CudaDblflt<dblflt>> dy,
                 IterType limit)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, height - Y - 1, width);

    HDRFloat<CudaDblflt<dblflt>> X2{(float)X};
    HDRFloat<CudaDblflt<dblflt>> Y2{(float)Y};

    X2.Reduce();
    Y2.Reduce();

    HDRFloat<CudaDblflt<dblflt>> x0{cx + dx * X2};
    HDRFloat<CudaDblflt<dblflt>> y0{cy + dy * Y2};

    x0.Reduce();
    y0.Reduce();

    HDRFloat<CudaDblflt<dblflt>> x{};
    HDRFloat<CudaDblflt<dblflt>> y{};

    HDRFloat<CudaDblflt<dblflt>> zrsqr{};
    HDRFloat<CudaDblflt<dblflt>> zisqr{};

    HDRFloat<CudaDblflt<dblflt>> normSquared{};

    HDRFloat<CudaDblflt<dblflt>> Two{2.0f};

    auto step = [&]() {
        y.Reduce();
        x.Reduce();
        y = x * y * Two + y0;
        x = zrsqr - zisqr + x0;
        zrsqr = x * x;
        zrsqr.Reduce();
        zisqr = y * y;
        zisqr.Reduce();
        normSquared = zrsqr + zisqr;
        normSquared.Reduce();
    };

    OutputIterMatrix[idx] =
        DirectCount<batchSize>(limit, step, [&] { return WithinPixelBailout(normSquared); });
}

template <typename IterType, int batchSize>
__global__ void
mandel_1x_float(IterType *OutputIterMatrix,
                AntialiasedColors OutputColorMatrix,
                int width,
                int height,
                float cx,
                float cy,
                float dx,
                float dy,
                IterType limit)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, height - Y - 1, width);

    float x0 = cx + dx * X;
    float y0 = cy + dy * Y;

    float x = 0.0f;
    float y = 0.0f;

    float xtemp, xtemp2;
    float ytemp;

    auto step = [&]() {
        ytemp = __fmaf_rd(-y, y, x0);
        xtemp = __fmaf_rd(x, x, ytemp);
        xtemp2 = 2.0f * x;
        y = __fmaf_rd(xtemp2, y, y0);
        x = xtemp;
    };

    OutputIterMatrix[idx] =
        DirectCount<batchSize>(limit, step, [&] { return WithinPixelBailout(x * x + y * y); });
}

} // namespace FractalShark
