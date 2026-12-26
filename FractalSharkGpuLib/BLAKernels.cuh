#pragma once
#include "PixelEscape.h"

namespace FractalShark {

template <class HDRFloatType> struct SharedMemStruct {
    using GPUBLA_TYPE = BLA<HDRFloatType>;
    const GPUBLA_TYPE *__restrict__ altB[32];
};

// A failed endpoint does not identify which update escaped. Keep the original
// state for scalar fallback and commit only accepted, readable endpoints.
// Both CUDA formats chain jumps with the same budget and rebase policy.
template <class IterType, class T, class Orbit, class Table>
__device__ void
TryBlaJumps(Orbit &orbit,
            Table &table,
            SharedMemStruct<T> *shared,
            IterType limit,
            IterType &count,
            IterType &cursor,
            const T &offsetX,
            const T &offsetY,
            T &dx,
            T &dy,
            T &deltaSquared)
{
    while (count < limit) {
        const auto *row = table.LookupBackwards(shared->altB, cursor, deltaSquared);
        if (!row)
            break;
        const int length = row->getL();
        if (length <= 0 || static_cast<IterType>(length) >= limit - count ||
            static_cast<IterType>(length) >= orbit.GetCountOrbitEntries() - cursor)
            break;
        const auto endpoint = cursor + static_cast<IterType>(length);
        T nextX = dx, nextY = dy;
        row->getValue(nextX, nextY, offsetX, offsetY);
        T x, y;
        orbit.GetIterRandom(endpoint, x, y);
        x = x + nextX;
        y = y + nextY;
        T normSquared = x * x + y * y;
        HdrReduce(normSquared);
        if (!WithinPixelBailout(normSquared))
            break;

        count += length;
        deltaSquared = nextX * nextX + nextY * nextY;
        HdrReduce(deltaSquared);
        if (endpoint == orbit.GetCountOrbitEntries() - 1 ||
            HdrCompareToBothPositiveReducedLT(normSquared, deltaSquared)) {
            dx = x;
            dy = y;
            deltaSquared = normSquared;
            cursor = 0;
        } else {
            dx = nextX;
            dy = nextY;
            cursor = endpoint;
        }
    }
}

template <typename IterType, int32_t LM2>
__global__ void
mandel_1x_double_perturb_bla(
    IterType *OutputIterMatrix,
    AntialiasedColors OutputColorMatrix,
    GPUPerturbSingleResults<IterType, double, PerturbExtras::Disable> PerturbDouble,
    GPU_BLAS<IterType, double, BLA<double>, LM2> doubleBlas,
    int width,
    int height,
    double cx,
    double cy,
    double dx,
    double dy,
    double centerX,
    double centerY,
    IterType limit)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;

    using GPUBLA_TYPE = BLA<double>;
    char __shared__ SharedMem[sizeof(SharedMemStruct<double>)];
    auto *shared = reinterpret_cast<SharedMemStruct<double> *>(SharedMem);

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        GPUBLA_TYPE **elts = doubleBlas.GetB();

        for (size_t i = 0; i < doubleBlas.m_NumLevels; i++) {
            shared->altB[i] = elts[i];
        }
    }

    __syncthreads();
    if (X >= width || Y >= height)
        return;
    const auto idx = ConvertLocToIndex(X, Y, width);
    if (PerturbDouble.GetCountOrbitEntries() < 2) {
        OutputIterMatrix[idx] = 0;
        return;
    }

    IterType iter = 0;
    IterType RefIteration = 0;
    double DeltaReal = dx * X - centerX;
    double DeltaImaginary = -dy * Y - centerY;

    double DeltaSub0X = DeltaReal;
    double DeltaSub0Y = DeltaImaginary;
    double DeltaSubNX = 0;
    double DeltaSubNY = 0;
    double DeltaNormSquared = 0;

    while (iter < limit) {
        TryBlaJumps(PerturbDouble,
                    doubleBlas,
                    shared,
                    limit,
                    iter,
                    RefIteration,
                    DeltaSub0X,
                    DeltaSub0Y,
                    DeltaSubNX,
                    DeltaSubNY,
                    DeltaNormSquared);
        const double DeltaSubNXOrig = DeltaSubNX;
        const double DeltaSubNYOrig = DeltaSubNY;

        double tempZX;
        double tempZY;
        PerturbDouble.GetIterRandom(RefIteration, tempZX, tempZY);

        DeltaSubNX = DeltaSubNXOrig * (tempZX * 2 + DeltaSubNXOrig) -
                     DeltaSubNYOrig * (tempZY * 2 + DeltaSubNYOrig) + DeltaSub0X;
        DeltaSubNY = DeltaSubNXOrig * (tempZY * 2 + DeltaSubNYOrig) +
                     DeltaSubNYOrig * (tempZX * 2 + DeltaSubNXOrig) + DeltaSub0Y;

        ++RefIteration;

        PerturbDouble.GetIterRandom(RefIteration, tempZX, tempZY);
        tempZX = tempZX + DeltaSubNX;
        tempZY = tempZY + DeltaSubNY;

        const double normSquared = tempZX * tempZX + tempZY * tempZY;
        DeltaNormSquared = DeltaSubNX * DeltaSubNX + DeltaSubNY * DeltaSubNY;

        if (!WithinPixelBailout(normSquared)) {
            break;
        }

        if (normSquared < DeltaNormSquared || RefIteration >= PerturbDouble.GetCountOrbitEntries() - 1) {
            DeltaSubNX = tempZX;
            DeltaSubNY = tempZY;
            DeltaNormSquared = normSquared;
            RefIteration = 0;
        }

        ++iter;
    }

    OutputIterMatrix[idx] = iter;
}

template <typename IterType, class HDRFloatType, int32_t LM2>
__global__ void
//__launch_bounds__(NB_THREADS_W * NB_THREADS_H, 2)
mandel_1xHDR_float_perturb_bla(
    IterType *OutputIterMatrix,
    AntialiasedColors OutputColorMatrix,
    GPUPerturbSingleResults<IterType, HDRFloatType, PerturbExtras::Disable> Perturb,
    GPU_BLAS<IterType, HDRFloatType, BLA<HDRFloatType>, LM2> blas,
    int width,
    int height,
    const HDRFloatType cx,
    const HDRFloatType cy,
    const HDRFloatType dx,
    const HDRFloatType dy,
    const HDRFloatType centerX,
    const HDRFloatType centerY,
    IterType limit)
{
    const int X = blockIdx.x * blockDim.x + threadIdx.x;
    const int Y = blockIdx.y * blockDim.y + threadIdx.y;

    using GPUBLA_TYPE = BLA<HDRFloatType>;
    char __shared__ SharedMem[sizeof(SharedMemStruct<HDRFloatType>)];
    auto *shared = reinterpret_cast<SharedMemStruct<HDRFloatType> *>(SharedMem);

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        GPUBLA_TYPE **elts = blas.GetB();

        for (size_t i = 0; i < blas.m_NumLevels; i++) {
            shared->altB[i] = elts[i];
        }
    }

    __syncthreads();
    if (X >= width || Y >= height)
        return;
    const auto idx = ConvertLocToIndex(X, Y, width);
    if (Perturb.GetCountOrbitEntries() < 2) {
        OutputIterMatrix[idx] = 0;
        return;
    }

    IterType iter = 0;
    IterType RefIteration = 0;
    const HDRFloatType DeltaReal = dx * X - centerX;
    const HDRFloatType DeltaImaginary = -dy * Y - centerY;

    const HDRFloatType DeltaSub0X = DeltaReal;
    const HDRFloatType DeltaSub0Y = DeltaImaginary;
    HDRFloatType DeltaSubNX = HDRFloatType(0);
    HDRFloatType DeltaSubNY = HDRFloatType(0);
    HDRFloatType DeltaNormSquared = HDRFloatType(0);

    while (iter < limit) {

        const HDRFloatType DeltaSubNXOrig = DeltaSubNX;
        const HDRFloatType DeltaSubNYOrig = DeltaSubNY;

        HDRFloatType tempMulX2;
        HDRFloatType tempMulY2;
        Perturb.GetIterRandomX2(RefIteration, tempMulX2, tempMulY2);

        ++RefIteration;

        const auto tempSum1 = (tempMulY2 + DeltaSubNYOrig);
        const auto tempSum2 = (tempMulX2 + DeltaSubNXOrig);

        HDRFloatType::custom_perturb2(DeltaSubNX,
                                      DeltaSubNY,
                                      DeltaSubNXOrig,
                                      tempSum2,
                                      DeltaSubNYOrig,
                                      tempSum1,
                                      DeltaSub0X,
                                      DeltaSub0Y);

        HDRFloatType tempVal1X;
        HDRFloatType tempVal1Y;
        Perturb.GetIterRandom(RefIteration, tempVal1X, tempVal1Y);

        const HDRFloatType tempZX = tempVal1X + DeltaSubNX;
        const HDRFloatType tempZY = tempVal1Y + DeltaSubNY;
        HDRFloatType normSquared = tempZX * tempZX + tempZY * tempZY;
        HdrReduce(normSquared);

        if (WithinPixelBailout(normSquared)) {
            DeltaNormSquared = DeltaSubNX * DeltaSubNX + DeltaSubNY * DeltaSubNY;
            HdrReduce(DeltaNormSquared);

            if (HdrCompareToBothPositiveReducedLT(normSquared, DeltaNormSquared) ||
                RefIteration >= Perturb.GetCountOrbitEntries() - 1) {
                DeltaSubNX = tempZX;
                DeltaSubNY = tempZY;
                DeltaNormSquared = normSquared;
                RefIteration = 0;
            }

            ++iter;
        } else {
            break;
        }

        TryBlaJumps(Perturb,
                    blas,
                    shared,
                    limit,
                    iter,
                    RefIteration,
                    DeltaSub0X,
                    DeltaSub0Y,
                    DeltaSubNX,
                    DeltaSubNY,
                    DeltaNormSquared);
    }

    OutputIterMatrix[idx] = iter;
}

} // namespace FractalShark
