#pragma once
#include "GPU_LAv3Reference.h"
#include "LAv3Step.h"

template <class IterType, class T, class SubType, PerturbExtras Extras>
__global__ void
mandel_1xHDR_float_perturb_lav3(IterType *output,
                                GPUPerturbSingleResults<IterType, T, Extras> orbit,
                                GPU_LAReference<IterType, T, SubType> reference,
                                int width,
                                int height,
                                T dx,
                                T dy,
                                T centerX,
                                T centerY,
                                IterType limit)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;
    using Row = GPU_LAInfoDeep<IterType, T, SubType>;
    using Complex = typename Row::HDRFloatComplex;
    constexpr bool isHdr = Row::IsHDR;
    const T offsetX = dx * T(x) - centerX;
    const T offsetY = -dy * T(y) - centerY;
    const Complex dc{offsetX, offsetY};
    Complex delta{T{0}, T{0}};
    IterType count = 0;
    IterType cursor = 0;
    FractalShark::LAv3::Table<GPU_LAReference<IterType, T, SubType>> table{reference};
    // Initialization, including the optional full-period transform, runs once.
    reference.InitializePixel(limit, dc, count, delta);
    FractalShark::LAv3::Traverse<false>(table, limit, dc, T{0}, count, cursor, delta);
    T deltaX = delta.getRe();
    T deltaY = delta.getIm();
    const T bailoutSquared{256.0f};
    while (count < limit) {
        // Recreate decompression state only at a handoff or scalar reset.
        typename GPUPerturbSingleResults<IterType, T, Extras>::SeqWorkspace workspace{orbit, cursor};
        while (count < limit) {
            const T oldX{deltaX};
            const T oldY{deltaY};
            T tempMulX2 = workspace.zx * T{2};
            T tempMulY2 = workspace.zy * T{2};
            ++cursor;
            const auto tempSum1{tempMulY2 + oldY};
            const auto tempSum2{tempMulX2 + oldX};
            if constexpr (std::is_same<T, HDRFloat<CudaDblflt<dblflt>>>::value) {
                T::custom_perturb3(deltaX, deltaY, oldX, tempSum2, oldY, tempSum1, offsetX, offsetY);
            } else if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value ||
                                 std::is_same<T, CudaDblflt<dblflt>>::value) {
                deltaX = oldX * tempSum2 - oldY * tempSum1 + offsetX;
                HdrReduce(deltaX);
                deltaY = oldX * tempSum1 + oldY * tempSum2 + offsetY;
                HdrReduce(deltaY);
            } else {
                T::custom_perturb2(deltaX, deltaY, oldX, tempSum2, oldY, tempSum1, offsetX, offsetY);
            }
            orbit.GetIterSeq(workspace);
            T tempVal1X = workspace.zx;
            T tempVal1Y = workspace.zy;
            const T tempZX{tempVal1X + deltaX};
            const T tempZY{tempVal1Y + deltaY};
            T normSquared;
            if constexpr (isHdr) {
                normSquared = {HdrReduce(tempZX.square() + tempZY.square())};
            } else {
                normSquared = {tempZX * tempZX + tempZY * tempZY};
            }
            const bool withinBailout = [&] {
                if constexpr (isHdr) {
                    return normSquared.getMantissa() == SubType{0} ||
                           normSquared.compareToBothPositiveReduced(bailoutSquared) <= 0;
                } else {
                    return normSquared <= bailoutSquared;
                }
            }();
            if (withinBailout) {
                T deltaNormSquared;
                if constexpr (isHdr) {
                    deltaNormSquared = {HdrReduce(deltaX.square() + deltaY.square())};
                } else {
                    deltaNormSquared = {deltaX * deltaX + deltaY * deltaY};
                }

                ++count;
                if (count == limit)
                    break;
                if (HdrCompareToBothPositiveReducedLT(normSquared, deltaNormSquared) ||
                    cursor >= orbit.GetCountOrbitEntries() - 1) {
                    cursor = 0;
                    deltaX = tempZX;
                    deltaY = tempZY;
                    Complex candidate{deltaX, deltaY};
                    if (FractalShark::LAv3::Traverse<true>(
                            table, limit, dc, normSquared, count, cursor, candidate)) {
                        deltaX = candidate.getRe();
                        deltaY = candidate.getIm();
                    }
                    break;
                }
            } else {
                // The escaping attempt is excluded from the stored count.
                output[ConvertLocToIndex(x, y, width)] = count;
                return;
            }
        }
    }
    output[ConvertLocToIndex(x, y, width)] = count;
}
