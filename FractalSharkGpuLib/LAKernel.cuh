#pragma once
#include "PixelEscape.h"

namespace FractalShark {

template <typename IterType, class T, class SubType, LAv2Mode Mode, class Orbit>
__global__ void
//__launch_bounds__(NB_THREADS_W * NB_THREADS_H, 2)
mandel_1xHDR_float_perturb_lav2(IterType *OutputIterMatrix,
                                AntialiasedColors OutputColorMatrix,
                                Orbit Perturb,
                                GPU_LAReference<IterType, T, SubType> LaReference, // "copy"
                                int width,
                                int height,
                                int antialiasing,
                                const T cx,
                                const T cy,
                                const T dx,
                                const T dy,
                                const T centerX,
                                const T centerY,
                                IterType maxIterations)
{
    static constexpr bool IsHDR = std::is_same_v<T, FractalShark::HDRFloat<float>> ||
                                  std::is_same_v<T, FractalShark::HDRFloat<double>> ||
                                  std::is_same_v<T, FractalShark::HDRFloat<CudaDblflt<MattDblflt>>> ||
                                  std::is_same_v<T, FractalShark::HDRFloat<CudaDblflt<dblflt>>>;

    const int X = blockIdx.x * blockDim.x + threadIdx.x;
    const int Y = blockIdx.y * blockDim.y + threadIdx.y;

    if (X >= width || Y >= height)
        return;

    size_t idx = ConvertLocToIndex(X, Y, width);
    // Both public modes finish with perturbation. Invalid is only a host
    // configuration sentinel and must never generate a kernel.
    static_assert(Mode == LAv2Mode::Full || Mode == LAv2Mode::PO);

    IterType iter = 0;
    IterType RefIteration = 0;
    const T DeltaReal = dx * T(X) - centerX;
    const T DeltaImaginary = -dy * T(Y) - centerY;

    const T DeltaSub0X = DeltaReal;
    const T DeltaSub0Y = DeltaImaginary;
    T DeltaSubNX = T(0.0f);
    T DeltaSubNY = T(0.0f);

    static constexpr bool ConditionalResult =
        std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, CudaDblflt<dblflt>>;
    using TComplex = typename std::
        conditional<ConditionalResult, FloatComplex<SubType>, HDRFloatComplex<SubType>>::type;

    ////////////
    TComplex DeltaSub0;
    TComplex DeltaSubN;

    DeltaSub0 = {DeltaReal, DeltaImaginary};
    DeltaSubN = {T(0), T(0)};

    if constexpr (Mode == LAv2Mode::Full) {
        TComplex complex0{};
        const auto readOrbit = [&](IterType index) {
            T real;
            T imaginary;
            Perturb.GetIterRandom(index, real, imaginary);
            return TComplex{real, imaginary};
        };
        FractalShark::LA::AdvancePixel(LaReference,
                                       maxIterations,
                                       DeltaSub0,
                                       Perturb.GetCountOrbitEntries() - 1,
                                       Perturb.GetPeriodMaybeZero(),
                                       readOrbit,
                                       iter,
                                       RefIteration,
                                       DeltaSubN,
                                       complex0);
    }

    {
        DeltaSubNX = DeltaSubN.getRe();
        DeltaSubNY = DeltaSubN.getIm();

        //////////////////////

        auto perturbLoop = [&](IterType maxIterations) {
            // CPU and CUDA LA v2 use the same squared bailout. Check fuel
            // before reading the next sample, including after a full LA jump.
            if (iter >= maxIterations)
                return;

            typename Orbit::SeqWorkspace workspace{Perturb, RefIteration};

            while (iter < maxIterations) {
                const T DeltaSubNXOrig{DeltaSubNX};
                const T DeltaSubNYOrig{DeltaSubNY};

                T tempMulX2 = workspace.zx * T{2};
                T tempMulY2 = workspace.zy * T{2};

                ++RefIteration;

                const auto tempSum1{tempMulY2 + DeltaSubNYOrig};
                const auto tempSum2{tempMulX2 + DeltaSubNXOrig};

                if constexpr (std::is_same_v<T, HDRFloat<CudaDblflt<dblflt>>>) {
                    T::custom_perturb3(DeltaSubNX,
                                       DeltaSubNY,
                                       DeltaSubNXOrig,
                                       tempSum2,
                                       DeltaSubNYOrig,
                                       tempSum1,
                                       DeltaSub0X,
                                       DeltaSub0Y);
                } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                                     std::is_same_v<T, CudaDblflt<dblflt>>) {
                    DeltaSubNX = DeltaSubNXOrig * tempSum2 - DeltaSubNYOrig * tempSum1 + DeltaSub0X;
                    HdrReduce(DeltaSubNX);

                    DeltaSubNY = DeltaSubNXOrig * tempSum1 + DeltaSubNYOrig * tempSum2 + DeltaSub0Y;
                    HdrReduce(DeltaSubNY);
                } else {
                    // DeltaSubNX =
                    //     DeltaSubNXOrig * tempSum2 -
                    //     DeltaSubNYOrig * tempSum1 +
                    //     DeltaSub0X;
                    // HdrReduce(DeltaSubNX);

                    // DeltaSubNY =
                    //     DeltaSubNXOrig * tempSum1 +
                    //     DeltaSubNYOrig * tempSum2 +
                    //     DeltaSub0Y;
                    // HdrReduce(DeltaSubNY);
                    T::custom_perturb2(DeltaSubNX,
                                       DeltaSubNY,
                                       DeltaSubNXOrig,
                                       tempSum2,
                                       DeltaSubNYOrig,
                                       tempSum1,
                                       DeltaSub0X,
                                       DeltaSub0Y);
                }

                Perturb.GetIterSeq(workspace);
                T tempVal1X = workspace.zx;
                T tempVal1Y = workspace.zy;

                const T tempZX{tempVal1X + DeltaSubNX};
                const T tempZY{tempVal1Y + DeltaSubNY};
                T normSquared;
                if constexpr (IsHDR) {
                    normSquared = {HdrReduce(tempZX.square() + tempZY.square())};
                } else {
                    normSquared = {tempZX * tempZX + tempZY * tempZY};
                }

                if (WithinPixelBailout(normSquared)) {
                    T DeltaNormSquared;
                    if constexpr (IsHDR) {
                        DeltaNormSquared = {HdrReduce(DeltaSubNX.square() + DeltaSubNY.square())};
                    } else {
                        DeltaNormSquared = {DeltaSubNX * DeltaSubNX + DeltaSubNY * DeltaSubNY};
                    }

                    if (HdrCompareToBothPositiveReducedLT(normSquared, DeltaNormSquared) ||
                        RefIteration >= Perturb.GetCountOrbitEntries() - 1) {
                        DeltaSubNX = tempZX;
                        DeltaSubNY = tempZY;
                        RefIteration = 0;

                        workspace = {Perturb, RefIteration};
                    }

                    ++iter;
                } else {
                    break;
                }
            }
        };

        perturbLoop(maxIterations);
    }

    OutputIterMatrix[idx] = iter;
}

} // namespace FractalShark
