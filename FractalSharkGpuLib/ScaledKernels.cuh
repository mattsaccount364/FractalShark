#pragma once

namespace FractalShark {

// Scaled perturbation for both kernels below.
//
// Let Z be the reference iterate at parameter C and z = Z + delta the pixel
// iterate at C + deltaC. Subtract the two Mandelbrot updates to get
//
//     delta' = (Z + delta)^2 + C + deltaC - (Z^2 + C)
//            = 2*Z*delta + delta^2 + deltaC.
//
// A tiny delta may round to zero in a float. Keep a positive real scale S
// in the wider format and store w = delta/S and u = deltaC/S. Substituting
// delta = S*w and dividing by the SAME S for this step gives
//
//     w' = 2*Z*w + S*w^2 + u.
//
// Only the quadratic term retains a factor of S. Even when the narrow copy
// s of S rounds to zero, the linear term can still amplify a small offset.
// Starting at Z = w = 0 with S = |deltaC| gives |u| = |w'| = 1 for a
// nonzero offset, regardless of how small that offset is in the wide format.
//
// After the update, test z' = Z[next] + S*w' for escape. On a pure rescale
// carry d = S*w'. On a rebase carry d = z' because the new reference is Z[0] = 0.
// In either case choose Snew = |d| and recompute BOTH w = d/Snew and
// u = deltaC/Snew. The pixel parameter stays fixed as its scale changes.
// If d = 0, any positive scale represents it with w = 0. Reuse the initial
// scale, which is one for the reference pixel.
template <class T>
__device__ T
PerturbationScale(T x, T y, T zeroScale)
{
    T squared = x * x + y * y;
    if constexpr (std::is_same_v<T, double>) {
        // A representable offset can have a subnormal or vanishing square
        // (e.g. near the center of View 7). Keep the usual fast square root
        // for ordinary inputs and use a scaled norm only at the range edges.
        if (squared < std::numeric_limits<double>::min() || !isfinite(squared)) {
            return x == 0 && y == 0 ? zeroScale : hypot(x, y);
        }
    } else {
        if (squared.getMantissa() == 0)
            return zeroScale;
        HdrReduce(squared);
    }
    T scale = HdrSqrt(squared);
    HdrReduce(scale);
    return scale;
}

// A normalized pair can straddle a comparison threshold with equal heads.
__device__ bool
ScaledLess(dblflt a, dblflt b)
{
    return a.head < b.head || (a.head == b.head && a.tail < b.tail);
}

inline constexpr float ScaledBailoutSquared = 256.0f;

template <typename IterType, class T>
__global__ void
mandel_1x_float_perturb_scaled(IterType *OutputIterMatrix,
                               AntialiasedColors OutputColorMatrix,
                               GPUPerturbSingleResults<IterType, float, PerturbExtras::Bad> PerturbFloat,
                               GPUPerturbSingleResults<IterType, T, PerturbExtras::Bad> PerturbDouble,
                               int width,
                               int height,
                               T cx,
                               T cy,
                               T dx,
                               T dy,
                               T centerX,
                               T centerY,
                               IterType maxIterations)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;
    // Rescale when |w|^2 reaches the square root of the mantissa budget.
    constexpr float largeMantissa = 1e30f;

    if (X >= width || Y >= height)
        return;

    // Iteration rows include the padding in the last block.
    const size_t idx = static_cast<size_t>(Y) * gridDim.x * blockDim.x + X;

    IterType iter = 0;
    IterType RefIteration = 0;
    T DeltaReal = dx * X - centerX;
    HdrReduce(DeltaReal);

    T DeltaImaginary = -dy * Y - centerY;
    HdrReduce(DeltaImaginary);

    // DeltaReal and DeltaImaginary hold the fixed pixel offset deltaC.
    // DeltaSub0DX/Y hold u, and DeltaSubNWX/Y hold the evolving w.
    const T initialScale = PerturbationScale(DeltaReal, DeltaImaginary, T{1.0f});
    T S = initialScale;
    float DeltaSub0DX = (float)(DeltaReal / S);
    float DeltaSub0DY = (float)(DeltaImaginary / S);
    float DeltaSubNWX = 0;
    float DeltaSubNWY = 0;

    float s = (float)S;
    float twos = 2 * s;
    const float w2threshold = exp(log(largeMantissa) / 2);
    IterType MaxRefIteration = PerturbFloat.GetCountOrbitEntries() - 1;

    const T bailoutSquared{ScaledBailoutSquared};

    while (iter < maxIterations) {
        const GPUReferenceIter<float, PerturbExtras::Bad> *curFloatIter =
            PerturbFloat.ScaledOnlyGetIter(RefIteration);
        const GPUReferenceIter<T, PerturbExtras::Bad> *curDoubleIter =
            PerturbDouble.ScaledOnlyGetIter(RefIteration);

        // At a reset Z[0] is zero. If S also vanished on conversion, the
        // narrow update drops S*w*w and can lose deltaC/S as well. Use the
        // existing wide step once to restart the direction at this scale.
        const bool wideRestart = RefIteration == 0 && iter != 0 && s == 0;
        if (!curFloatIter->bad && !wideRestart) {
            // Write Z = Xr + i*Xi, w = wr + i*wi and u = ur + i*ui.
            // Both right-hand sides need the old wr and wi, hence the Orig copies.
            //
            //     wr' = 2*(Xr*wr - Xi*wi) + s*(wr^2 - wi^2) + ur
            //     wi' = 2*(Xr*wi + Xi*wr) + 2*s*wr*wi + ui
            //         = wr*(2*Xi + twos*wi) + wi*(2*Xr) + ui
            //
            // The real update evaluates the squares as (s*wr)*wr and (s*wi)*wi.
            // The imaginary update factors out wr and uses twos = 2*s.
            const float DeltaSubNWXOrig = DeltaSubNWX;
            const float DeltaSubNWYOrig = DeltaSubNWY;

            DeltaSubNWX = DeltaSubNWXOrig * curFloatIter->x * 2 - DeltaSubNWYOrig * curFloatIter->y * 2 +
                          s * DeltaSubNWXOrig * DeltaSubNWXOrig - s * DeltaSubNWYOrig * DeltaSubNWYOrig +
                          DeltaSub0DX;

            DeltaSubNWY = DeltaSubNWXOrig * (curFloatIter->y * 2 + twos * DeltaSubNWYOrig) +
                          DeltaSubNWYOrig * curFloatIter->x * 2 + DeltaSub0DY;

            ++RefIteration;
            curFloatIter = PerturbFloat.ScaledOnlyGetIter(RefIteration);
            curDoubleIter = PerturbDouble.ScaledOnlyGetIter(RefIteration);

            const float tempZX = curFloatIter->x + DeltaSubNWX * s; // Xxrd

            const float tempZY = curFloatIter->y + DeltaSubNWY * s; // Xxid

            const float normSquared = tempZX * tempZX + tempZY * tempZY;

            const float DeltaSubNWXSquared = DeltaSubNWX * DeltaSubNWX;
            const float DeltaSubNWYSquared = DeltaSubNWY * DeltaSubNWY;
            const float w2 = DeltaSubNWXSquared + DeltaSubNWYSquared;
            const float normDeltaSubN = w2 * s * s;

            // Reject an escaping candidate before either reset, even if
            // cancellation makes |Z + delta| smaller than |delta|.
            if (!(normSquared <= ScaledBailoutSquared))
                break;
            const bool rebase = RefIteration == MaxRefIteration || normSquared < normDeltaSubN;
            if (rebase || w2 >= w2threshold) {
                // Rebasing carries the absolute iterate against Z[0] = 0.
                // Pure rescaling carries the same physical delta and cursor.
                T nextX = static_cast<T>(DeltaSubNWX) * S;
                T nextY = static_cast<T>(DeltaSubNWY) * S;
                if (rebase) {
                    nextX = curDoubleIter->x + nextX;
                    nextY = curDoubleIter->y + nextY;
                    RefIteration = 0;
                }
                S = PerturbationScale(nextX, nextY, initialScale);
                s = static_cast<float>(S);
                twos = 2 * s;
                DeltaSub0DX = static_cast<float>(DeltaReal / S);
                DeltaSub0DY = static_cast<float>(DeltaImaginary / S);
                DeltaSubNWX = static_cast<float>(nextX / S);
                DeltaSubNWY = static_cast<float>(nextY / S);
            }
        } else {
            // A flagged reference needs the wide update before renormalizing.
            T DeltaSubNWXOrig = (T)DeltaSubNWX;
            T DeltaSubNWYOrig = (T)DeltaSubNWY;

            T DoubleTempDeltaSubNWX = DeltaSubNWXOrig * curDoubleIter->x * 2;
            DoubleTempDeltaSubNWX -= DeltaSubNWYOrig * curDoubleIter->y * 2;
            DoubleTempDeltaSubNWX += S * DeltaSubNWXOrig * DeltaSubNWXOrig;
            DoubleTempDeltaSubNWX -= S * DeltaSubNWYOrig * DeltaSubNWYOrig;
            DoubleTempDeltaSubNWX += DeltaReal / S;
            HdrReduce(DoubleTempDeltaSubNWX);

            T DoubleTempDeltaSubNWY =
                DeltaSubNWXOrig * (curDoubleIter->y * 2 + T(2) * S * DeltaSubNWYOrig);
            DoubleTempDeltaSubNWY += DeltaSubNWYOrig * curDoubleIter->x * 2;
            DoubleTempDeltaSubNWY += DeltaImaginary / S;
            HdrReduce(DoubleTempDeltaSubNWY);

            ++RefIteration;
            curFloatIter = PerturbFloat.ScaledOnlyGetIter(RefIteration);
            curDoubleIter = PerturbDouble.ScaledOnlyGetIter(RefIteration);

            const T tempZX = curDoubleIter->x + DoubleTempDeltaSubNWX * S; // Xxrd

            const T tempZY = curDoubleIter->y + DoubleTempDeltaSubNWY * S; // Xxid

            T normSquared = tempZX * tempZX + tempZY * tempZY;
            HdrReduce(normSquared);
            if constexpr (std::is_same_v<T, HDRFloat<float>>) {
                if (normSquared.getMantissa() == 0)
                    normSquared = T{};
            }

            // Compare with a reduced 256, including equality. HDR zero can
            // retain a noncanonical exponent after cancellation.
            if (!HdrCompareToBothPositiveReducedLE(normSquared, bailoutSquared)) {
                break;
            }

            const T TwoS = S * S;
            T normDeltaSubN = DoubleTempDeltaSubNWX * DoubleTempDeltaSubNWX * TwoS +
                              DoubleTempDeltaSubNWY * DoubleTempDeltaSubNWY * TwoS;
            HdrReduce(normDeltaSubN);

            T DeltaSubNWXNew;
            T DeltaSubNWYNew;

            if (HdrCompareToBothPositiveReducedLT(normSquared, normDeltaSubN) ||
                RefIteration == MaxRefIteration) {
                DeltaSubNWXNew = (curDoubleIter->x + DoubleTempDeltaSubNWX * S); // Xxrd, xr
                DeltaSubNWYNew = (curDoubleIter->y + DoubleTempDeltaSubNWY * S); // Xxid, xi

                RefIteration = 0;
            } else {
                DeltaSubNWXNew = DoubleTempDeltaSubNWX * S;
                DeltaSubNWYNew = DoubleTempDeltaSubNWY * S;
            }

            S = PerturbationScale(DeltaSubNWXNew, DeltaSubNWYNew, initialScale);
            s = (float)S;
            twos = 2 * s;

            DeltaSub0DX = (float)(DeltaReal / S);
            DeltaSub0DY = (float)(DeltaImaginary / S);
            DeltaSubNWX = (float)(DeltaSubNWXNew / S);
            DeltaSubNWY = (float)(DeltaSubNWYNew / S);
        }

        ++iter;
    }

    OutputIterMatrix[idx] = iter;
}

template <typename IterType>
__global__ void
mandel_2x_float_perturb_scaled(
    IterType *OutputIterMatrix,
    AntialiasedColors OutputColorMatrix,
    GPUPerturbSingleResults<IterType, CudaDblflt<dblflt>, PerturbExtras::Bad> PerturbDoubleFlt,
    GPUPerturbSingleResults<IterType, double, PerturbExtras::Bad> PerturbDouble,
    int width,
    int height,
    double cx,
    double cy,
    double dx,
    double dy,
    double centerX,
    double centerY,
    IterType maxIterations)
{
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;
    // Rescale when |w|^2 reaches the square root of the mantissa budget.
    constexpr float largeMantissa = 1e30f;

    if (X >= width || Y >= height)
        return;

    // Iteration rows include the padding in the last block.
    const size_t idx = static_cast<size_t>(Y) * gridDim.x * blockDim.x + X;

    IterType iter = 0;
    IterType RefIteration = 0;
    const double DeltaReal = dx * X - centerX;
    const double DeltaImaginary = -dy * Y - centerY;

    // Use the same w = delta/S and u = deltaC/S as the one-word kernel.
    // S and deltaC stay in double so we can form fresh pairs after a scale change.
    const double initialScale = PerturbationScale(DeltaReal, DeltaImaginary, 1.0);
    double S = initialScale;
    dblflt DeltaSub0DX = double_to_dblflt(DeltaReal / S);
    dblflt DeltaSub0DY = double_to_dblflt(DeltaImaginary / S);
    dblflt DeltaSubNWX = add_float_to_dblflt(0, 0);
    dblflt DeltaSubNWY = add_float_to_dblflt(0, 0);

    dblflt s = double_to_dblflt(S);
    dblflt twos = add_dblflt(s, s);
    const dblflt w2threshold = double_to_dblflt(exp(log(largeMantissa) / 2));
    IterType MaxRefIteration = PerturbDoubleFlt.GetCountOrbitEntries() - 1;

    while (iter < maxIterations) {
        const GPUReferenceIter<CudaDblflt<dblflt>, PerturbExtras::Bad> *curDblFloatIter =
            PerturbDoubleFlt.ScaledOnlyGetIter(RefIteration);
        const GPUReferenceIter<double, PerturbExtras::Bad> *curDoubleIter =
            PerturbDouble.ScaledOnlyGetIter(RefIteration);

        // Both words have binary32 exponent range. As in the one-word
        // kernel, preserve the quadratic term on a return to Z[0].
        const bool wideRestart = RefIteration == 0 && iter != 0 && s.head == 0;
        if (!curDblFloatIter->bad && !wideRestart) {
            // Each component is a head/tail pair. Let wr, wi be the original
            // DeltaSubNWX/Y and ur, ui be DeltaSub0DX/Y. With tempX = 2*Re(Z)
            // and tempY = 2*Im(Z), the paired operations below evaluate
            //
            //     wr' = wr*tempX - wi*tempY + (s*wr)*wr - (s*wi)*wi + ur
            //     wi' = wr*(tempY + twos*wi) + wi*tempX + ui.
            //
            // In particular the cross term in s*w^2 uses the old wr even
            // though DeltaSubNWX already holds wr' when we compute wi'.
            const dblflt DeltaSubNWXOrig = DeltaSubNWX;
            const dblflt DeltaSubNWYOrig = DeltaSubNWY;

            const dblflt Two = add_float_to_dblflt(0, 2);
            const dblflt tempX = mul_dblflt(curDblFloatIter->x.d, Two);
            const dblflt tempY = mul_dblflt(curDblFloatIter->y.d, Two);

            DeltaSubNWX = mul_dblflt(DeltaSubNWXOrig, tempX);
            DeltaSubNWX = sub_dblflt(DeltaSubNWX, mul_dblflt(DeltaSubNWYOrig, tempY));
            DeltaSubNWX =
                add_dblflt(DeltaSubNWX, mul_dblflt(mul_dblflt(s, DeltaSubNWXOrig), DeltaSubNWXOrig));
            DeltaSubNWX =
                sub_dblflt(DeltaSubNWX, mul_dblflt(mul_dblflt(s, DeltaSubNWYOrig), DeltaSubNWYOrig));
            DeltaSubNWX = add_dblflt(DeltaSubNWX, DeltaSub0DX);

            DeltaSubNWY =
                mul_dblflt(DeltaSubNWXOrig, (add_dblflt(tempY, mul_dblflt(twos, DeltaSubNWYOrig))));
            DeltaSubNWY = add_dblflt(DeltaSubNWY, mul_dblflt(DeltaSubNWYOrig, tempX));
            DeltaSubNWY = add_dblflt(DeltaSubNWY, DeltaSub0DY);

            ++RefIteration;
            curDblFloatIter = PerturbDoubleFlt.ScaledOnlyGetIter(RefIteration);
            curDoubleIter = PerturbDouble.ScaledOnlyGetIter(RefIteration);

            const dblflt tempZX = add_dblflt(curDblFloatIter->x.d, mul_dblflt(DeltaSubNWX, s)); // Xxrd

            const dblflt tempZY = add_dblflt(curDblFloatIter->y.d, mul_dblflt(DeltaSubNWY, s)); // Xxid

            const dblflt normSquared = add_dblflt(sqr_dblflt(tempZX), sqr_dblflt(tempZY));

            const dblflt DeltaSubNWXSquared = sqr_dblflt(DeltaSubNWX);
            const dblflt DeltaSubNWYSquared = sqr_dblflt(DeltaSubNWY);
            const dblflt w2 = add_dblflt(DeltaSubNWXSquared, DeltaSubNWYSquared);
            const dblflt normDeltaSubN = mul_dblflt(mul_dblflt(w2, s), s);

            // Reject an escaping candidate before either reset, even if
            // cancellation makes |Z + delta| smaller than |delta|.
            if (!(normSquared.head < ScaledBailoutSquared ||
                  (normSquared.head == ScaledBailoutSquared && normSquared.tail <= 0)))
                break;
            const bool rebase =
                RefIteration == MaxRefIteration || ScaledLess(normSquared, normDeltaSubN);
            if (rebase || !ScaledLess(w2, w2threshold)) {
                // Rebasing carries the absolute iterate against Z[0] = 0.
                // Pure rescaling carries the same physical delta and cursor.
                double nextX = dblflt_to_double(DeltaSubNWX) * S;
                double nextY = dblflt_to_double(DeltaSubNWY) * S;
                if (rebase) {
                    nextX = curDoubleIter->x + nextX;
                    nextY = curDoubleIter->y + nextY;
                    RefIteration = 0;
                }
                S = PerturbationScale(nextX, nextY, initialScale);
                s = double_to_dblflt(S);
                twos = add_dblflt(s, s);
                DeltaSub0DX = double_to_dblflt(DeltaReal / S);
                DeltaSub0DY = double_to_dblflt(DeltaImaginary / S);
                DeltaSubNWX = double_to_dblflt(nextX / S);
                DeltaSubNWY = double_to_dblflt(nextY / S);
            }
        } else {
            // A flagged reference needs the wide update before renormalizing.
            double DeltaSubNWXOrig = dblflt_to_double(DeltaSubNWX);
            double DeltaSubNWYOrig = dblflt_to_double(DeltaSubNWY);

            const double DoubleTempDeltaSubNWX = DeltaSubNWXOrig * curDoubleIter->x * 2 -
                                                 DeltaSubNWYOrig * curDoubleIter->y * 2 +
                                                 S * DeltaSubNWXOrig * DeltaSubNWXOrig -
                                                 S * DeltaSubNWYOrig * DeltaSubNWYOrig + DeltaReal / S;

            const double DoubleTempDeltaSubNWY =
                DeltaSubNWXOrig * (curDoubleIter->y * 2 + 2 * S * DeltaSubNWYOrig) +
                DeltaSubNWYOrig * curDoubleIter->x * 2 + DeltaImaginary / S;

            ++RefIteration;
            curDblFloatIter = PerturbDoubleFlt.ScaledOnlyGetIter(RefIteration);
            curDoubleIter = PerturbDouble.ScaledOnlyGetIter(RefIteration);

            const double tempZX = curDoubleIter->x + DoubleTempDeltaSubNWX * S; // Xxrd

            const double tempZY = curDoubleIter->y + DoubleTempDeltaSubNWY * S; // Xxid

            const double normSquared = tempZX * tempZX + tempZY * tempZY;

            if (!(normSquared <= ScaledBailoutSquared)) {
                break;
            }

            const double TwoS = S * S;
            const double normDeltaSubN = DoubleTempDeltaSubNWX * DoubleTempDeltaSubNWX * TwoS +
                                         DoubleTempDeltaSubNWY * DoubleTempDeltaSubNWY * TwoS;

            double DeltaSubNWXNew;
            double DeltaSubNWYNew;

            if (normSquared < normDeltaSubN || RefIteration == MaxRefIteration) {
                DeltaSubNWXNew = (curDoubleIter->x + DoubleTempDeltaSubNWX * S); // Xxrd, xr
                DeltaSubNWYNew = (curDoubleIter->y + DoubleTempDeltaSubNWY * S); // Xxid, xi

                RefIteration = 0;
            } else {
                DeltaSubNWXNew = DoubleTempDeltaSubNWX * S;
                DeltaSubNWYNew = DoubleTempDeltaSubNWY * S;
            }

            S = PerturbationScale(DeltaSubNWXNew, DeltaSubNWYNew, initialScale);
            s = double_to_dblflt(S);
            twos = add_dblflt(s, s);

            DeltaSub0DX = double_to_dblflt(DeltaReal / S);
            DeltaSub0DY = double_to_dblflt(DeltaImaginary / S);
            DeltaSubNWX = double_to_dblflt(DeltaSubNWXNew / S);
            DeltaSubNWY = double_to_dblflt(DeltaSubNWYNew / S);
        }

        ++iter;
    }

    OutputIterMatrix[idx] = iter;
}

} // namespace FractalShark
