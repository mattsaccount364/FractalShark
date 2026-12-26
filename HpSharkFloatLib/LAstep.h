#pragma once
#include "PixelEscape.h"

#include "HDRFloatComplex.h"

namespace FractalShark {

template <typename IterType, class Float, class SubType, PerturbExtras PExtras> class LAInfoDeep;
template <typename IterType, class Float, class SubType> class GPU_LAInfoDeep;

} // namespace FractalShark

namespace FractalShark::LA {

template <class Complex, class Float>
CUDA_CRAP bool
IsThresholdExceeded(const Complex &delta, const Float &threshold)
{
    return HdrCompareToBothPositiveReducedGE(delta.chebychevNorm(), threshold);
}

template <class Step, class Float, class Complex>
CUDA_CRAP Step
Prepare(const Complex &ref, const Complex &dz, const Float &threshold)
{
    // Keep the entry's quadratic term; Evaluate applies the linear coefficients.
    Complex preparedDz = dz * (ref * Float{2} + dz);
    preparedDz.Reduce();

    Step result{};
    result.unusable = IsThresholdExceeded(preparedDz, threshold);
    result.newDzDeep = preparedDz;
    return result;
}

template <class Complex>
CUDA_CRAP Complex
Evaluate(const Complex &preparedDz, const Complex &dc, const Complex &zCoeff, const Complex &cCoeff)
{
    return preparedDz * zCoeff + dc * cCoeff;
}

// Advance a fresh rendering pixel through initialization and the LA hierarchy.
// The orbit reader keeps CPU decompression and GPU storage outside this operation.
template <class Reference, typename IterType, class Complex, class OrbitReader, class Observer>
#if defined(_MSC_VER) && !defined(__CUDACC__)
// Inline into the CPU caller; the renderer chooses the compilation boundary.
__forceinline
#endif
    CUDA_CRAP void
    AdvancePixel(Reference &reference,
                 IterType maxIterations,
                 const Complex &deltaC,
                 IterType maxRefIteration,
                 IterType referencePeriod,
                 const OrbitReader &readOrbit,
                 IterType &iterations,
                 IterType &referenceIteration,
                 Complex &deltaZ,
                 Complex &z,
                 Observer &observer)
{
    if constexpr (requires {
                      reference.InitializePixel(maxIterations, deltaC, iterations, deltaZ, observer);
                  }) {
        reference.InitializePixel(maxIterations, deltaC, iterations, deltaZ, observer);
    } else {
        reference.InitializePixel(maxIterations, deltaC, iterations, deltaZ);
    }
    referenceIteration = 0;
    z = deltaC;

    if (iterations != 0 && referenceIteration < maxRefIteration) {
        z = readOrbit(referenceIteration) + deltaZ;
    } else if (iterations != 0 && referencePeriod != 0) {
        referenceIteration %= referencePeriod;
        z = readOrbit(referenceIteration) + deltaZ;
    }

    IterType currentStage = reference.IsValid() ? reference.GetLAStageCount() : 0;
    while (currentStage > 0) {
        --currentStage;
        const IterType laIndex = reference.getLAIndex(currentStage);
        if (reference.IsLAStageInvalid(currentStage, deltaC)) {
            continue;
        }

        const IterType macroItCount = reference.getMacroItCount(currentStage);
        IterType j = referenceIteration;
        while (iterations < maxIterations) {
            const auto step = reference.getLA(laIndex, deltaZ, deltaC, j, iterations, maxIterations);
            if (step.unusable) {
                referenceIteration = step.nextStageLAindex;
                break;
            }

            // A failing endpoint cannot locate the first failed iteration.
            // Descend at the original cursor, before recording a consumed row.
            const auto nextDelta = step.Evaluate(deltaC);
            const auto endpoint = step.getZ(nextDelta);
            auto squared = endpoint.norm_squared();
            HdrReduce(squared);
            if (!WithinPixelBailout(squared)) {
                referenceIteration = step.nextStageLAindex;
                break;
            }

            if constexpr (requires { observer.LaInput(deltaZ, step.newDzDeep); }) {
                observer.LaInput(deltaZ, step.newDzDeep);
            }
            iterations += step.step;
            deltaZ = nextDelta;
            z = endpoint;
            if constexpr (requires { observer.LaJump(currentStage, j, iterations, step.step, z); }) {
                observer.LaJump(currentStage, j, iterations - step.step, step.step, z);
            }
            ++j;

            auto zNorm = z.chebychevNorm();
            HdrReduce(zNorm);
            auto deltaNorm = deltaZ.chebychevNorm();
            HdrReduce(deltaNorm);
            const bool reset = HdrCompareToBothPositiveReducedLT(zNorm, deltaNorm) || j >= macroItCount;
            if constexpr (requires { observer.LaOutput(deltaZ, z, reset); }) {
                observer.LaOutput(deltaZ, z, reset);
            }
            if (reset) {
                deltaZ = z;
                j = 0;
            }
        }

        if (iterations >= maxIterations) {
            break;
        }
    }
}

template <class Reference, typename IterType, class Complex, class OrbitReader>
CUDA_CRAP void
AdvancePixel(Reference &reference,
             IterType maxIterations,
             const Complex &deltaC,
             IterType maxRefIteration,
             IterType referencePeriod,
             const OrbitReader &readOrbit,
             IterType &iterations,
             IterType &referenceIteration,
             Complex &deltaZ,
             Complex &z)
{
    int noObserver{};
    AdvancePixel(reference,
                 maxIterations,
                 deltaC,
                 maxRefIteration,
                 referencePeriod,
                 readOrbit,
                 iterations,
                 referenceIteration,
                 deltaZ,
                 z,
                 noObserver);
}

} // namespace FractalShark::LA

namespace FractalShark {

template <typename IterType, class Float, class SubType, PerturbExtras PExtras> class LAstep {
public:
    static constexpr bool IsHDR = std::is_same_v<Float, FractalShark::HDRFloat<float>> ||
                                  std::is_same_v<Float, FractalShark::HDRFloat<double>> ||
                                  std::is_same_v<Float, FractalShark::HDRFloat<CudaDblflt<MattDblflt>>>;
    using HDRFloatComplex = std::conditional_t<IsHDR,
                                               FractalShark::HDRFloatComplex<SubType>,
                                               FractalShark::FloatComplex<SubType>>;

    CUDA_CRAP
    LAstep() : step{}, nextStageLAindex{}, LAjdeep{}, Refp1Deep{}, newDzDeep{}, unusable{true} {}

    IterType step;
    IterType nextStageLAindex;
    const LAInfoDeep<IterType, Float, SubType, PExtras> *LAjdeep;
    HDRFloatComplex Refp1Deep;
    HDRFloatComplex newDzDeep;
    bool unusable;

    CUDA_CRAP HDRFloatComplex
    Evaluate(HDRFloatComplex deltaC) const
    {
        return LAjdeep->Evaluate(newDzDeep, deltaC);
    }

    CUDA_CRAP void
    EvaluateDzdcDeep(const HDRFloatComplex &dz, HDRFloatComplex &dzdc, const Float &scalingFactor) const
    {
        LAjdeep->EvaluateDzdc(dz, dzdc, scalingFactor);
    }

    CUDA_CRAP HDRFloatComplex
    getZ(HDRFloatComplex deltaZ) const
    {
        return Refp1Deep + deltaZ;
    }
};

template <typename IterType, class Float, class SubType> class GPU_LAstep {
public:
    static constexpr bool IsHDR = std::is_same_v<Float, FractalShark::HDRFloat<float>> ||
                                  std::is_same_v<Float, FractalShark::HDRFloat<double>> ||
                                  std::is_same_v<Float, FractalShark::HDRFloat<CudaDblflt<MattDblflt>>>;
    using HDRFloatComplex = std::conditional_t<IsHDR,
                                               FractalShark::HDRFloatComplex<SubType>,
                                               FractalShark::FloatComplex<SubType>>;

    CUDA_CRAP
    GPU_LAstep() : step{}, nextStageLAindex{}, LAjdeep{}, Refp1Deep{}, newDzDeep{}, unusable{true} {}

    IterType step;
    IterType nextStageLAindex;
    const GPU_LAInfoDeep<IterType, Float, SubType> *LAjdeep;
    HDRFloatComplex Refp1Deep;
    HDRFloatComplex newDzDeep;
    bool unusable;

    CUDA_CRAP HDRFloatComplex
    Evaluate(HDRFloatComplex deltaC) const
    {
        return LAjdeep->Evaluate(newDzDeep, deltaC);
    }

    CUDA_CRAP HDRFloatComplex
    getZ(HDRFloatComplex deltaZ) const
    {
        return Refp1Deep + deltaZ;
    }
};

} // namespace FractalShark
