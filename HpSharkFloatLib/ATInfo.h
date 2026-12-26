#pragma once
#include "PixelEscape.h"

#include <complex>
#include <fstream>

#include "HDRFloat.h"
#include "HDRFloatComplex.h"

// Cached coefficients for Approximation Transform (AT) pixel initialization.
namespace FractalShark {

template <typename IterType, class HDRFloat, class SubType> class ATInfo {
    static constexpr bool IsHDR =
        std::is_same<HDRFloat, FractalShark::HDRFloat<float>>::value ||
        std::is_same<HDRFloat, FractalShark::HDRFloat<double>>::value ||
        std::is_same<HDRFloat, FractalShark::HDRFloat<CudaDblflt<MattDblflt>>>::value ||
        std::is_same<HDRFloat, FractalShark::HDRFloat<CudaDblflt<dblflt>>>::value;
    using HDRFloatComplex = std::conditional<IsHDR,
                                             FractalShark::HDRFloatComplex<SubType>,
                                             FractalShark::FloatComplex<SubType>>::type;

public:
    CUDA_CRAP ATInfo();

    template <class T2, class SubType2>
    CUDA_CRAP
    ATInfo(const ATInfo<IterType, T2, SubType2> &other)
        : StepLength(other.StepLength), ThresholdC(HDRFloat(other.ThresholdC)),
          SqrEscapeRadius(HDRFloat(other.SqrEscapeRadius)), RefC(HDRFloatComplex(other.RefC)),
          ZCoeff(HDRFloatComplex(other.ZCoeff)), CCoeff(HDRFloatComplex(other.CCoeff)),
          InvZCoeff(HDRFloatComplex(other.InvZCoeff)),
          CCoeffSqrInvZCoeff(HDRFloatComplex(other.CCoeffSqrInvZCoeff)),
          CCoeffInvZCoeff(HDRFloatComplex(other.CCoeffInvZCoeff)),
          CCoeffNormSqr(HDRFloat(other.CCoeffNormSqr)), RefCNormSqr(HDRFloat(other.RefCNormSqr)),
          factor(HDRFloat(other.factor))
    {
    }

public:
    bool
    WriteMetadata(std::ofstream &metafile) const
    {
        metafile << "StepLength: " << StepLength << std::endl;
        metafile << "ThresholdC: " << HdrToString<true>(ThresholdC) << std::endl;
        metafile << "SqrEscapeRadius: " << HdrToString<true>(SqrEscapeRadius) << std::endl;
        metafile << "RefC: " << HdrToString<true>(RefC) << std::endl;
        metafile << "ZCoeff: " << HdrToString<true>(ZCoeff) << std::endl;
        metafile << "CCoeff: " << HdrToString<true>(CCoeff) << std::endl;
        metafile << "InvZCoeff: " << HdrToString<true>(InvZCoeff) << std::endl;
        metafile << "CCoeffSqrInvZCoeff: " << HdrToString<true>(CCoeffSqrInvZCoeff) << std::endl;
        metafile << "CCoeffInvZCoeff: " << HdrToString<true>(CCoeffInvZCoeff) << std::endl;
        metafile << "CCoeffNormSqr: " << HdrToString<true>(CCoeffNormSqr) << std::endl;
        metafile << "RefCNormSqr: " << HdrToString<true>(RefCNormSqr) << std::endl;
        metafile << "factor: " << HdrToString<true>(factor) << std::endl;
        return true;
    }

    bool
    ReadMetadata(std::ifstream &metafile)
    {
        std::string descriptor_string_junk;

        {
            std::string step_length;
            metafile >> descriptor_string_junk;
            metafile >> step_length;
            StepLength = (IterType)std::stoll(step_length);
        }

        HdrFromIfStream<true, HDRFloat, SubType>(ThresholdC, metafile);
        HdrFromIfStream<true, HDRFloat, SubType>(SqrEscapeRadius, metafile);
        HdrFromIfStream<true, HDRFloatComplex, SubType>(RefC, metafile);
        HdrFromIfStream<true, HDRFloatComplex, SubType>(ZCoeff, metafile);
        HdrFromIfStream<true, HDRFloatComplex, SubType>(CCoeff, metafile);
        HdrFromIfStream<true, HDRFloatComplex, SubType>(InvZCoeff, metafile);
        HdrFromIfStream<true, HDRFloatComplex, SubType>(CCoeffSqrInvZCoeff, metafile);
        HdrFromIfStream<true, HDRFloatComplex, SubType>(CCoeffInvZCoeff, metafile);
        HdrFromIfStream<true, HDRFloat, SubType>(CCoeffNormSqr, metafile);
        HdrFromIfStream<true, HDRFloat, SubType>(RefCNormSqr, metafile);
        HdrFromIfStream<true, HDRFloat, SubType>(factor, metafile);
        return true;
    }

    IterType StepLength;
    HDRFloat ThresholdC;
    HDRFloat SqrEscapeRadius;
    HDRFloatComplex RefC;
    HDRFloatComplex ZCoeff, CCoeff, InvZCoeff;
    HDRFloatComplex CCoeffSqrInvZCoeff;
    HDRFloatComplex CCoeffInvZCoeff;
    HDRFloat CCoeffNormSqr;
    HDRFloat RefCNormSqr;
    HDRFloat factor;

public:
    CUDA_CRAP bool
    Usable(HDRFloat SqrRadius)
    {
        auto result = CCoeffNormSqr * SqrRadius * factor;
        HdrReduce(result);
        auto Four = HDRFloat(4.0f);
        HdrReduce(Four);

        if constexpr (IsHDR) {
            return result.compareToBothPositiveReduced(RefCNormSqr) > 0 &&
                   SqrEscapeRadius.compareToBothPositiveReduced(Four) > 0;
        } else {
            return result > RefCNormSqr && SqrEscapeRadius > 4;
        }
    }

    CUDA_CRAP bool isValid(HDRFloatComplex DeltaSub0) const;
    CUDA_CRAP HDRFloatComplex getC(HDRFloatComplex dc) const;
    CUDA_CRAP HDRFloatComplex getDZ(HDRFloatComplex z) const;

    CUDA_CRAP void InitializePixel(bool enabled,
                                   IterType maxIterations,
                                   HDRFloatComplex deltaC,
                                   const HDRFloatComplex &fallbackDeltaZ,
                                   IterType &iterations,
                                   HDRFloatComplex &deltaZ) const;

    template <class Observer>
    CUDA_CRAP void InitializePixel(bool enabled,
                                   IterType maxIterations,
                                   HDRFloatComplex deltaC,
                                   const HDRFloatComplex &fallbackDeltaZ,
                                   IterType &iterations,
                                   HDRFloatComplex &deltaZ,
                                   Observer &observer) const;

private:
    template <class Observer>
    CUDA_CRAP void PerformAT(IterType maxIterations,
                             HDRFloatComplex deltaC,
                             IterType &iterations,
                             HDRFloatComplex &deltaZ,
                             Observer &observer) const;
};

template <typename IterType, class HDRFloat, class SubType>
CUDA_CRAP
ATInfo<IterType, HDRFloat, SubType>::ATInfo()
    : StepLength{}, ThresholdC{}, SqrEscapeRadius{}, RefC{}, ZCoeff{}, CCoeff{}, InvZCoeff{},
      CCoeffSqrInvZCoeff{}, CCoeffInvZCoeff{}, CCoeffNormSqr{}, RefCNormSqr{}
{
    factor = HDRFloat(0x1.0p32);
}

template <typename IterType, class HDRFloat, class SubType>
CUDA_CRAP bool
ATInfo<IterType, HDRFloat, SubType>::isValid(HDRFloatComplex DeltaSub0) const
{
    if constexpr (IsHDR) {
        return DeltaSub0.chebychevNorm().compareToBothPositiveReduced(ThresholdC) <= 0;
    } else {
        return DeltaSub0.chebychevNorm() <= ThresholdC;
    }
}

template <typename IterType, class HDRFloat, class SubType>
CUDA_CRAP ATInfo<IterType, HDRFloat, SubType>::HDRFloatComplex
ATInfo<IterType, HDRFloat, SubType>::getC(HDRFloatComplex dc) const
{
    HDRFloatComplex temp = dc * CCoeff + RefC;
    temp.Reduce();
    return temp;
}

template <typename IterType, class HDRFloat, class SubType>
CUDA_CRAP ATInfo<IterType, HDRFloat, SubType>::HDRFloatComplex
ATInfo<IterType, HDRFloat, SubType>::getDZ(HDRFloatComplex z) const
{
    HDRFloatComplex temp = z * InvZCoeff;
    temp.Reduce();
    return temp;
}

template <typename IterType, class HDRFloat, class SubType>
CUDA_CRAP void
ATInfo<IterType, HDRFloat, SubType>::InitializePixel(bool enabled,
                                                     IterType maxIterations,
                                                     HDRFloatComplex deltaC,
                                                     const HDRFloatComplex &fallbackDeltaZ,
                                                     IterType &iterations,
                                                     HDRFloatComplex &deltaZ) const
{
    int noObserver{};
    InitializePixel(enabled, maxIterations, deltaC, fallbackDeltaZ, iterations, deltaZ, noObserver);
}

template <typename IterType, class HDRFloat, class SubType>
template <class Observer>
CUDA_CRAP void
ATInfo<IterType, HDRFloat, SubType>::InitializePixel(bool enabled,
                                                     IterType maxIterations,
                                                     HDRFloatComplex deltaC,
                                                     const HDRFloatComplex &fallbackDeltaZ,
                                                     IterType &iterations,
                                                     HDRFloatComplex &deltaZ,
                                                     Observer &observer) const
{
    iterations = 0;
    // CPU and CUDA rendering use different HDR zero exponents; preserve the caller's form.
    deltaZ = fallbackDeltaZ;
    if (enabled && StepLength != 0 && isValid(deltaC)) {
        PerformAT(maxIterations, deltaC, iterations, deltaZ, observer);
    }
}

template <typename IterType, class HDRFloat, class SubType>
template <class Observer>
CUDA_CRAP void
ATInfo<IterType, HDRFloat, SubType>::PerformAT(IterType maxIterations,
                                               HDRFloatComplex deltaC,
                                               IterType &iterations,
                                               HDRFloatComplex &deltaZ,
                                               Observer &observer) const
{
    HDRFloat nsq;
    const IterType ATMaxIt = maxIterations / StepLength;
    const HDRFloatComplex c = getC(deltaC);
    HDRFloatComplex z{};
    IterType i;

    for (i = 0; i < ATMaxIt; i++) {

        nsq = z.norm_squared();
        HdrReduce(nsq);
        if constexpr (IsHDR) {
            if (nsq.compareToBothPositiveReduced(SqrEscapeRadius) > 0) {
                break;
            }
        } else {
            if (nsq > SqrEscapeRadius) {
                break;
            }
        }

        // SqrEscapeRadius bounds the input in transformed coordinates. Only
        // the decoded endpoint decides whether to credit this entire return.
        // Leave z and i untouched on failure so LA can refine the same span.
        const auto candidate = z * z + c;
        const auto physical = getDZ(candidate);
        auto squared = physical.norm_squared();
        HdrReduce(squared);
        if (!WithinPixelBailout(squared))
            break;
        z = candidate;
        deltaZ = physical;
        if constexpr (requires { observer.AtReturn(i * StepLength, StepLength, physical); }) {
            observer.AtReturn(i * StepLength, StepLength, physical);
        } else if constexpr (requires { observer.SkipReturns(i, ATMaxIt, z); }) {
            // LA v3 only. Ordinary observers still receive every logical return.
            i += observer.SkipReturns(i + 1, ATMaxIt, z);
        }
    }

    iterations = i * StepLength;
}

} // namespace FractalShark
