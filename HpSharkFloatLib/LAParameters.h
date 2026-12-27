#pragma once

#include "HDRFloat.h"

namespace FractalShark {

class LAParameters {
public:
    LAParameters();

    bool operator==(const LAParameters &) const = default;

    enum class LAThreadingAlgorithm { SingleThreaded, MultiThreaded };

    // Acceptance controls the two numerical displacement gates. Grouping only
    // changes the target span when LA v2 or v3 has to synthesize a period.
    enum class Acceptance { Standard, Relaxed };
    enum class Storage : int32_t { Dense, Deduplicated };
    enum class Grouping : int32_t { Default = 0, Fine = 2, Medium = 4, Compact = 8 };

    CUDA_CRAP int GetDetectionMethod() const;
    CUDA_CRAP float GetLAThresholdScale() const;
    CUDA_CRAP float GetLAThresholdCScale() const;
    CUDA_CRAP float GetStage0PeriodDetectionThreshold2() const;
    CUDA_CRAP float GetPeriodDetectionThreshold2() const;
    CUDA_CRAP float GetStage0PeriodDetectionThreshold() const;
    CUDA_CRAP float GetPeriodDetectionThreshold() const;

    CUDA_CRAP int32_t GetLAThresholdScaleExp() const;
    CUDA_CRAP int32_t GetLAThresholdCScaleExp() const;
    CUDA_CRAP int32_t GetStage0PeriodDetectionThreshold2Exp() const;
    CUDA_CRAP int32_t GetPeriodDetectionThreshold2Exp() const;
    CUDA_CRAP int32_t GetStage0PeriodDetectionThresholdExp() const;
    CUDA_CRAP int32_t GetPeriodDetectionThresholdExp() const;

    CUDA_CRAP void AdjustLAThresholdScaleExponent(int32_t deltaExponent);
    CUDA_CRAP void AdjustLAThresholdCScaleExponent(int32_t deltaExponent);
    CUDA_CRAP void AdjustStage0PeriodDetectionThreshold2Exponent(int32_t deltaExponent);
    CUDA_CRAP void AdjustPeriodDetectionThreshold2Exponent(int32_t deltaExponent);
    CUDA_CRAP void AdjustStage0PeriodDetectionThresholdExponent(int32_t deltaExponent);
    CUDA_CRAP void AdjustPeriodDetectionThresholdExponent(int32_t deltaExponent);

    CUDA_CRAP void SetThreading(LAThreadingAlgorithm algorithm);
    CUDA_CRAP LAThreadingAlgorithm GetThreading() const;

    void SetAcceptance(Acceptance value);
    bool
    MatchesAcceptance(Acceptance value) const
    {
        const auto shift = AcceptanceShift(value);
        return m_LAThresholdScaleExponent == DefaultLAThresholdScaleExponent + shift &&
               m_LAThresholdCScaleExponent == DefaultLAThresholdCScaleExponent + shift;
    }
    void
    SetGrouping(Grouping value)
    {
        m_Grouping = value;
    }
    Grouping
    GetGrouping() const
    {
        return m_Grouping;
    }
    // A representation choice. The runtime detector does not see this field.
    void
    SetStorage(Storage storage)
    {
        m_Storage = storage;
    }
    Storage
    GetStorage() const
    {
        return m_Storage;
    }
    int32_t
    PeriodDivisor(bool simpleCompression) const
    {
        const auto resolved = m_Grouping == Grouping::Default
                                  ? (simpleCompression ? Grouping::Compact : Grouping::Fine)
                                  : m_Grouping;
        return static_cast<int32_t>(resolved);
    }

    bool ReadMetadata(std::ifstream &metafile);
    bool WriteMetadata(std::ofstream &metafile) const;

private:
    bool ReadLine(std::ifstream &metafile, int32_t &value, const char *name);

    void PopulateFloatsFromExponents();
    CUDA_CRAP void AdjustExponent(int32_t &exponent, int32_t deltaExponent);

    int32_t m_DetectionMethod;
    float m_LAThresholdScale;
    float m_LAThresholdCScale;
    float m_Stage0PeriodDetectionThreshold2;
    float m_PeriodDetectionThreshold2;
    float m_Stage0PeriodDetectionThreshold;
    float m_PeriodDetectionThreshold;

    int32_t m_LAThresholdScaleExponent;
    int32_t m_LAThresholdCScaleExponent;
    int32_t m_Stage0PeriodDetectionThreshold2Exponent;
    int32_t m_PeriodDetectionThreshold2Exponent;
    int32_t m_Stage0PeriodDetectionThresholdExponent;
    int32_t m_PeriodDetectionThresholdExponent;

    LAThreadingAlgorithm m_ThreadingAlgorithm;
    Grouping m_Grouping{Grouping::Default};
    Storage m_Storage{Storage::Dense};

    // Relaxed accepts displacements 4096 times as large as standard.
    static constexpr int32_t
    AcceptanceShift(Acceptance value)
    {
        return value == Acceptance::Relaxed ? 12 : 0;
    }

    static constexpr int32_t DefaultDetectionMethod = 1;
    static constexpr int32_t DefaultLAThresholdScaleExponent = -24;
    static constexpr int32_t DefaultLAThresholdCScaleExponent = -24;
    static constexpr int32_t DefaultStage0PeriodDetectionThreshold2Exponent = -6;
    static constexpr int32_t DefaultPeriodDetectionThreshold2Exponent = -3;
    static constexpr int32_t DefaultStage0PeriodDetectionThresholdExponent = -10;
    static constexpr int32_t DefaultPeriodDetectionThresholdExponent = -10;

    static constexpr LAThreadingAlgorithm DefaultThreadingAlgorithm =
        LAThreadingAlgorithm::MultiThreaded;
};

// Generation-local values: preserve the selected scalar's exponent range instead
// of routing double and HDR thresholds through the legacy float getters.
template <class Float> struct LAParametersRuntime {
    explicit LAParametersRuntime(const LAParameters &parameters)
        : m_DetectionMethod(parameters.GetDetectionMethod()),
          m_LAThresholdScale(PowerOfTwo(parameters.GetLAThresholdScaleExp())),
          m_LAThresholdCScale(PowerOfTwo(parameters.GetLAThresholdCScaleExp())),
          m_Stage0PeriodDetectionThreshold2(
              PowerOfTwo(parameters.GetStage0PeriodDetectionThreshold2Exp())),
          m_PeriodDetectionThreshold2(PowerOfTwo(parameters.GetPeriodDetectionThreshold2Exp())),
          m_Stage0PeriodDetectionThreshold(
              PowerOfTwo(parameters.GetStage0PeriodDetectionThresholdExp())),
          m_PeriodDetectionThreshold(PowerOfTwo(parameters.GetPeriodDetectionThresholdExp()))
    {
    }

    int m_DetectionMethod;
    Float m_LAThresholdScale;
    Float m_LAThresholdCScale;
    Float m_Stage0PeriodDetectionThreshold2;
    Float m_PeriodDetectionThreshold2;
    Float m_Stage0PeriodDetectionThreshold;
    Float m_PeriodDetectionThreshold;

private:
    static Float
    PowerOfTwo(int32_t exponent)
    {
        return HdrLdexp(Float{1}, exponent);
    }
};

} // namespace FractalShark
