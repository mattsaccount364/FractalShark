#include "LAParameters.h"

#include <cmath>
#include <fstream>
#include <string>

namespace FractalShark {

namespace {

std::string
BaseLabel(std::string label)
{
    if (!label.empty() && label.back() == ':') {
        label.pop_back();
    }

    const auto paren = label.find('(');
    if (paren != std::string::npos) {
        label.erase(paren);
    }

    return label;
}

bool
MetadataLabelMatches(const std::string &actual, const char *expected)
{
    return BaseLabel(actual) == BaseLabel(expected);
}

} // namespace

LAParameters::LAParameters()
    : m_DetectionMethod{DefaultDetectionMethod},
      m_LAThresholdScaleExponent{DefaultLAThresholdScaleExponent},
      m_LAThresholdCScaleExponent{DefaultLAThresholdCScaleExponent},
      m_Stage0PeriodDetectionThreshold2Exponent{DefaultStage0PeriodDetectionThreshold2Exponent},
      m_PeriodDetectionThreshold2Exponent{DefaultPeriodDetectionThreshold2Exponent},
      m_Stage0PeriodDetectionThresholdExponent{DefaultStage0PeriodDetectionThresholdExponent},
      m_PeriodDetectionThresholdExponent{DefaultPeriodDetectionThresholdExponent},
      m_ThreadingAlgorithm{DefaultThreadingAlgorithm}
{
    PopulateFloatsFromExponents();
}

bool
LAParameters::ReadLine(std::ifstream &metafile, int32_t &value, const char *name)
{
    std::string line;
    metafile >> line;
    if (!MetadataLabelMatches(line, name)) {
        return false;
    }

    // Read as decimal.
    metafile >> value;
    return true;
}

void
LAParameters::PopulateFloatsFromExponents()
{
    m_LAThresholdScale = static_cast<float>(std::exp2(m_LAThresholdScaleExponent));
    m_Stage0PeriodDetectionThreshold2 =
        static_cast<float>(std::exp2(m_Stage0PeriodDetectionThreshold2Exponent));
    m_PeriodDetectionThreshold = static_cast<float>(std::exp2(m_PeriodDetectionThresholdExponent));
    m_PeriodDetectionThreshold2 = static_cast<float>(std::exp2(m_PeriodDetectionThreshold2Exponent));
    m_LAThresholdCScale = static_cast<float>(std::exp2(m_LAThresholdCScaleExponent));
    m_Stage0PeriodDetectionThreshold =
        static_cast<float>(std::exp2(m_Stage0PeriodDetectionThresholdExponent));
}

bool
LAParameters::ReadMetadata(std::ifstream &metafile)
{
    std::string line;
    metafile >> line;
    if (line != "LAParameters:") {
        return false;
    }

    bool ret = true;
    metafile >> std::dec;
    ret &= ReadLine(metafile, m_DetectionMethod, "DetectionMethod:");
    ret &= ReadLine(metafile, m_LAThresholdScaleExponent, "LAThresholdScale:");
    ret &= ReadLine(metafile, m_LAThresholdCScaleExponent, "LAThresholdCScale:");
    ret &= ReadLine(
        metafile, m_Stage0PeriodDetectionThreshold2Exponent, "Stage0PeriodDetectionThreshold2:");
    ret &= ReadLine(metafile, m_PeriodDetectionThreshold2Exponent, "PeriodDetectionThreshold2:");
    ret &=
        ReadLine(metafile, m_Stage0PeriodDetectionThresholdExponent, "Stage0PeriodDetectionThreshold:");
    ret &= ReadLine(metafile, m_PeriodDetectionThresholdExponent, "PeriodDetectionThreshold:");
    if (!ret) {
        return false;
    }

    PopulateFloatsFromExponents();
    return true;
}

bool
LAParameters::WriteMetadata(std::ofstream &metafile) const
{
    metafile << std::dec;
    metafile << "LAParameters:" << std::endl;
    metafile << "DetectionMethod: " << m_DetectionMethod << std::endl;
    metafile << "LAThresholdScale(exp2): " << m_LAThresholdScaleExponent << std::endl;
    metafile << "LAThresholdCScale(exp2): " << m_LAThresholdCScaleExponent << std::endl;
    metafile << "Stage0PeriodDetectionThreshold2(exp2): " << m_Stage0PeriodDetectionThreshold2Exponent
             << std::endl;
    metafile << "PeriodDetectionThreshold2(exp2): " << m_PeriodDetectionThreshold2Exponent << std::endl;
    metafile << "Stage0PeriodDetectionThreshold(exp2): " << m_Stage0PeriodDetectionThresholdExponent
             << std::endl;
    metafile << "PeriodDetectionThreshold(exp2): " << m_PeriodDetectionThresholdExponent << std::endl;
    return true;
}

int
LAParameters::GetDetectionMethod() const
{
    return m_DetectionMethod;
}

float
LAParameters::GetLAThresholdScale() const
{
    return m_LAThresholdScale;
}

float
LAParameters::GetLAThresholdCScale() const
{
    return m_LAThresholdCScale;
}

float
LAParameters::GetStage0PeriodDetectionThreshold2() const
{
    return m_Stage0PeriodDetectionThreshold2;
}

float
LAParameters::GetPeriodDetectionThreshold2() const
{
    return m_PeriodDetectionThreshold2;
}

float
LAParameters::GetStage0PeriodDetectionThreshold() const
{
    return m_Stage0PeriodDetectionThreshold;
}

float
LAParameters::GetPeriodDetectionThreshold() const
{
    return m_PeriodDetectionThreshold;
}

int32_t
LAParameters::GetLAThresholdScaleExp() const
{
    return m_LAThresholdScaleExponent;
}

int32_t
LAParameters::GetLAThresholdCScaleExp() const
{
    return m_LAThresholdCScaleExponent;
}

int32_t
LAParameters::GetStage0PeriodDetectionThreshold2Exp() const
{
    return m_Stage0PeriodDetectionThreshold2Exponent;
}

int32_t
LAParameters::GetPeriodDetectionThreshold2Exp() const
{
    return m_PeriodDetectionThreshold2Exponent;
}

int32_t
LAParameters::GetStage0PeriodDetectionThresholdExp() const
{
    return m_Stage0PeriodDetectionThresholdExponent;
}

int32_t
LAParameters::GetPeriodDetectionThresholdExp() const
{
    return m_PeriodDetectionThresholdExponent;
}

void
LAParameters::AdjustExponent(int32_t &exponent, int32_t deltaExponent)
{
    exponent += deltaExponent;
    PopulateFloatsFromExponents();
}

void
LAParameters::AdjustLAThresholdScaleExponent(int32_t deltaExponent)
{
    AdjustExponent(m_LAThresholdScaleExponent, deltaExponent);
}

void
LAParameters::AdjustLAThresholdCScaleExponent(int32_t deltaExponent)
{
    AdjustExponent(m_LAThresholdCScaleExponent, deltaExponent);
}

void
LAParameters::AdjustStage0PeriodDetectionThreshold2Exponent(int32_t deltaExponent)
{
    AdjustExponent(m_Stage0PeriodDetectionThreshold2Exponent, deltaExponent);
}

void
LAParameters::AdjustPeriodDetectionThreshold2Exponent(int32_t deltaExponent)
{
    AdjustExponent(m_PeriodDetectionThreshold2Exponent, deltaExponent);
}

void
LAParameters::AdjustStage0PeriodDetectionThresholdExponent(int32_t deltaExponent)
{
    AdjustExponent(m_Stage0PeriodDetectionThresholdExponent, deltaExponent);
}

void
LAParameters::AdjustPeriodDetectionThresholdExponent(int32_t deltaExponent)
{
    AdjustExponent(m_PeriodDetectionThresholdExponent, deltaExponent);
}

void
LAParameters::SetThreading(LAThreadingAlgorithm threading)
{
    m_ThreadingAlgorithm = threading;
}

LAParameters::LAThreadingAlgorithm
LAParameters::GetThreading() const
{
    return m_ThreadingAlgorithm;
}

void
LAParameters::SetDefaults(LADefaults defaults)
{
    switch (defaults) {
        case LADefaults::MaxAccuracy:
            m_DetectionMethod = DefaultDetectionMethod;
            m_LAThresholdScaleExponent = DefaultLAThresholdScaleExponent;
            m_LAThresholdCScaleExponent = DefaultLAThresholdCScaleExponent;
            m_Stage0PeriodDetectionThreshold2Exponent = DefaultStage0PeriodDetectionThreshold2Exponent;
            m_PeriodDetectionThreshold2Exponent = DefaultPeriodDetectionThreshold2Exponent;
            m_Stage0PeriodDetectionThresholdExponent = DefaultStage0PeriodDetectionThresholdExponent;
            m_PeriodDetectionThresholdExponent = DefaultPeriodDetectionThresholdExponent;
            break;

        case LADefaults::MaxPerf:
            m_DetectionMethod = DefaultDetectionMethod;
            m_LAThresholdScaleExponent = DefaultLAThresholdScaleExponent + 12;
            m_LAThresholdCScaleExponent = DefaultLAThresholdCScaleExponent + 12;
            m_Stage0PeriodDetectionThreshold2Exponent = DefaultStage0PeriodDetectionThreshold2Exponent;
            m_PeriodDetectionThreshold2Exponent = DefaultPeriodDetectionThreshold2Exponent;
            m_Stage0PeriodDetectionThresholdExponent = DefaultStage0PeriodDetectionThresholdExponent;
            m_PeriodDetectionThresholdExponent = DefaultPeriodDetectionThresholdExponent;
            break;

        case LADefaults::MinMemory:
            m_DetectionMethod = DefaultDetectionMethod;
            m_LAThresholdScaleExponent = DefaultLAThresholdScaleExponent;
            m_LAThresholdCScaleExponent = DefaultLAThresholdCScaleExponent;
            m_Stage0PeriodDetectionThreshold2Exponent =
                DefaultStage0PeriodDetectionThreshold2Exponent + 3;
            m_PeriodDetectionThreshold2Exponent = DefaultPeriodDetectionThreshold2Exponent + 3;
            m_Stage0PeriodDetectionThresholdExponent = DefaultStage0PeriodDetectionThresholdExponent;
            m_PeriodDetectionThresholdExponent = DefaultPeriodDetectionThresholdExponent;
            break;

        default:
            break;
    }

    PopulateFloatsFromExponents();
}

} // namespace FractalShark
