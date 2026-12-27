#pragma once

#include "TaskWorkers.h"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <type_traits>

#include "FeatureFinderMode.h"
#include "FloatComplex.h"
#include "HighPrecision.h"
#include "PerturbationResultsHelpers.h"

namespace FractalShark {

struct DiagnosticState {
    // Zero in legacy checkpoints. During a pass the precision is immutable.
    uint64_t activePrecisionBits{};
    bool fullPrecisionRecovery{}; // Read only for legacy checkpoint compatibility.
    HDRFloat<double> rho2{};
    HDRFloat<double> err{};
    HDRFloat<double> step_norm{};
    int targetExp{};
    int normalized_bits{};
    int est_remaining{};
    bool wantHalley{};
    bool valid{};                    // true after first completed NR step populates convergence fields
    double z_mag2{};                 // |z|² at last progress/abort — orbit bounded if ~1-2
    double inner_pct{};              // innerIteration / period * 100
    HDRFloat<double> c_cand_dist2{}; // |c - cand|² — squared displacement from the Phase B seed
};

enum class NRCheckpointPhase { Main, Final, Complete };

const char *NRCheckpointPhaseName(NRCheckpointPhase phase);

struct NRCheckpointData {
    uint64_t period;
    mp_bitcnt_t coord_prec;
    int scaleExp2;
    uint32_t iteration;
    NRCheckpointPhase phase;
    HighPrecision c_re, c_im;
    HighPrecision cand_re, cand_im;
    HighPrecision sqrRadius;
    HighPrecision intrinsicRadius;
    uint64_t numIterationsAtFind;
    uint64_t innerIteration;
    DiagnosticState diag;
};

bool ReadFullNRCheckpoint(NRCheckpointData &out);
std::string ComputeNRCheckpointPreviewZoom(const DiagnosticState &diag,
                                           const HighPrecision &intrinsicRadius);
void DeleteNRCheckpoint();

template <typename IterType, class T, PerturbExtras PExtras> class PerturbationResults;
namespace OrbitStorage {
template <typename IterType, class T, PerturbExtras PExtras> class Reader;
}
template <typename IterType, class Float, class SubType, PerturbExtras PExtras> class LAReference;

class FeatureSummary;

enum class NRPolishStatus {
    Accepted,
    Cancelled,
    Rejected,
    SingularDerivative,
    IterationLimit,
    NumericalFailure
};

struct NRPolishResult {
    NRPolishStatus status;
    uint32_t iterations;
};

template <class IterType, class T, PerturbExtras PExtras>
class FeatureFinder final : public TemplateHelpers<IterType, T, PExtras> {
public:
    using TemplateHelpers = TemplateHelpers<IterType, T, PExtras>;
    using SubType = TemplateHelpers::SubType;
    using C = TemplateHelpers::template HDRFloatComplex<SubType>;

    using IterTypeFull = uint64_t;

    struct Params {
        Params()
            : MaxNewtonIters(32), RelStepTol{std::is_same_v<SubType, float> ? 0x1p-20 : 0x1p-40},
              PrintResult(true)
        {
            HdrReduce(RelStepTol);
        }

        uint32_t MaxNewtonIters;

        T RelStepTol;

        bool PrintResult;
    };

    FeatureFinder() = default;
    explicit FeatureFinder(const Params &p) : m_params(p) {}
    explicit FeatureFinder(Platform::TaskWorkers &team) : m_NewtonWorkers(&team) {}

    bool FindPeriodicPoint(IterType maxIters, FeatureSummary &feature) const;

    bool FindPeriodicPoint(IterType maxIters,
                           const PerturbationResults<IterType, T, PExtras> &results,
                           OrbitStorage::Reader<IterType, T, PExtras> &dec,
                           FeatureSummary &feature) const;

    bool FindPeriodicPoint(IterType maxIters,
                           const PerturbationResults<IterType, T, PExtras> &results,
                           OrbitStorage::Reader<IterType, T, PExtras> &dec,
                           LAReference<IterType, T, SubType, PExtras> &laRef,
                           FeatureSummary &feature) const;

    bool RefinePeriodicPoint_HighPrecision(FeatureSummary &feature,
                                           NRInnerLoopBackend backend,
                                           bool gpuAvailable,
                                           NRCheckpointSavePolicy checkpointSavePolicy) const;

private:
    struct PeriodSearchState;
    enum class LASearchResult { Found, ContinuePT, RetryPT, Cancelled };

    // Evaluator policy for direct iteration (no perturbation)
    struct DirectEvaluator {
        const FeatureFinder *self;

        template <bool FindPeriod>
        bool Eval(const C &c,
                  const HighPrecision &cX_hp,
                  const HighPrecision &cY_hp,
                  T SqrRadius,
                  IterTypeFull maxIters,
                  IterType &ioPeriod,
                  C &outDiff,
                  C &outDzdc,
                  C &outZcoeff,
                  T &outResidual2) const;
    };

    // Evaluator policy for perturbation theory iteration
    struct PTEvaluator {
        const FeatureFinder *self;
        const PerturbationResults<IterType, T, PExtras> *results;
        OrbitStorage::Reader<IterType, T, PExtras> *dec;

        template <bool FindPeriod>
        bool Eval(const C &c,
                  const HighPrecision &cX_hp,
                  const HighPrecision &cY_hp,
                  T SqrRadius,
                  IterTypeFull maxIters,
                  IterType &ioPeriod,
                  C &outDiff,
                  C &outDzdc,
                  C &outZcoeff,
                  T &outResidual2) const;
    };

    // NEW: Evaluator policy for Linear Approximation iteration
    struct LAEvaluator {
        const FeatureFinder *self;
        const PerturbationResults<IterType, T, PExtras> *results;
        OrbitStorage::Reader<IterType, T, PExtras> *dec;
        LAReference<IterType, T, SubType, PExtras> *laRef;

        template <bool FindPeriod>
        bool Eval(const C &c,
                  const HighPrecision &cX_hp,
                  const HighPrecision &cY_hp,
                  T SqrRadius,
                  IterTypeFull maxIters,
                  IterType &ioPeriod,
                  C &outDiff,
                  C &outDzdc,
                  C &outZcoeff,
                  T &outResidual2) const;
    };

    template <class EvalPolicy>
    bool FindPeriodicPoint_Common(IterType refIters,
                                  FeatureSummary &feature,
                                  EvalPolicy &&evaluator) const;

    T ChebAbs(const C &a) const;

    LASearchResult Evaluate_LA(const PerturbationResults<IterType, T, PExtras> &results,
                               LAReference<IterType, T, SubType, PExtras> &laRef,
                               const HighPrecision &cXHp,
                               const HighPrecision &cYHp,
                               T radius,
                               IterTypeFull maxIters,
                               PeriodSearchState &state,
                               IterType &ioPeriod,
                               C &outDiff,
                               C &outDzdc,
                               C &outZcoeff,
                               T &outResidual2) const;

    template <bool FindPeriod>
    bool Evaluate_PT(const PerturbationResults<IterType, T, PExtras> &results,
                     OrbitStorage::Reader<IterType, T, PExtras> &dec,
                     const HighPrecision &cXHp,
                     const HighPrecision &cYHp,
                     T R,
                     IterTypeFull maxIters,
                     PeriodSearchState *resumeState,
                     IterType &ioPeriod,
                     C &outDiff,
                     C &outDzdc,
                     C &outZcoeff,
                     T &outResidual2) const;

    bool Evaluate_FindPeriod_Direct(const C &c,
                                    IterTypeFull maxIters,
                                    T R,
                                    IterType &outPeriod,
                                    C &outDiff,
                                    C &outDzdc,
                                    C &outZcoeff,
                                    T &outResidual2) const;

    bool Evaluate_PeriodResidualAndDzdc_Direct(
        const C &c, IterType period, C &outDiff, C &outDzdc, C &outZcoeff, T &outResidual2) const;

    HighPrecision ComputeIntrinsicRadius_HP(const C &zcoeff, const C &dzdc) const;

    static C Div(const C &a, const C &b);

    // Promote any scalar (float, double, HDRFloat<float>, etc.) to HDRFloat<double>.
    template <class V>
    static HDRFloat<double>
    PromoteToHdrD(const V &v)
    {
        if constexpr (std::is_arithmetic_v<V>) {
            return HDRFloat<double>(static_cast<double>(v));
        } else {
            return HDRFloat<double>(v.exp, static_cast<double>(v.mantissa));
        }
    }

    // Demote HDRFloat<double> back to the FeatureFinder's scalar type T.
    static T
    DemoteToT(const HDRFloat<double> &h)
    {
        if constexpr (std::is_arithmetic_v<T>) {
            return static_cast<T>(static_cast<double>(h));
        } else {
            return T(h.exp, static_cast<SubType>(h.mantissa));
        }
    }

    static T ToScalar(const HighPrecision &v);

    NRPolishResult RefinePeriodicPoint_WithMPF(HighPrecision &cXHp,
                                               HighPrecision &cYHp,
                                               IterType period,
                                               mp_bitcnt_t coordPrec,
                                               const HighPrecision &sqrRadiusHp,
                                               int scaleExp2ForDeriv,
                                               NRInnerLoopBackend backend,
                                               const HighPrecision &intrinsicRadius,
                                               uint64_t numIterationsAtFind,
                                               NRCheckpointSavePolicy checkpointSavePolicy) const;

private:
    Params m_params{};
    mutable Platform::TaskWorkers m_StandaloneWorkers;
    Platform::TaskWorkers *m_NewtonWorkers{};
};

} // namespace FractalShark
