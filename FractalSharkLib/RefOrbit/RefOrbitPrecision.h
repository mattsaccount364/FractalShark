#pragma once

#include "HDRFloatComplex.h"
#include "RefOrbit/RefOrbitKaratsuba.h"
#include "RefOrbit/RefOrbitPrecisionStats.h"
#include "ReturnMap/ReturnMapErrorBound.h"
#include "ScopedMpir.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace FractalShark {

// Native formats have a finite exponent range. The binary64 formats also
// need nearest publication beside the original truncated control value.
enum class RefOrbitSampleFormat { Native32, Native64, Hdr32, Hdr64 };

enum class RefOrbitErrorBudgetStatus {
    NotChecked,
    Bounded,
    Exact,
    ZeroGap,
    UnsupportedConversion,
    InvalidBound
};

// Logarithmic comparison-error magnitude in units of the component's full precision
// quantum, 2^(e-P). UsedBits includes the certificate's gap subtraction allowance;
// MaxBits is the strict limit at the boundary with the least remaining headroom.
// Only Bounded supplies numeric UsedBits/MaxBits. Signed values are intentional:
// a comparison bound smaller than one full precision quantum has a negative log.
struct RefOrbitComponentErrorBudget {
    double UsedBits{std::numeric_limits<double>::quiet_NaN()};
    double MaxBits{std::numeric_limits<double>::quiet_NaN()};
    // Z1 is the copied coordinate. Zero identifies an absent check.
    uint64_t StateIteration{};
    RefOrbitErrorBudgetStatus Status{RefOrbitErrorBudgetStatus::NotChecked};
};

// Each component can reach its tightest checked margin at a different state.
// Fast records use the conservative gap that actually certified the component;
// an inconclusive fast probe never becomes a record of a failed certificate.
struct RefOrbitWorstCertificationDiagnostics {
    RefOrbitComponentErrorBudget Real;
    RefOrbitComponentErrorBudget Imaginary;
};

// On-demand diagnostics for one complex state, not a minimum over the orbit.
// HeadroomBits = log2(gapLowerBound / comparisonErrorBound); the strict gap
// comparison passes only above zero. Infinite headroom with no component means
// an exact-zero error bound needs no gap test; unsupported conversions have NaNs.
struct RefOrbitCertificationDiagnostics {
    RefOrbitComponentErrorBudget Real;
    RefOrbitComponentErrorBudget Imaginary;
    double AccumulatedErrorBoundLog2{-std::numeric_limits<double>::infinity()};
    double GapRoundingBoundLog2{-std::numeric_limits<double>::infinity()};
    double ComparisonErrorBoundLog2{-std::numeric_limits<double>::infinity()};
    double GapLowerBoundLog2{std::numeric_limits<double>::infinity()};
    double HeadroomBits{std::numeric_limits<double>::infinity()};
    const char *Component{"none"};
    const char *Boundary{"none"};
    RefOrbitPrecisionFailure Failure{RefOrbitPrecisionFailure::None};
};

// Bounds for the update that produced the currently checked state. Primitive order
// is x*x, y*y, real subtraction, real coordinate addition, 2*x*y product,
// cross-product doubling, imaginary coordinate addition. Capture is explicitly enabled
// by an MT9 observer; ordinary rendering does not populate this diagnostic record.
struct RefOrbitStepDiagnostics {
    ReturnMapErrorBound InputError;
    ReturnMapErrorBound ClipX;
    ReturnMapErrorBound ClipY;
    ReturnMapErrorBound Linear;
    ReturnMapErrorBound Quadratic;
    ReturnMapErrorBound FixedRoundingAllowance;
    ReturnMapErrorBound LocalX;
    ReturnMapErrorBound LocalY;
    ReturnMapErrorBound OutputError;
    std::array<ReturnMapErrorBound, 7> PrimitiveErrors;
};

// All arithmetic pointers are borrowed until the synchronous callback returns.
// StateIteration numbers mathematical states: Z1 is the finite input coordinate.
// A fixed MT9 state has no certificate or step-bound record.
struct RefOrbitMT9StateView {
    uint64_t StateIteration;
    mpf_srcptr X;
    mpf_srcptr Y;
    mpf_srcptr Cx;
    mpf_srcptr Cy;
    mp_bitcnt_t WorkingBits;
    bool Certified;
    const RefOrbitCertificationDiagnostics *Certification;
    const RefOrbitStepDiagnostics *Step;
};

class RefOrbitMT9DiagnosticObserver {
public:
    virtual ~RefOrbitMT9DiagnosticObserver() = default;
    virtual void OnState(const RefOrbitMT9StateView &state) = 0;
    // The input is already clipped, but no multiplication has overwritten it.
    virtual void OnStepInput(uint64_t stateIteration, mpf_srcptr x, mpf_srcptr y) = 0;
};

// MT9 only: enclose divergence from the fixed full-precision MT9 computation
// using the same finite copied coordinates. No fixed orbit is calculated here.
// The derivative only proposes precision; restoring full width never erases an
// accumulated difference. Conversion certification concerns fixed equivalence,
// not the exact mathematical orbit or the accuracy of downstream rendering.
class RefOrbitPrecisionSchedule {
public:
    RefOrbitPrecisionSchedule(mp_bitcnt_t fullBits, mpf_srcptr copiedCx, mpf_srcptr copiedCy);
    ~RefOrbitPrecisionSchedule();
    RefOrbitPrecisionSchedule(const RefOrbitPrecisionSchedule &) = delete;
    RefOrbitPrecisionSchedule &operator=(const RefOrbitPrecisionSchedule &) = delete;

    mp_bitcnt_t BeginStep(mpf_srcptr x, mpf_srcptr y, bool allowReduction);
    void AddStateTruncation(ReturnMapErrorBound xError, ReturnMapErrorBound yError);
    void FinishStep(ReturnMapErrorBound localXError, ReturnMapErrorBound localYError);
    // Products have already completed. Consume their rounding metadata before each
    // MPIR operation overwrites it, then advance the state and its error disk together.
    void ComputeStep(mpf_ptr x,
                     mpf_ptr y,
                     mpf_ptr xSquared,
                     mpf_ptr ySquared,
                     mpf_ptr cross,
                     mpf_ptr temporary,
                     mpf_srcptr cx,
                     mpf_srcptr cy);
    bool Certify(mpf_srcptr x, mpf_srcptr y, RefOrbitSampleFormat format);
    // Test an independently supplied absolute error disk without advancing
    // the MT9 schedule or changing its error history and diagnostics.
    bool CertifyCoordinate(mpf_srcptr value,
                           RefOrbitSampleFormat format,
                           ReturnMapErrorBound radius,
                           double &minimumHeadroom);
    bool CertifyDisk(mpf_srcptr x,
                     mpf_srcptr y,
                     RefOrbitSampleFormat format,
                     ReturnMapErrorBound radius,
                     double &minimumHeadroom);
    const RefOrbitDynamicPrecisionStats &GetStats() const;
    // Difference from fixed MT9, including state clipping and transported residuals.
    ReturnMapErrorBound GetError() const;
    void EnableDiagnosticCapture(bool enabled);
    const RefOrbitStepDiagnostics &GetStepDiagnostics() const;
    // Formats stored bounds without replaying any state or changing route counters.
    RefOrbitWorstCertificationDiagnostics DescribeWorstCertification() const;
    // On-demand diagnostic replay for a warning or observer; never changes attempt status.
    RefOrbitCertificationDiagnostics DescribeCertification(mpf_srcptr x,
                                                           mpf_srcptr y,
                                                           RefOrbitSampleFormat format);

    // On-demand replay of the same boundary checks for two projected windows.
    // The GPU's full-state error is shared, but window clipping scales separately.
    RefOrbitCertificationDiagnostics DescribeProjection(mpf_srcptr x,
                                                        mpf_srcptr y,
                                                        RefOrbitSampleFormat format,
                                                        ReturnMapErrorBound xError,
                                                        ReturnMapErrorBound yError);

private:
    // Store only fixed-size bound descriptors, never MPIR limbs or orbit snapshots.
    // Pressure is comparison/gap, normalized for ranking without logarithms.
    struct CertificationRecord {
        ReturnMapErrorBound Comparison;
        ReturnMapErrorBound Gap;
        int64_t ComponentExponent{};
        HDRFloat<double, HDROrder::Left, int64_t> Pressure{};
        uint64_t StateIteration{};
        RefOrbitErrorBudgetStatus Status{RefOrbitErrorBudgetStatus::NotChecked};
        bool Failed{};
    };

    // Raw regular-certificate results are shared by production and on-demand
    // diagnostics. They own no limbs and never update attempt history or counters.
    struct GapCertificate {
        bool Midpoint{};
        ReturnMapErrorBound Rounding;
        ReturnMapErrorBound Comparison;
        ReturnMapErrorBound Gap;
    };
    struct ComponentCertificate {
        RefOrbitErrorBudgetStatus Status{RefOrbitErrorBudgetStatus::Exact};
        int64_t Exponent{};
        std::array<GapCertificate, 2> Gaps;
        size_t GapCount{};
    };

    ReturnMapErrorBound FixedRoundingAllowance(ReturnMapErrorBound fixedRadius) const;
    void RecordCertificationStatus(CertificationRecord &record, RefOrbitErrorBudgetStatus status);
    void RecordCertification(CertificationRecord &record,
                             ReturnMapErrorBound comparison,
                             ReturnMapErrorBound gap,
                             int64_t componentExponent,
                             bool passes);
    RefOrbitPrecisionFailure CertifyComponent(mpf_srcptr value,
                                              RefOrbitSampleFormat format,
                                              CertificationRecord &record);
    // A false fast result is inconclusive; only the regular certificate may reject.
    static bool TryCertifyComponentFast(mpf_srcptr value,
                                        RefOrbitSampleFormat format,
                                        ReturnMapErrorBound radius,
                                        int64_t &exponent,
                                        ReturnMapErrorBound &gap);
    ComponentCertificate EvaluateComponent(mpf_srcptr value,
                                           RefOrbitSampleFormat format,
                                           bool detailed,
                                           ReturnMapErrorBound radius);
    RefOrbitComponentErrorBudget DescribeBudget(RefOrbitErrorBudgetStatus status,
                                                uint64_t stateIteration,
                                                ReturnMapErrorBound comparison,
                                                ReturnMapErrorBound gap,
                                                int64_t componentExponent) const;

    mp_bitcnt_t m_FullBits;
    mp_bitcnt_t m_Quantum;
    // A shared binary exponent preserves complex rotations without overflowing a double.
    HDRFloatComplex<double, int64_t> m_Derivative{int64_t{0}, 1.0, 0.0};
    ReturnMapErrorBound m_CScale;
    ReturnMapErrorBound m_FixedCoordinateScale;
    // Zero through the identical full-width prefix; thereafter the radius of the
    // dynamic-minus-fixed difference. Contraction is possible, reset is not.
    ReturnMapErrorBound m_Error;
    ReturnMapErrorBound m_StepRadius;
    ReturnMapErrorBound m_DifferenceRadius;
    bool m_DivergenceActive{};
    bool m_RealAxis;
    RefOrbitDynamicPrecisionStats m_Stats;
    bool m_DiagnosticCapture{};
    RefOrbitStepDiagnostics m_StepDiagnostics;
    CertificationRecord m_WorstReal;
    CertificationRecord m_WorstImaginary;
    // The boundary is a short exact dyadic; the gap has enough preallocated limbs
    // for exact subtraction from any working state, including very deep near-returns.
    // No verification multiplication or per-sample allocation growth is needed.
    ScopedMpirTemporaries<mpf_t, 1> m_Boundary;
    ScopedMpirTemporaries<mpf_t, 1> m_Gap;
};

// Raw precision changes never change the allocation. Restore its original size before
// HighPrecision calls mpf_clear, including on cancellation and an abandoned attempt.
class RefOrbitStatePrecision {
public:
    RefOrbitStatePrecision(
        mpf_ptr x, mpf_ptr y, mpf_ptr xSquared, mpf_ptr ySquared, mpf_ptr cross, mpf_ptr temporary);
    RefOrbitStatePrecision(const RefOrbitStatePrecision &) = delete;
    RefOrbitStatePrecision &operator=(const RefOrbitStatePrecision &) = delete;
    void Set(mp_bitcnt_t bits, RefOrbitPrecisionSchedule &schedule);

private:
    mpf_ptr m_X;
    mpf_ptr m_Y;
    ScopedMpirPrecision<6> m_WorkingPrecision;
    mp_bitcnt_t m_CurrentBits;
};

} // namespace FractalShark
