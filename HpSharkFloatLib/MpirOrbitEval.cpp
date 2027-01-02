#include "MpirOrbitEval.h"
#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "FeatureFinderProgress.h"

#include <atomic>
#include <bit>
#include <chrono>
#include <format>
#include <iomanip>
#include <limits>

// ============================================================
// Spin-based multiply worker
// ============================================================

namespace FractalShark {

struct alignas(64) MulJob {
    mpf_ptr out{};
    mpf_srcptr a{};
    mpf_srcptr b{};
};

struct MulWorkerParams {
    int idx{};
    MulJob *jobs{};
    std::atomic<uint64_t> *jobGen{};
    std::atomic<uint64_t> *doneGen{};
};

static void
MulWorkerMain(MulWorkerParams p)
{
    FractalShark::Platform::SetCurrentThreadName(std::format(L"MpirOrbit MulWorker {}", p.idx).c_str());
    uint64_t seen = 0;

    for (;;) {
        uint64_t g;
        do {
            g = p.jobGen[p.idx].load(std::memory_order_acquire);
            if (g == (std::numeric_limits<uint64_t>::max)())
                return;
        } while (g == seen);

        const MulJob &jb = p.jobs[p.idx];
        mpf_mul(jb.out, jb.a, jb.b);

        p.doneGen[p.idx].store(g, std::memory_order_release);
        seen = g;
    }
}

// ============================================================
// Multi-threaded MPIR orbit evaluation
// ============================================================

uint64_t
EvaluateCriticalOrbitAndDerivsMT(const mpf_complex &cCoord,
                                 uint64_t period,
                                 mpf_complex &zCoord,
                                 mpf_complex &dzdcDeriv,
                                 HDRFloat<double> &d2rHdr,
                                 HDRFloat<double> &d2iHdr,
                                 mp_bitcnt_t derivPrec,
                                 mp_bitcnt_t coordPrec,
                                 uint64_t startIter,
                                 void (*onProgress)(uint64_t, void *),
                                 void *progressContext)
{
    Platform::TaskWorkers team;
    return EvaluateCriticalOrbitAndDerivsMT(team,
                                            cCoord,
                                            period,
                                            zCoord,
                                            dzdcDeriv,
                                            d2rHdr,
                                            d2iHdr,
                                            derivPrec,
                                            coordPrec,
                                            startIter,
                                            onProgress,
                                            progressContext);
}

// Match the CUDA observation exactly. A binary64 conversion would
// discard eleven bits of the normalized leading word. Only occupied
// limbs belong to the number, and the sign is irrelevant to a norm.
static HpShark::FeatureFinderHead
ObserveComponent(mpf_srcptr value)
{
    static_assert(GMP_NUMB_BITS == std::numeric_limits<uint64_t>::digits);
    const int64_t size = value->_mp_size;
    const auto count = size < 0 ? -size : size;
    if (!count)
        return {};

    const uint64_t high = value->_mp_d[count - 1];
    const auto shift = std::countl_zero(high);
    uint64_t leading = high << shift;
    if (shift && count > 1)
        leading |= uint64_t{value->_mp_d[count - 2]} >> (GMP_NUMB_BITS - shift);

    // The consumer rejects exponents outside its signed 32-bit range.
    // Reject before converting a potentially much larger GMP limb index
    // to bits so the conversion itself cannot overflow on Linux.
    const int64_t exponent = value->_mp_exp;
    if (exponent > INT32_MAX || exponent < INT32_MIN)
        return {leading, exponent};
    return {leading, exponent * GMP_NUMB_BITS - shift};
}

static bool
ObserveFeatureFinderStep(HpShark::FeatureFinderWindow window,
                         uint64_t done,
                         const mpf_complex &z,
                         const mpf_complex &d,
                         const HDRFloat<double> &qx,
                         const HDRFloat<double> &qy)
{
    const auto x = ObserveComponent(z.re);
    const auto y = ObserveComponent(z.im);
    window.Rows[done - 1] = HpShark::FeatureFinderObservation::Capture(
        x, y, ObserveComponent(d.re), ObserveComponent(d.im), qx, qy);
    return done >= window.First && (!x.Leading || x.Exponent <= window.ReturnExponent) &&
           (!y.Leading || y.Exponent <= window.ReturnExponent);
}

template <bool Observe>
static uint64_t
RunFeatureFinderMT(Platform::TaskWorkers &team,
                   const mpf_complex &cCoord,
                   uint64_t period,
                   mpf_complex &zCoord,
                   mpf_complex &dzdcDeriv,
                   HDRFloat<double> &d2rHdr,
                   HDRFloat<double> &d2iHdr,
                   mp_bitcnt_t derivPrec,
                   mp_bitcnt_t coordPrec,
                   uint64_t startIter,
                   void (*onProgress)(uint64_t, void *),
                   void *progressContext,
                   HpShark::FeatureFinderWindow observation)
{
    // The batch releases every borrowed pointer before scratch destruction,
    // including when a progress callback unwinds this evaluation.
    struct Scratch {
        mpf_complex zDeriv, tmpBDeriv, tmpZCoord;
        mpf_t trD, tiD, t1D, t2D, trC, tiC, t1C, t2C;
        mpf_t wOutDeriv[4];
        mpf_t wOutCoord[3];

        Scratch(mp_bitcnt_t derivPrec, mp_bitcnt_t coordPrec)
        {
            mpf_complex_init(zDeriv, derivPrec);
            mpf_complex_init(tmpBDeriv, derivPrec);
            mpf_complex_init(tmpZCoord, coordPrec);

            mpf_init2(trD, derivPrec);
            mpf_init2(tiD, derivPrec);
            mpf_init2(t1D, derivPrec);
            mpf_init2(t2D, derivPrec);
            mpf_init2(trC, coordPrec);
            mpf_init2(tiC, coordPrec);
            mpf_init2(t1C, coordPrec);
            mpf_init2(t2C, coordPrec);

            for (int k = 0; k < 4; ++k)
                mpf_init2(wOutDeriv[k], derivPrec);
            for (int k = 0; k < 3; ++k)
                mpf_init2(wOutCoord[k], coordPrec);
        }
        ~Scratch()
        {
            for (int k = 0; k < 4; ++k)
                mpf_clear(wOutDeriv[k]);
            for (int k = 0; k < 3; ++k)
                mpf_clear(wOutCoord[k]);

            mpf_clear(trD);
            mpf_clear(tiD);
            mpf_clear(t1D);
            mpf_clear(t2D);
            mpf_clear(trC);
            mpf_clear(tiC);
            mpf_clear(t1C);
            mpf_clear(t2C);
            mpf_complex_clear(zDeriv);
            mpf_complex_clear(tmpBDeriv);
            mpf_complex_clear(tmpZCoord);
        }
    };
    auto [zDeriv, tmpBDeriv, tmpZCoord, trD, tiD, t1D, t2D, trC, tiC, t1C, t2C, wOutDeriv, wOutCoord] =
        Scratch(derivPrec, coordPrec);

    // Initialize state (only when starting fresh; on resume, caller provides state)
    if (startIter == 0) {
        mpf_set_ui(zCoord.re, 0);
        mpf_set_ui(zCoord.im, 0);
        mpf_set_ui(dzdcDeriv.re, 0);
        mpf_set_ui(dzdcDeriv.im, 0);
    }

    using T = HDRFloat<double>;
    T localD2r = (startIter == 0) ? T{} : T{d2rHdr};
    T localD2i = (startIter == 0) ? T{} : T{d2iHdr};
    T zr, zi, dzr, dzi;
    T dz2r, dz2i, zd2r, zd2i, sumr, sumi;

    static constexpr int NWORK = 7;

    alignas(64) MulJob wJob[NWORK];
    alignas(64) std::atomic<uint64_t> jobGen[NWORK];
    alignas(64) std::atomic<uint64_t> doneGen[NWORK];

    for (int k = 0; k < NWORK; ++k) {
        jobGen[k].store(0, std::memory_order_relaxed);
        doneGen[k].store(0, std::memory_order_relaxed);
    }

    MulWorkerParams wParams[NWORK];
    for (int k = 0; k < NWORK; ++k) {
        wParams[k].idx = k;
        wParams[k].jobs = wJob;
        wParams[k].jobGen = jobGen;
        wParams[k].doneGen = doneGen;
    }

    // One wake per evaluation. The generation protocol below remains local to
    // this call, so a resumed evaluation starts with fresh mailboxes too.
    Platform::TaskWorkers::Batch workers(
        team,
        NWORK,
        [&](size_t k) { MulWorkerMain(wParams[k]); },
        [&] {
            for (auto &generation : jobGen)
                generation.store((std::numeric_limits<uint64_t>::max)(), std::memory_order_release);
        });

    uint64_t mainGen[NWORK]{};

    auto dispatchMul = [&](int idx, mpf_ptr out, mpf_srcptr a, mpf_srcptr b) {
        wJob[idx].out = out;
        wJob[idx].a = a;
        wJob[idx].b = b;
        const uint64_t g = ++mainGen[idx];
        jobGen[idx].store(g, std::memory_order_release);
    };

    auto waitDone = [&](int idx) {
        const uint64_t g = mainGen[idx];
        while (doneGen[idx].load(std::memory_order_acquire) != g) {
            if (workers.Failed())
                workers.Wait();
        }
    };

    uint64_t itersCompleted = startIter;
    auto startTime = std::chrono::steady_clock::now();

    for (uint64_t i = startIter; i < period; ++i) {
        if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 && i > startIter) {
            if (AbortMonitor::GetStopCalculatingGlobal()) {
                break;
            }
        }

        if (onProgress && HpShark::FeatureFinderCheckpointDue<1>(i - startIter)) {
            d2rHdr = HDRFloat<double>(localD2r);
            d2iHdr = HDRFloat<double>(localD2i);

            auto now = std::chrono::steady_clock::now();
            double elapsedSec = std::chrono::duration<double>(now - startTime).count();
            double itersPerSec = (elapsedSec > 0) ? (i - startIter) / elapsedSec : 0;
            double etaHours = (itersPerSec > 0) ? (period - i) / itersPerSec / 3600.0 : 0;

            {
                auto log = FractalShark::Log::LogLine(__FILE__, __LINE__);
                log << "    CPU-MT inner: " << i << " / " << period;
                T magnitude = T(zCoord.re).square() + T(zCoord.im).square();
                HdrReduce(magnitude);
                log << " |z|^2=" << magnitude.ToString<false>();
                if (itersPerSec > 0) {
                    log << " (" << static_cast<uint64_t>(itersPerSec) << " iter/s, ETA: " << std::fixed
                        << std::setprecision(1) << etaHours << " hrs)";
                }
            }

            onProgress(i, progressContext);
        }

        dispatchMul(4, wOutCoord[0], zCoord.re, zCoord.re);
        dispatchMul(5, wOutCoord[1], zCoord.im, zCoord.im);
        dispatchMul(6, wOutCoord[2], zCoord.re, zCoord.im);

        mpf_set(zDeriv.re, zCoord.re);
        mpf_mul_ui(tmpBDeriv.re, zDeriv.re, 2);
        dispatchMul(0, wOutDeriv[0], dzdcDeriv.re, tmpBDeriv.re);

        mpf_set(zDeriv.im, zCoord.im);
        mpf_mul_ui(tmpBDeriv.im, zDeriv.im, 2);

        dispatchMul(1, wOutDeriv[1], dzdcDeriv.im, tmpBDeriv.im);
        dispatchMul(2, wOutDeriv[2], dzdcDeriv.re, tmpBDeriv.im);
        dispatchMul(3, wOutDeriv[3], dzdcDeriv.im, tmpBDeriv.re);

        // d2 update (HDRFloat, overlaps with multiply workers)
        // A bounded orbit can have an enormous derivative. Construct HDR
        // directly so MPIR extracts the exponent before binary64 rounding.
        zr = T(zDeriv.re);
        zi = T(zDeriv.im);
        dzr = T(dzdcDeriv.re);
        dzi = T(dzdcDeriv.im);

        {
            const T dzr2 = dzr * dzr;
            const T dzi2 = dzi * dzi;
            dz2r = dzr2 - dzi2;
            HdrReduce(dz2r);
            dz2i = T{2.0} * (dzr * dzi);
            HdrReduce(dz2i);
        }

        {
            zd2r = zr * localD2r - zi * localD2i;
            HdrReduce(zd2r);
            zd2i = zr * localD2i + zi * localD2r;
            HdrReduce(zd2i);
        }

        sumr = dz2r + zd2r;
        sumi = dz2i + zd2i;
        HdrReduce(sumr);
        HdrReduce(sumi);

        localD2r = T{2.0} * sumr;
        localD2i = T{2.0} * sumi;

        waitDone(0);
        waitDone(1);
        mpf_sub(trD, wOutDeriv[0], wOutDeriv[1]);

        waitDone(2);
        waitDone(3);
        mpf_add(tiD, wOutDeriv[2], wOutDeriv[3]);

        mpf_set(dzdcDeriv.re, trD);
        mpf_set(dzdcDeriv.im, tiD);
        mpf_add_ui(dzdcDeriv.re, dzdcDeriv.re, 1);

        waitDone(4);
        waitDone(5);
        mpf_sub(trC, wOutCoord[0], wOutCoord[1]);

        waitDone(6);
        mpf_mul_ui(tiC, wOutCoord[2], 2);

        mpf_set(tmpZCoord.re, trC);
        mpf_set(tmpZCoord.im, tiC);

        mpf_add(zCoord.re, tmpZCoord.re, cCoord.re);
        mpf_add(zCoord.im, tmpZCoord.im, cCoord.im);

        itersCompleted = i + 1;
        if constexpr (Observe) {
            if (ObserveFeatureFinderStep(
                    observation, itersCompleted - startIter, zCoord, dzdcDeriv, localD2r, localD2i))
                break;
        }
    }

    d2rHdr = HDRFloat<double>(localD2r);
    d2iHdr = HDRFloat<double>(localD2i);

    workers.Wait();

    return itersCompleted;
}

// ============================================================
// Single-threaded MPIR orbit evaluation
// Same math as MT but all multiplies sequential (no worker threads).
// ============================================================

// The independent hierarchical scan consumes only Z and D. In particular,
// none of the HDR projections used to evaluate Q feeds either MPIR
// recurrence. Keep the ordinary and observed loops fully specialized.
template <bool Observe, bool Curvature>
static uint64_t
RunFeatureFinderST(const mpf_complex &cCoord,
                   uint64_t period,
                   mpf_complex &zCoord,
                   mpf_complex &dzdcDeriv,
                   HDRFloat<double> &d2rHdr,
                   HDRFloat<double> &d2iHdr,
                   mp_bitcnt_t derivPrec,
                   mp_bitcnt_t coordPrec,
                   uint64_t startIter,
                   void (*onProgress)(uint64_t, void *),
                   void *progressContext,
                   HpShark::FeatureFinderWindow observation,
                   std::atomic<uint32_t> *published)
{
    static_assert(!Observe || Curvature);
    // Scratch temporaries
    mpf_complex zDeriv, tmpBDeriv, tmpZCoord;
    mpf_complex_init(zDeriv, derivPrec);
    mpf_complex_init(tmpBDeriv, derivPrec);
    mpf_complex_init(tmpZCoord, coordPrec);

    mpf_t trD, tiD, t1D, t2D, trC, tiC, t1C, t2C;
    mpf_init2(trD, derivPrec);
    mpf_init2(tiD, derivPrec);
    mpf_init2(t1D, derivPrec);
    mpf_init2(t2D, derivPrec);
    mpf_init2(trC, coordPrec);
    mpf_init2(tiC, coordPrec);
    mpf_init2(t1C, coordPrec);
    mpf_init2(t2C, coordPrec);

    // Initialize state (only when starting fresh; on resume, caller provides state)
    if (startIter == 0) {
        mpf_set_ui(zCoord.re, 0);
        mpf_set_ui(zCoord.im, 0);
        mpf_set_ui(dzdcDeriv.re, 0);
        mpf_set_ui(dzdcDeriv.im, 0);
    }

    using T = HDRFloat<double>;
    T localD2r = (startIter == 0) ? T{} : T{d2rHdr};
    T localD2i = (startIter == 0) ? T{} : T{d2iHdr};
    T zr, zi, dzr, dzi;
    T dz2r, dz2i, zd2r, zd2i, sumr, sumi;

    uint64_t itersCompleted = startIter;
    auto startTime = std::chrono::steady_clock::now();

    for (uint64_t i = startIter; i < period; ++i) {
        if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 && i > startIter) {
            if (AbortMonitor::GetStopCalculatingGlobal()) {
                break;
            }
        }

        if (onProgress && HpShark::FeatureFinderCheckpointDue<1>(i - startIter)) {
            d2rHdr = HDRFloat<double>(localD2r);
            d2iHdr = HDRFloat<double>(localD2i);

            auto now = std::chrono::steady_clock::now();
            double elapsedSec = std::chrono::duration<double>(now - startTime).count();
            double itersPerSec = (elapsedSec > 0) ? (i - startIter) / elapsedSec : 0;
            double etaHours = (itersPerSec > 0) ? (period - i) / itersPerSec / 3600.0 : 0;

            {
                auto log = FractalShark::Log::LogLine(__FILE__, __LINE__);
                log << "    CPU-ST inner: " << i << " / " << period;
                T magnitude = T(zCoord.re).square() + T(zCoord.im).square();
                HdrReduce(magnitude);
                log << " |z|^2=" << magnitude.ToString<false>();
                if (itersPerSec > 0) {
                    log << " (" << static_cast<uint64_t>(itersPerSec) << " iter/s, ETA: " << std::fixed
                        << std::setprecision(1) << etaHours << " hrs)";
                }
            }

            onProgress(i, progressContext);
        }

        // Round z from coordPrec -> derivPrec
        mpf_set(zDeriv.re, zCoord.re);
        mpf_set(zDeriv.im, zCoord.im);

        if constexpr (Curvature) {
            // d2 update (HDRFloat): d2 <- 2*(dzdc^2 + z*d2)
            // A bounded orbit can have an enormous derivative. Construct HDR
            // directly so MPIR extracts the exponent before binary64 rounding.
            zr = T(zDeriv.re);
            zi = T(zDeriv.im);
            dzr = T(dzdcDeriv.re);
            dzi = T(dzdcDeriv.im);

            {
                const T dzr2 = dzr * dzr;
                const T dzi2 = dzi * dzi;
                dz2r = dzr2 - dzi2;
                HdrReduce(dz2r);
                dz2i = T{2.0} * (dzr * dzi);
                HdrReduce(dz2i);
            }

            {
                zd2r = zr * localD2r - zi * localD2i;
                HdrReduce(zd2r);
                zd2i = zr * localD2i + zi * localD2r;
                HdrReduce(zd2i);
            }

            sumr = dz2r + zd2r;
            sumi = dz2i + zd2i;
            HdrReduce(sumr);
            HdrReduce(sumi);

            localD2r = T{2.0} * sumr;
            localD2i = T{2.0} * sumi;
        }

        // dzdc update (mpf, derivPrec): dzdc <- 2*z*dzdc + 1
        mpf_mul_ui(tmpBDeriv.re, zDeriv.re, 2);
        mpf_mul_ui(tmpBDeriv.im, zDeriv.im, 2);

        mpf_mul(t1D, dzdcDeriv.re, tmpBDeriv.re);
        mpf_mul(t2D, dzdcDeriv.im, tmpBDeriv.im);
        mpf_sub(trD, t1D, t2D);

        mpf_mul(t1D, dzdcDeriv.re, tmpBDeriv.im);
        mpf_mul(t2D, dzdcDeriv.im, tmpBDeriv.re);
        mpf_add(tiD, t1D, t2D);

        mpf_set(dzdcDeriv.re, trD);
        mpf_set(dzdcDeriv.im, tiD);
        mpf_add_ui(dzdcDeriv.re, dzdcDeriv.re, 1);

        // Orbit update (mpf, coordPrec): z <- z^2 + c
        mpf_mul(t1C, zCoord.re, zCoord.re);
        mpf_mul(t2C, zCoord.im, zCoord.im);
        mpf_sub(trC, t1C, t2C);

        mpf_mul(t1C, zCoord.re, zCoord.im);
        mpf_mul_ui(tiC, t1C, 2);

        mpf_add(zCoord.re, trC, cCoord.re);
        mpf_add(zCoord.im, tiC, cCoord.im);

        itersCompleted = i + 1;
        if constexpr (Observe) {
            const auto done = itersCompleted - startIter;
            if (ObserveFeatureFinderStep(observation, done, zCoord, dzdcDeriv, localD2r, localD2i))
                break;
            // Publish small groups of immutable rows, keeping the shared
            // counter off the cache-coherence path for most iterations.
            // A short return is always drained by the owner after joining.
            constexpr uint32_t group = 32;
            if (published && done % group == 0)
                published->store(static_cast<uint32_t>(done), std::memory_order_release);
        }
    }

    d2rHdr = HDRFloat<double>(localD2r);
    d2iHdr = HDRFloat<double>(localD2i);

    mpf_clear(trD);
    mpf_clear(tiD);
    mpf_clear(t1D);
    mpf_clear(t2D);
    mpf_clear(trC);
    mpf_clear(tiC);
    mpf_clear(t1C);
    mpf_clear(t2C);
    mpf_complex_clear(zDeriv);
    mpf_complex_clear(tmpBDeriv);
    mpf_complex_clear(tmpZCoord);

    return itersCompleted;
}

uint64_t
EvaluateCriticalOrbitAndDerivsMT(Platform::TaskWorkers &team,
                                 const mpf_complex &cCoord,
                                 uint64_t period,
                                 mpf_complex &zCoord,
                                 mpf_complex &dzdcDeriv,
                                 HDRFloat<double> &d2rHdr,
                                 HDRFloat<double> &d2iHdr,
                                 mp_bitcnt_t derivPrec,
                                 mp_bitcnt_t coordPrec,
                                 uint64_t startIter,
                                 void (*onProgress)(uint64_t, void *),
                                 void *progressContext)
{
    return RunFeatureFinderMT<false>(team,
                                     cCoord,
                                     period,
                                     zCoord,
                                     dzdcDeriv,
                                     d2rHdr,
                                     d2iHdr,
                                     derivPrec,
                                     coordPrec,
                                     startIter,
                                     onProgress,
                                     progressContext,
                                     {});
}

uint64_t
EvaluateCriticalOrbitAndDerivsST(const mpf_complex &cCoord,
                                 uint64_t period,
                                 mpf_complex &zCoord,
                                 mpf_complex &dzdcDeriv,
                                 HDRFloat<double> &d2rHdr,
                                 HDRFloat<double> &d2iHdr,
                                 mp_bitcnt_t derivPrec,
                                 mp_bitcnt_t coordPrec,
                                 uint64_t startIter,
                                 void (*onProgress)(uint64_t, void *),
                                 void *progressContext)
{
    return RunFeatureFinderST<false, true>(cCoord,
                                           period,
                                           zCoord,
                                           dzdcDeriv,
                                           d2rHdr,
                                           d2iHdr,
                                           derivPrec,
                                           coordPrec,
                                           startIter,
                                           onProgress,
                                           progressContext,
                                           {},
                                           nullptr);
}

uint64_t
EvaluateFeatureFinderValidationST(const mpf_complex &parameter,
                                  uint64_t end,
                                  mpf_complex &z,
                                  mpf_complex &slope,
                                  mp_bitcnt_t bits,
                                  uint64_t start,
                                  void (*onProgress)(uint64_t, void *),
                                  void *context)
{
    HDRFloat<double> unusedReal{}, unusedImag{};
    return RunFeatureFinderST<false, false>(parameter,
                                            end,
                                            z,
                                            slope,
                                            unusedReal,
                                            unusedImag,
                                            bits,
                                            bits,
                                            start,
                                            onProgress,
                                            context,
                                            {},
                                            nullptr);
}

uint64_t
EvaluateObservedFeatureFinderOrbit(Platform::TaskWorkers &team,
                                   bool parallel,
                                   const mpf_complex &c,
                                   uint64_t end,
                                   mpf_complex &z,
                                   mpf_complex &d,
                                   HDRFloat<double> &qx,
                                   HDRFloat<double> &qy,
                                   mp_bitcnt_t slopeBits,
                                   mp_bitcnt_t coordBits,
                                   uint64_t start,
                                   HpShark::FeatureFinderWindow window,
                                   std::atomic<uint32_t> *published)
{
    if (parallel)
        return RunFeatureFinderMT<true>(
            team, c, end, z, d, qx, qy, slopeBits, coordBits, start, nullptr, nullptr, window);
    return RunFeatureFinderST<true, true>(
        c, end, z, d, qx, qy, slopeBits, coordBits, start, nullptr, nullptr, window, published);
}

} // namespace FractalShark
