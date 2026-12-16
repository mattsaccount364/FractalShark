#include "stdafx.h"

#include "KernelHpSharkReferenceOrbit_cu.h"
#include "KernelInvokeReferencePerf_cu.h"
#include "ReferencePackingStudy.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <memory>
#include <vector>

namespace ReferencePackingStudy {
namespace {
// Retain the prior unsigned control only in the CUDA comparison. The
// promoted path is always the ordinary GpuOrbitSession instantiation.
struct UnsignedControl {
    static constexpr uint32_t WideThreshold = 1024;
    static constexpr uint32_t DigitBits = 22;
    static constexpr uint32_t DigitLengthLimit = 1u << 15u;
    static constexpr bool Balanced = false;
};

// A control for the one-dimensional case only. Use the same recoding,
// support, roots, carry and output checks as production. Only eligibility
// changes. Neither control is instantiated by the application.
template <class P> struct UnguardedControl : HpShark::OrbitExecution<P> {
    static constexpr uint32_t WideThreshold = HpShark::OrbitExecution<P>::MatrixThreshold;
};

// Compare numerical fields only. The two full-width operands are copied
// separately after the production render readback, outside the timed part.
struct Evidence {
    std::vector<int64_t> Samples;
    std::vector<uint32_t> Words;
    uint64_t Completed{};
    PeriodicityResult Status{PeriodicityResult::Unknown};
    bool operator==(const Evidence &) const = default;
};

template <class P, class Digits>
Evidence
Measure(const Request &request, unsigned trial, std::ofstream &out, uint64_t limit)
{
    constexpr bool singleBlock = HpShark::OrbitExecution<P>::MinimumLength <= Digits::WideThreshold;
    // The report names the eligible trial width. For the guard-only
    // case every nontrivial step must select the unmodified B16 plan.
    constexpr auto reportedBits = singleBlock ? 16u : Digits::DigitBits;
    const HpShark::LaunchParams launch{0, 0};
    Evidence result;
    result.Samples.reserve(4 * limit + 6 * (1 + limit / HpSharkReferenceResults<P>::MaxOutputIters));
    const auto start = std::chrono::steady_clock::now();
    HpShark::GpuOrbitSession<P> session(
        launch, request.Radius, request.X, request.Y, request.Active, nullptr);
    auto &state = session.GetResults();
    const auto setup = std::chrono::steady_clock::now() - start;
    std::chrono::steady_clock::duration execution{};
    auto operand = std::make_unique<HpSharkFloat<P>>();
    const auto saveOperand = [&](const HpSharkFloat<P> *source) {
        ASSERT_EQ(cudaMemcpy(operand.get(), source, sizeof(*operand), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        result.Words.push_back(operand->GetNegative());
        result.Words.push_back(static_cast<uint32_t>(operand->Exponent));
        result.Words.insert(result.Words.end(), std::begin(operand->Digits), std::end(operand->Digits));
    };
    const auto saveHdr = [&](const auto &v) {
        result.Samples.push_back(v.getExp());
        result.Samples.push_back(std::bit_cast<uint32_t>(v.getMantissa()));
    };
    uint64_t probes = 0;
    uint64_t wide = 0;
    while (result.Completed < limit) {
        const auto count = std::min<uint64_t>(limit - result.Completed, state.MaxOutputIters);
        const auto begin = std::chrono::steady_clock::now();
        if constexpr (std::is_same_v<Digits, HpShark::OrbitExecution<P>>) {
            session.InvokeRenderChunk(count);
        } else {
            HpShark::InvokePackedReferenceKernel<P, Digits>(
                launch, state, count, HpShark::ReferenceConsumer::Render);
        }
        execution += std::chrono::steady_clock::now() - begin;
        ASSERT_TRUE(state.PeriodicityStatus != PeriodicityResult::Unknown);
        ASSERT_TRUE(state.OutputIterCount > 0 && state.OutputIterCount <= count);
        result.Completed += state.OutputIterCount;
        result.Status = state.PeriodicityStatus;
        result.Samples.push_back(static_cast<int64_t>(result.Status));
        result.Samples.push_back(state.OutputIterCount);
        for (uint64_t i = 0; i < state.OutputIterCount; ++i) {
            saveHdr(state.OutputIters[i].x);
            saveHdr(state.OutputIters[i].y);
        }
        saveHdr(state.DzdcX);
        saveHdr(state.DzdcY);
        saveOperand(&state.DeviceResults->ZReal);
        saveOperand(&state.DeviceResults->ZImag);
        if (result.Status != PeriodicityResult::Continue)
            break;
        ASSERT_EQ(state.OutputIterCount, count);

        // Only the last completed matrix step in each chunk is sampled.
        // The terminal period check can stop before planning, so skip it.
        auto &slots = state.Workspace->Iterations;
        const auto *last = (count & 1u) ? &slots.Even : &slots.Odd;
        HpSharkIterationSlot<P> slot{};
        ASSERT_EQ(cudaMemcpy(&slot, last, sizeof(slot), cudaMemcpyDeviceToHost), cudaSuccess);
        ++probes;
        if constexpr (singleBlock) {
            ASSERT_FALSE(slot.Wide.ok);
            if (slot.Plan.Kind == static_cast<uint32_t>(HpSharkReferenceIterationKind::Ntt)) {
                ASSERT_TRUE(slot.Plan.ActiveN > HpShark::TwoWayMatrix::SingleBlockLimit);
            }
        }
        if (slot.Wide.ok) {
            ASSERT_EQ(static_cast<uint32_t>(slot.Wide.b), Digits::DigitBits);
            ++wide;
        }
    }
    const auto ns = [](auto dt) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
    };
    out << request.View << ' ' << P::GlobalNumUint32 << ' ' << request.Active << ' ' << limit << ' '
        << trial << ' ' << reportedBits << ' ' << ns(setup) << ' ' << ns(execution) << ' '
        << result.Completed << ' ' << static_cast<int>(result.Status) << ' ' << wide << ' ' << probes
        << std::endl;
    ASSERT_TRUE(out.good());
    return result;
}

template <class P>
void
Compare(const Request &request, std::ofstream &out)
{
    ASSERT_TRUE(request.Active > P::GlobalNumUint32 / 2 && request.Active <= P::GlobalNumUint32);
    static_assert(HpShark::OrbitExecution<P>::Balanced);
    // Compare the guard against its direct predecessor wherever it can
    // affect routing. Elsewhere retain the historical unsigned control.
    using Control = std::conditional_t<(HpShark::OrbitExecution<P>::MinimumLength <=
                                        HpShark::OrbitExecution<P>::WideThreshold),
                                       UnguardedControl<P>,
                                       UnsignedControl>;
    ASSERT_TRUE(request.Repeats > 0 && request.Repeats % 2 == 0);
    // Warm both paths on an odd chunk and balance order across pairs.
    const auto warm = std::min<uint64_t>(request.Limit, 257);
    const auto shortControl = Measure<P, HpShark::OrbitExecution<P>>(request, 0, out, warm);
    ASSERT_TRUE((Measure<P, Control>(request, 0, out, warm) == shortControl));
    Evidence reference;
    for (unsigned trial = 1; trial <= request.Repeats; ++trial) {
        for (unsigned j = 0; j < 2; ++j) {
            const bool production = (j + trial) % 2 == 0;
            auto sample =
                production ? Measure<P, HpShark::OrbitExecution<P>>(request, trial, out, request.Limit)
                           : Measure<P, Control>(request, trial, out, request.Limit);
            if (trial == 1 && j == 0)
                reference = std::move(sample);
            else
                ASSERT_TRUE(sample == reference);
        }
    }
    if (request.ExpectedPeriod) {
        ASSERT_TRUE(reference.Status == PeriodicityResult::PeriodFound);
        ASSERT_EQ(reference.Completed, request.ExpectedPeriod);
    } else {
        ASSERT_EQ(reference.Completed, request.Limit);
    }
}
} // namespace

void
Run(const Request &request, std::ofstream &out)
{
    if (request.Active <= SharkParams3::GlobalNumUint32)
        Compare<SharkParams3>(request, out);
    else if (request.Active <= SharkParams4::GlobalNumUint32)
        Compare<SharkParams4>(request, out);
    else if (request.Active <= SharkParams5::GlobalNumUint32)
        Compare<SharkParams5>(request, out);
    else if (request.Active <= SharkParams6::GlobalNumUint32)
        Compare<SharkParams6>(request, out);
    else
        Compare<SharkParams7>(request, out);
}
} // namespace ReferencePackingStudy
