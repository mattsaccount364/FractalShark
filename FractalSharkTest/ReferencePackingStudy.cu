#include "stdafx.h"

#include "HpSharkFloat.h"
#include "KernelInvoke.h"
#include "ReferencePackingStudy.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <memory>
#include <vector>

namespace FractalShark::Tests {

namespace ReferencePackingStudy {
namespace {
// Verify every published sample and every complete chunk endpoint on
// repeated fresh sessions. The operand copies are outside the timed part.
struct Evidence {
    std::vector<int64_t> Samples;
    std::vector<uint32_t> Words;
    uint64_t Completed{};
    HpShark::PeriodicityResult Status{HpShark::PeriodicityResult::Unknown};
    bool operator==(const Evidence &) const = default;
};

template <class P>
Evidence
Measure(const Request &request, unsigned trial, std::ofstream &out, uint64_t limit)
{
    // This column names the eligible digit width. The actual matrix can
    // still require a B16 plan after alignment, so sample the plan below.
    constexpr bool singleBlock = HpShark::NTT::ReferencePacking<P>::MinimumLength <=
                                 HpShark::NTT::ReferencePacking<P>::WideThreshold;
    constexpr auto reportedBits = singleBlock ? 16u : HpShark::NTT::ReferencePacking<P>::DigitBits;
    const HpShark::LaunchParams launch{0, 0};
    Evidence result;
    result.Samples.reserve(4 * limit +
                           6 * (1 + limit / HpShark::HpSharkReferenceResults<P>::MaxOutputIters));
    const auto start = std::chrono::steady_clock::now();
    HpShark::NTT::GpuOrbitSession<P> session(
        launch, request.Radius, request.X, request.Y, request.Active, nullptr);
    auto &state = session.GetResults();
    const auto setup = std::chrono::steady_clock::now() - start;
    std::chrono::steady_clock::duration execution{};
    auto operand = std::make_unique<HpShark::HpSharkFloat<P>>();
    const auto saveOperand = [&](const HpShark::HpSharkFloat<P> *source) {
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
        session.InvokeRenderChunk(count);
        execution += std::chrono::steady_clock::now() - begin;
        ASSERT_TRUE(state.PeriodicityStatus != HpShark::PeriodicityResult::Unknown);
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
        if (result.Status != HpShark::PeriodicityResult::Continue)
            break;
        ASSERT_EQ(state.OutputIterCount, count);

        // Only the last completed matrix step in each chunk is sampled.
        // The terminal period check can stop before planning, so skip it.
        auto &slots = state.Workspace->Iterations;
        const auto *last = (count & 1u) ? &slots.Even : &slots.Odd;
        HpShark::NTT::HpSharkIterationSlot<P> slot{};
        ASSERT_EQ(cudaMemcpy(&slot, last, sizeof(slot), cudaMemcpyDeviceToHost), cudaSuccess);
        ++probes;
        if constexpr (singleBlock) {
            ASSERT_FALSE(slot.Wide.ok);
            if (slot.Plan.Kind ==
                static_cast<uint32_t>(HpShark::NTT::HpSharkReferenceIterationKind::Ntt)) {
                ASSERT_TRUE(slot.Plan.ActiveN > HpShark::NTT::TwoWayMatrix::SingleBlockLimit);
            }
        }
        if (slot.Wide.ok) {
            ASSERT_EQ(static_cast<uint32_t>(slot.Wide.b), HpShark::NTT::ReferencePacking<P>::DigitBits);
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
    static_assert(HpShark::NTT::ReferencePacking<P>::Balanced);
    ASSERT_TRUE(request.Repeats >= 2);
    // Warm an odd chunk, then check all complete results against the first.
    Measure<P>(request, 0, out, std::min<uint64_t>(request.Limit, 257));
    const auto reference = Measure<P>(request, 1, out, request.Limit);
    for (unsigned trial = 2; trial <= request.Repeats; ++trial)
        ASSERT_TRUE(Measure<P>(request, trial, out, request.Limit) == reference);
    if (request.ExpectedPeriod) {
        ASSERT_TRUE(reference.Status == HpShark::PeriodicityResult::PeriodFound);
        ASSERT_EQ(reference.Completed, request.ExpectedPeriod);
    } else {
        ASSERT_EQ(reference.Completed, request.Limit);
    }
}
} // namespace

void
Run(const Request &request, std::ofstream &out)
{
    if (request.Active <= HpShark::SharkParams3::GlobalNumUint32)
        Compare<HpShark::SharkParams3>(request, out);
    else if (request.Active <= HpShark::SharkParams4::GlobalNumUint32)
        Compare<HpShark::SharkParams4>(request, out);
    else if (request.Active <= HpShark::SharkParams5::GlobalNumUint32)
        Compare<HpShark::SharkParams5>(request, out);
    else if (request.Active <= HpShark::SharkParams6::GlobalNumUint32)
        Compare<HpShark::SharkParams6>(request, out);
    else
        Compare<HpShark::SharkParams7>(request, out);
}
} // namespace ReferencePackingStudy

} // namespace FractalShark::Tests
