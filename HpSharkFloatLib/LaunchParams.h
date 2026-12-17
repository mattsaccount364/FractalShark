#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>

namespace HpShark {

namespace Columns {
// Session dispatch is host-only. Complete and guarded kernels are separate
// instantiations. Only the complete product participates in automatic routing.
enum class Product { Automatic, Transform, Complete, Guarded };
} // namespace Columns

// A diagnostic session always receives all operands. The production
// consumers can use a smaller readback when their host policy permits it.
enum class ReferenceConsumer { Diagnostic, Render, Newton };
enum class OrbitReadback { Full, PublishedOnly };
enum class OrbitTables { Fresh, Reuse };

struct ClassicOrbitHostPolicy {
    static constexpr auto Readback = OrbitReadback::Full;
    static constexpr auto Tables = OrbitTables::Fresh;
};
struct PublishedOrbitHostPolicy : ClassicOrbitHostPolicy {
    static constexpr auto Readback = OrbitReadback::PublishedOnly;
};
struct ReusingOrbitHostPolicy : ClassicOrbitHostPolicy {
    static constexpr auto Tables = OrbitTables::Reuse;
};
template <class P> struct ReferenceOrbitHostPolicyFor : ClassicOrbitHostPolicy {};

// One owner per sequential refinement. The concrete parameter specialization
// and CUDA resources stay private to HpSharkFloatLib.
struct RefinementWorkspace {
    struct Tables {
        virtual ~Tables() = default;
    };
    std::unique_ptr<Tables> Prepared;
};

// Optional host observations of one Newton endpoint evaluation. Times are disjoint
// steady-clock intervals in nanoseconds. Launch includes the existing device wait.
struct NewtonPassMeasurements {
    uint64_t TablesNs{};
    uint64_t SessionNs{};
    uint64_t LaunchNs{};
    uint64_t ProgressNs{};
    uint64_t PublicationNs{};
    uint64_t Chunks{};
    bool ReusedTables{};
};

struct LaunchParams {
    LaunchParams(int32_t numBlocksIn, int32_t threadsPerBlockIn)
        : NumBlocks{numBlocksIn}, ThreadsPerBlock{threadsPerBlockIn},
          TotalThreads{numBlocksIn * threadsPerBlockIn}
    {
    }

    LaunchParams()
        : NumBlocks{rand() % 128 + 1}, ThreadsPerBlock{32 * (rand() % 8 + 1)},
          TotalThreads{NumBlocks * ThreadsPerBlock}
    {
    }

    int32_t NumBlocks;
    int32_t ThreadsPerBlock;
    int32_t TotalThreads;
    Columns::Product Arithmetic = Columns::Product::Automatic;
    RefinementWorkspace *Refinement = nullptr;
    NewtonPassMeasurements *Measurements = nullptr;

    std::string
    ToString() const
    {
        return std::string("Blocks: ") + std::to_string(NumBlocks) +
               ", ThreadsPerBlock: " + std::to_string(ThreadsPerBlock) +
               ", TotalThreads: " + std::to_string(TotalThreads);
    }
};

} // namespace HpShark
