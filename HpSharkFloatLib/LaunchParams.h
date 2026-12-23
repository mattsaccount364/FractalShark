#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>

namespace HpShark {

// Auto dispatches once per session. Both forced engines are explicit user choices.
enum class OrbitProduct { Automatic, Transform, Complete };

namespace DirectConvolution {
// Only rendering has a choice of Direct layouts. Automatic never selects Legacy.
enum class DirectLayout { Automatic, Parallel, Paired, Legacy };
} // namespace DirectConvolution

enum class ReferenceConsumer { Render, Newton };
enum class OrbitTables { Fresh, Reuse };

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
    // Observed after cooperative eligibility is resolved. A repeated
    // Direct width does not imply that an NTT plan was reused.
    OrbitProduct Arithmetic{OrbitProduct::Automatic};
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
    OrbitProduct Arithmetic = OrbitProduct::Automatic;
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
