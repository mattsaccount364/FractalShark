#pragma once

#include "RefOrbitPrecision.h"
#include "TaskWorkers.h"

#include <cstdint>
#include <memory>

namespace FractalShark::ReturnMap {

// A very small input makes the next perturbation quadratic in its size.
// These are work filters only. Neither a small return nor its index proves a period.
inline constexpr uint64_t MinimumBlock = 32;
inline constexpr int MinimumDepth = 53;
inline constexpr size_t TemplateByteLimit = 64 * 1024 * 1024;

bool IsNearReturn(mpf_srcptr x, mpf_srcptr y);
RefOrbitErrorBound Magnitude(mpf_srcptr x, mpf_srcptr y);

// The caller owns the direct ST pair and the projected template. The engine
// borrows the pair until Finish, leaving it at the last genuine checkpoint
// while the caller publishes any number of certified short blocks.
class Reference {
public:
    // Restart terminates a speculative attempt. No coordinate belongs to that
    // event and the consumer must discard the entire unpublished prefix.
    enum class Source { Direct, Record, Repeat, Endpoint, Cancelled, Restart };
    struct Sample {
        Source From;
        size_t Offset;
        mpf_srcptr X;
        mpf_srcptr Y;
    };

    Reference(mpf_srcptr cx,
              mpf_srcptr cy,
              mpf_ptr x,
              mpf_ptr y,
              uint64_t limit,
              size_t maxBlock,
              RefOrbitSampleFormat format,
              Platform::TaskWorkers *workers);
    ~Reference();
    Reference(const Reference &) = delete;
    Reference &operator=(const Reference &) = delete;

    // One-based, consecutive critical orbit samples starting with c.
    Sample Next(uint64_t index);
    RefOrbitReturnMapStats Finish();

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark::ReturnMap
