#pragma once

#include "HDRFloat.h"

#include "Arithmetic.h"
#include <cstdint>
#include <iosfwd>

namespace FractalShark::Tests {

namespace ReferencePackingStudy {
// The host fixture owns the MPIR coordinates through the synchronous run.
struct Request {
    unsigned View;
    unsigned Active;
    uint64_t Limit;
    unsigned Repeats;
    uint64_t ExpectedPeriod;
    const __mpf_struct *X;
    const __mpf_struct *Y;
    HDRFloat<float> Radius;
};

void Run(const Request &request, std::ofstream &out);
} // namespace ReferencePackingStudy

} // namespace FractalShark::Tests

namespace HpShark::DirectConvolution {
void Run(const FractalShark::Tests::ReferencePackingStudy::Request &request, std::ofstream &out);
void RunFeatureFinderComparison(const FractalShark::Tests::ReferencePackingStudy::Request &request,
                                std::ofstream &out);
} // namespace HpShark::DirectConvolution
