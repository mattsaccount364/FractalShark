#include "RefOrbitDevice.h"
#include "RefOrbitPolynomialFit.h"
#include <algorithm>
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace HpShark {
namespace {

struct FitColumn {
    int64_t Real, Imag;
};

// A digit is the sum of two unsigned radix-B residues and one signed
// high part of magnitude at most 2^15. Thus every digit is below 3B
// in absolute value. Ten products of such digits per position fit in
// signed 64 bits, even before cancellation and for a full overlap.
static_assert(10LL * RefOrbitFitDigit::MaximumDigits * 9 < (1LL << (63 - 2 * RefOrbitFitDigit::Bits)));
static_assert(63 - 2 * RefOrbitFitDigit::Bits < RefOrbitFitDigit::Bits);
constexpr int GuardColumns = 2;
constexpr int WarpThreads = 32;
constexpr int OutputsPerWarp = WarpThreads - GuardColumns;
constexpr int MaxFitThreads = RefOrbitFitDigit::Powers *
                              ((RefOrbitFitDigit::MaximumDigits + OutputsPerWarp - 1) / OutputsPerWarp) *
                              WarpThreads;
static_assert(MaxFitThreads <= 1024);
static_assert(sizeof(RefOrbitFitDigit) == sizeof(uint64_t));

// A thread owns both components of one output column. The inputs
// need not have equal widths or aligned low words. Each input is
// addressed only within the interval shared by the two factors.
__device__ inline FitColumn
FitProduct(const RefOrbitFitDigit *left,
           RefOrbitFitGrid x,
           const RefOrbitFitDigit *right,
           RefOrbitFitGrid y,
           int power)
{
    const int column = power - x.Low - y.Low;
    const int first = max(0, column - (y.Count - 1));
    const int end = min(x.Count, column + 1);
    FitColumn value{};
    for (int i = first; i < end; ++i) {
        const auto u = left[i];
        const auto v = right[column - i];
        value.Real += int64_t(u.Real) * v.Real - int64_t(u.Imag) * v.Imag;
        value.Imag += int64_t(u.Real) * v.Imag + int64_t(u.Imag) * v.Real;
    }
    return value;
}

__device__ inline FitColumn
AddColumn(FitColumn x, FitColumn y)
{
    return {x.Real + y.Real, x.Imag + y.Imag};
}

__device__ inline RefOrbitFitGrid
FitGrid(const RefOrbitFitRow &row, int term)
{
    switch (term) {
        case 0:
            return row.Linear;
        case 1:
            return row.Quadratic;
        case 2:
            return row.Cubic;
        default:
            return row.Quartic;
    }
}

// The coefficient of t^(i+1) in (2H+P)P uses only incoming
// coefficients. Products off the diagonal occur exactly twice.
__device__ inline FitColumn
FitUpdate(const RefOrbitFitDigit *base,
          RefOrbitFitGrid baseGrid,
          const RefOrbitFitDigit *values,
          const RefOrbitFitRow &prior,
          int stride,
          int term,
          int power)
{
    auto both = FitProduct(base, baseGrid, values + term * stride, FitGrid(prior, term), power);
    if (term >= 2)
        both = AddColumn(
            both,
            FitProduct(
                values, prior.Linear, values + (term - 1) * stride, FitGrid(prior, term - 1), power));
    auto sum = AddColumn(both, both);
    if (term & 1) {
        const auto *v = values + (term / 2) * stride;
        const auto grid = FitGrid(prior, term / 2);
        sum = AddColumn(sum, FitProduct(v, grid, v, grid, power));
    }
    return sum;
}

// Split each signed column into two nonnegative radix-B digits and
// an arithmetic high part. The carry out of the top is discarded
// modulo B^Count. Centering that digit is unambiguous because the
// host bounded each complete component by B^Count/4. At the low end
// we lose < 1 unit from each of columns -1 and -2. The geometric
// sum of every lower column is < 2^63/(B^2*(B-1)) < 1 unit.
__device__ inline int32_t
FoldFitColumn(int64_t here, int64_t below, int64_t second, bool top)
{
    constexpr auto radix = RefOrbitFitDigit::Radix;
    constexpr auto bits = RefOrbitFitDigit::Bits;
    const int digit =
        (int(here) & (radix - 1)) + (int(below >> bits) & (radix - 1)) + int(second >> (2 * bits));
    return top ? ((digit + radix / 2) & (radix - 1)) - radix / 2 : digit;
}

// One independent piece per block. The two leading lanes repeat
// columns at warp boundaries so a carry only needs two warp shuffles.
// Even lanes past the end of a short final tile participate in both
// shuffles. Empty tiles can exit uniformly for that row.
__global__ void
__launch_bounds__(MaxFitThreads) FitPieces(const RefOrbitFitPiece *pieces,
                                           const RefOrbitFitRow *rows,
                                           const RefOrbitFitDigit *bases,
                                           RefOrbitFitDigit *output,
                                           int stride,
                                           int linearEnd,
                                           int quadraticEnd,
                                           int cubicEnd)
{
    extern __shared__ uint64_t scratch[];
    auto block = cooperative_groups::this_thread_block();
    const auto warp = cooperative_groups::tiled_partition<WarpThreads>(block);
    const int rank = int(block.thread_rank());
    const int tile = rank / WarpThreads;
    const int term = int(tile >= linearEnd) + int(tile >= quadraticEnd) + int(tile >= cubicEnd);
    const int firstTile = term == 0 ? 0 : term == 1 ? linearEnd : term == 2 ? quadraticEnd : cubicEnd;
    const int first = (tile - firstTile) * OutputsPerWarp;
    const int lane = int(warp.thread_rank());
    const int local = first + lane - GuardColumns;
    const auto piece = pieces[blockIdx.x];
    const int slots = RefOrbitFitDigit::Powers * stride;
    auto *digits = reinterpret_cast<RefOrbitFitDigit *>(scratch);
    const int bank = stride + slots;
    if (!rank)
        digits[stride] = {1, 0};
    const RefOrbitFitRow initial{{}, {0, 1}, {}, {}, {}};
    for (uint32_t j = 0; j < piece.Count; ++j) {
        // While a slow warp reads one bank a fast warp can write
        // the next coefficients and prefetch the next H into the
        // other bank. Only one block barrier is needed per row.
        auto *base = digits + (j & 1) * bank;
        const auto *values = base + stride;
        auto *next = digits + ((j + 1) & 1) * bank + stride;
        const auto index = piece.First + j;
        const auto &row = rows[index];
        const auto &prior = j ? rows[index - 1] : initial;
        const auto grid = FitGrid(row, term);
        for (int i = rank; i < row.Base.Count; i += int(block.size()))
            base[i] = bases[index * stride + i];
        block.sync();
        if (first >= grid.Count)
            continue;
        FitColumn here{};
        if (local < grid.Count)
            here = FitUpdate(base, row.Base, values, prior, stride, term, grid.Low + local);
        const auto real1 = warp.shfl_up(here.Real, 1);
        const auto imag1 = warp.shfl_up(here.Imag, 1);
        const auto real2 = warp.shfl_up(here.Real, 2);
        const auto imag2 = warp.shfl_up(here.Imag, 2);
        if (lane >= GuardColumns && local < grid.Count) {
            const bool top = local + 1 == grid.Count;
            const RefOrbitFitDigit digit{FoldFitColumn(here.Real, real1, real2, top),
                                         FoldFitColumn(here.Imag, imag1, imag2, top)};
            if (j + 1 == piece.Count)
                output[blockIdx.x * slots + term * stride + local] = digit;
            else
                next[term * stride + local] = digit;
        }
    }
}

template <class T>
HpShark::CudaDevicePtr<T>
UploadFit(std::span<const T> source)
{
    auto device = RefOrbitArithmetic::AllocateDevice<T>(source.size_bytes(), "cudaMalloc(fit input)");
    RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(device.get(), source.data(), source.size_bytes(), cudaMemcpyHostToDevice),
        "cudaMemcpy(fit input)");
    return device;
}

} // namespace

void
FitRefOrbitPolynomials(int stride,
                       std::span<const RefOrbitFitPiece> pieces,
                       std::span<const RefOrbitFitRow> rows,
                       std::span<const RefOrbitFitDigit> bases,
                       std::span<RefOrbitFitDigit> coefficients)
{
    constexpr int powers = RefOrbitFitDigit::Powers;
    if (stride <= 0 || stride > RefOrbitFitDigit::MaximumDigits || pieces.empty() ||
        pieces.size() > INT32_MAX / (powers * stride) || rows.size() > INT32_MAX / stride ||
        bases.size() != rows.size() * stride || coefficients.size() != pieces.size() * powers * stride)
        throw FractalShark::FractalSharkSeriousException("Invalid polynomial fitting batch");
    for (const auto &piece : pieces)
        if (!piece.Count || piece.First >= rows.size() || piece.Count > rows.size() - piece.First)
            throw FractalShark::FractalSharkSeriousException("Invalid polynomial fitting interval");
    const auto valid = [stride](RefOrbitFitGrid grid) {
        // Adding and subtracting up to three grid offsets stays in int32.
        return grid.Count >= 0 && grid.Count <= stride && grid.Low >= INT32_MIN / 4 &&
               grid.Low <= INT32_MAX / 4;
    };
    // Reserve warps according to the widest *active* grid of each
    // power. High orders normally need fewer digits and sometimes
    // never activate. Their unused capacity costs no worker warps.
    int linear = 1, quadratic = 0, cubic = 0, quartic = 0;
    for (const auto &row : rows) {
        if (!valid(row.Base) || !valid(row.Linear) || !valid(row.Quadratic) || !valid(row.Cubic) ||
            !valid(row.Quartic))
            throw FractalShark::FractalSharkSeriousException("Invalid polynomial fitting grid");
        linear = std::max(linear, row.Linear.Count);
        quadratic = std::max(quadratic, row.Quadratic.Count);
        cubic = std::max(cubic, row.Cubic.Count);
        quartic = std::max(quartic, row.Quartic.Count);
    }
    auto intervals = UploadFit(pieces);
    auto layout = UploadFit(rows);
    auto inputs = UploadFit(bases);
    auto result = RefOrbitArithmetic::AllocateDevice<RefOrbitFitDigit>(coefficients.size_bytes(),
                                                                       "cudaMalloc(fit output)");
    const auto warps = [](int n) { return (n + OutputsPerWarp - 1) / OutputsPerWarp; };
    const int linearEnd = warps(linear);
    const int quadraticEnd = linearEnd + warps(quadratic);
    const int cubicEnd = quadraticEnd + warps(cubic);
    const int threads = (cubicEnd + warps(quartic)) * WarpThreads;
    const auto shared = sizeof(RefOrbitFitDigit) * 2 * (1 + powers) * stride;
    FitPieces<<<static_cast<unsigned>(pieces.size()), threads, shared>>>(intervals.get(),
                                                                         layout.get(),
                                                                         inputs.get(),
                                                                         result.get(),
                                                                         stride,
                                                                         linearEnd,
                                                                         quadraticEnd,
                                                                         cubicEnd);
    RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "FitPieces launch");
    RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(coefficients.data(), result.get(), coefficients.size_bytes(), cudaMemcpyDeviceToHost),
        "cudaMemcpy(fit coefficients)");
}

} // namespace HpShark
