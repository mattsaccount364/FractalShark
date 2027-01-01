#include "FeatureFinderPolynomialFit.h"
#include "PolynomialFitDevice.cuh"

#include <algorithm>
#include <cooperative_groups.h>

namespace HpShark {
namespace {

// For t^i b^(k-i) there are (i+1)(k-i+1)-2 ordered nonconstant
// decompositions. The maximum through degree seven is eighteen. The linear
// product is doubled and each complex component uses two real products.
// The isolated +b contributes at most one more unit to column zero.
constexpr int MaxRealProducts = 2 * (18 + 2);
static_assert(FeatureFinderFitDigit::MaxDegree == 7);
static_assert(9LL * MaxRealProducts * FeatureFinderFitDigit::MaximumDigits + 1 <
              (1LL << (63 - 2 * FeatureFinderFitDigit::Bits)));
static_assert(9LL * FeatureFinderFitDigit::WideProducts * FeatureFinderFitDigit::WideDigits <
              (1LL << (63 - 2 * FeatureFinderFitDigit::Bits)));
static_assert(63 - 2 * FeatureFinderFitDigit::Bits < FeatureFinderFitDigit::Bits);
constexpr int WarpSize = 32;
constexpr int Guards = 2;
constexpr int Outputs = WarpSize - Guards;
constexpr int MaxWarps = 16;
constexpr int MaxThreads = MaxWarps * WarpSize;

// NVCC normally lowers a variable integer quotient to a reciprocal.
// Round the reciprocal up on the host. For work < terms*tiles the error
// in work/tiles is strictly below 1/tiles, so truncation is exact.
constexpr int TileUnit = 1 << 17;
constexpr int MaxTiles = (FeatureFinderFitDigit::MaximumDigits + Outputs - 1) / Outputs;
static_assert(FeatureFinderFitDigit::MaxTerms * MaxTiles * MaxTiles < TileUnit);
constexpr int WideTiles = (FeatureFinderFitDigit::WideDigits + Outputs - 1) / Outputs;
static_assert(FeatureFinderFitDigit::WideDegree * WideTiles * WideTiles < TileUnit);
// The signed numerator of the reciprocal multiply must fit before division.
static_assert(1LL * FeatureFinderFitDigit::MaxTerms * WideTiles * TileUnit < (1LL << 31));

template <bool EntranceOnly>
__device__ inline int
TermIndex(int k, int i)
{
    return EntranceOnly ? k - 1 : k * (k + 1) / 2 + i - 1;
}

// The two possible initial displacements are t and t+b. No device-side
// triangle or array of coefficients is kept per thread.
template <bool EntranceOnly>
__device__ inline RefOrbitFitGrid
InputGrid(const RefOrbitFitGrid *prior, int k, int term, bool critical)
{
    if (prior)
        return prior[k];
    return {0, term == int(!EntranceOnly) || (critical && term == 0) ? 1 : 0};
}

template <bool EntranceOnly>
__device__ inline FitColumn
UpdateFeatureCoefficient(const FeatureFinderFitDigit *base,
                         RefOrbitFitGrid h,
                         const FeatureFinderFitDigit *values,
                         const RefOrbitFitGrid *prior,
                         bool critical,
                         int stride,
                         int k,
                         int i,
                         int power)
{
    const int term = TermIndex<EntranceOnly>(k, i);
    auto column = FitProduct(
        base, h, values + term * stride, InputGrid<EntranceOnly>(prior, k, term, critical), power);
    column = AddColumn(column, column);
    // Read each symmetric pair only once. All loop limits are warp uniform.
    for (int a = 1; 2 * a <= k; ++a) {
        const int b = k - a;
        const int lo = max(0, i - b);
        const int hi = min(a, a == b ? i / 2 : i);
        for (int j = lo; j <= hi; ++j) {
            const int x = TermIndex<EntranceOnly>(a, j);
            const int y = TermIndex<EntranceOnly>(b, i - j);
            const auto product = FitProduct(values + x * stride,
                                            InputGrid<EntranceOnly>(prior, a, x, critical),
                                            values + y * stride,
                                            InputGrid<EntranceOnly>(prior, b, y, critical),
                                            power);
            column = AddColumn(column, product);
            if (x != y)
                column = AddColumn(column, product);
        }
    }
    if (!EntranceOnly && k == 1 && i == 0 && power == 0)
        ++column.Real;
    return column;
}

// The next Horner row is L * previous plus a pure power of b from R.
// Its constant is implicit. At step s the old constant is the pure
// entrance coefficient of R of degree d-s+1. Both factors are immutable
// until the last warp has finished reading the previous row.
template <bool EntranceOnly>
__device__ inline FitColumn
ComposeFeatureColumn(const FeatureFinderFitDigit *left,
                     const FeatureFinderFitDigit *right,
                     const FeatureFinderFitDigit *prior,
                     const RefOrbitFitGrid *lg,
                     const RefOrbitFitGrid *rg,
                     const RefOrbitFitGrid *pg,
                     int stride,
                     int remaining,
                     int k,
                     int i,
                     int power)
{
    FitColumn column{};
    if constexpr (!EntranceOnly) {
        if (i == 0) {
            const auto grid = rg[remaining + k];
            const int index = power - grid.Low;
            if (index >= 0 && index < grid.Count) {
                const auto digit = right[TermIndex<false>(remaining + k, remaining) * stride + index];
                column = {digit.Real, digit.Imag};
            }
        }
    }
    // For a=k, the only contributing split is (k,i) * (0,0).
    const int c = remaining + 1;
    column = AddColumn(column,
                       FitProduct(left + TermIndex<EntranceOnly>(k, i) * stride,
                                  lg[k],
                                  right + TermIndex<EntranceOnly>(c, c) * stride,
                                  rg[c],
                                  power));
    for (int a = 1; a < k; ++a) {
        const int b = k - a;
        for (int j = max(0, i - b); j <= min(a, i); ++j)
            column = AddColumn(column,
                               FitProduct(left + TermIndex<EntranceOnly>(a, j) * stride,
                                          lg[a],
                                          prior + TermIndex<EntranceOnly>(b, i - j) * stride,
                                          pg[b],
                                          power));
    }
    return column;
}

template <bool EntranceOnly>
__device__ inline void
FeatureTerm(int term, int &k, int &i)
{
    k = term + 1;
    i = k;
    if constexpr (!EntranceOnly) {
        k = 1;
        i = term;
        while (i > k) {
            i -= k + 1;
            ++k;
        }
    }
}

template <class Warp>
__device__ inline void
WriteFeatureColumn(const Warp &warp, FitColumn here, int local, int count, FeatureFinderFitDigit *dest)
{
    const auto real1 = warp.shfl_up(here.Real, 1);
    const auto imag1 = warp.shfl_up(here.Imag, 1);
    const auto real2 = warp.shfl_up(here.Real, 2);
    const auto imag2 = warp.shfl_up(here.Imag, 2);
    if (int(warp.thread_rank()) >= Guards && local < count) {
        const bool top = local + 1 == count;
        dest[local] = {FoldFitColumn<FeatureFinderFitDigit>(here.Real, real1, real2, top),
                       FoldFitColumn<FeatureFinderFitDigit>(here.Imag, imag1, imag2, top)};
    }
}

// Each block owns one piece at a time. Wide bivariate triangles may need more
// tiles than there are warps in a block and more space than shared RAM.
// Use the same barriers with disjoint global banks in that case. A row
// is read-only until the next barrier. Every tile repeats two columns,
// avoiding a second barrier for carries and all grid-wide synchronization.
template <bool EntranceOnly>
__global__ void
__launch_bounds__(MaxThreads) FitFeaturePieces(const RefOrbitFitPiece *pieces,
                                               const RefOrbitFitGrid *grids,
                                               const FeatureFinderFitDigit *bases,
                                               FeatureFinderFitDigit *spill,
                                               FeatureFinderFitDigit *output,
                                               int degree,
                                               int terms,
                                               int tiles,
                                               int tileReciprocal,
                                               int stride,
                                               bool critical,
                                               unsigned pieceCount,
                                               const FeatureFinderFitJoin *joins,
                                               const RefOrbitFitPiece *rounds,
                                               unsigned roundCount)
{
    extern __shared__ uint64_t scratch[];
    auto block = cooperative_groups::this_thread_block();
    const auto warp = cooperative_groups::tiled_partition<WarpSize>(block);
    const int rank = int(block.thread_rank());
    const int lane = int(warp.thread_rank());
    const int slots = terms * stride;
    const int bank = slots + stride;
    auto *digits = spill ? spill + size_t(blockIdx.x) * 2 * bank
                         : reinterpret_cast<FeatureFinderFitDigit *>(scratch);
    for (unsigned which = blockIdx.x; which < pieceCount; which += gridDim.x) {
        if (which >= gridDim.x)
            block.sync();
        const auto piece = pieces[which];
        if (rank == 0) {
            digits[stride] = {1, 0};
            if constexpr (!EntranceOnly)
                digits[2 * stride] = {1, 0};
        }
        for (uint32_t j = 0; j < piece.Count; ++j) {
            auto *base = digits + (j & 1) * bank;
            const auto *values = base + stride;
            auto *next =
                j + 1 == piece.Count ? output + which * slots : digits + ((j + 1) & 1) * bank + stride;
            const uint32_t row = piece.First + j;
            const auto *current = grids + row * (degree + 1);
            const auto *prior = j ? current - (degree + 1) : nullptr;
            for (int i = rank; i < current->Count; i += int(block.size()))
                base[i] = bases[row * stride + i];
            block.sync();
            for (int work = rank / WarpSize; work < terms * tiles;
                 work += int(block.size()) / WarpSize) {
                const int term = (work * tileReciprocal) / TileUnit;
                const int first = (work - term * tiles) * Outputs;
                int k, i;
                FeatureTerm<EntranceOnly>(term, k, i);
                const auto grid = current[k];
                if (first >= grid.Count)
                    continue;
                const int local = first + lane - Guards;
                FitColumn here{};
                if (local < grid.Count)
                    here = UpdateFeatureCoefficient<EntranceOnly>(base,
                                                                  *current,
                                                                  values,
                                                                  prior,
                                                                  critical && row == 0,
                                                                  stride,
                                                                  k,
                                                                  i,
                                                                  grid.Low + local);
                WriteFeatureColumn(warp, here, local, grid.Count, next + term * stride);
            }
        }
    }
    if (!roundCount)
        return;
    // Every block, including lanes with no surviving pair, reaches each
    // grid barrier. A round writes only to its disjoint left children.
    // Each subsequent parent sees both finished children, in orbit order.
    const auto gridGroup = cooperative_groups::this_grid();
    for (unsigned level = 0; level < roundCount; ++level) {
        gridGroup.sync();
        const auto range = rounds[level];
        for (unsigned job = blockIdx.x; job < range.Count; job += gridDim.x) {
            const auto pair = joins[range.First + job];
            auto *left = output + pair.Left * slots;
            const auto *right = output + pair.Right * slots;
            const auto *lg = grids + pair.LeftGrid * (degree + 1);
            const auto *rg = grids + pair.RightGrid * (degree + 1);
            const auto *layout = grids + pair.FirstStage * (degree + 1);
            for (int step = 1; step <= degree; ++step) {
                const auto *prior = digits + ((step - 1) & 1) * bank;
                auto *next = digits + (step & 1) * bank;
                const auto *current = layout + (step - 1) * (degree + 1);
                // At the first stage only the implicit constant is read.
                const auto *pg = step == 1 ? nullptr : current - (degree + 1);
                const int active = EntranceOnly ? step : step * (step + 3) / 2;
                for (int work = rank / WarpSize; work < active * tiles;
                     work += int(block.size()) / WarpSize) {
                    const int term = (work * tileReciprocal) / TileUnit;
                    const int first = (work - term * tiles) * Outputs;
                    int k, i;
                    FeatureTerm<EntranceOnly>(term, k, i);
                    const auto grid = current[k];
                    if (first >= grid.Count)
                        continue;
                    const int local = first + lane - Guards;
                    FitColumn here{};
                    if (local < grid.Count)
                        here = ComposeFeatureColumn<EntranceOnly>(left,
                                                                  right,
                                                                  prior,
                                                                  lg,
                                                                  rg,
                                                                  pg,
                                                                  stride,
                                                                  degree - step,
                                                                  k,
                                                                  i,
                                                                  grid.Low + local);
                    WriteFeatureColumn(warp, here, local, grid.Count, next + term * stride);
                }
                block.sync();
            }
            // Keep L available throughout Horner evaluation. Only live
            // slots are copied, so a zero-width coefficient reads nothing.
            const auto *complete = digits + (degree & 1) * bank;
            const auto *resultGrid = layout + (degree - 1) * (degree + 1);
            for (int term = 0; term < terms; ++term) {
                int k, i;
                FeatureTerm<EntranceOnly>(term, k, i);
                for (int j = rank; j < resultGrid[k].Count; j += int(block.size()))
                    left[term * stride + j] = complete[term * stride + j];
            }
            // Another pair on the same resident block reuses both banks.
            if (job + gridDim.x < range.Count)
                block.sync();
        }
    }
}

} // namespace

bool
FitFeatureFinderPolynomials(int stride,
                            int degree,
                            bool entranceOnly,
                            bool critical,
                            std::span<const RefOrbitFitPiece> pieces,
                            std::span<const RefOrbitFitGrid> grids,
                            std::span<const FeatureFinderFitDigit> bases,
                            std::span<const FeatureFinderFitJoin> joins,
                            std::span<const RefOrbitFitPiece> rounds,
                            std::span<FeatureFinderFitDigit> coefficients)
{
    const int limit = entranceOnly && degree <= FeatureFinderFitDigit::WideDegree
                          ? FeatureFinderFitDigit::WideDigits
                          : FeatureFinderFitDigit::MaximumDigits;
    if (stride <= 0 || stride > limit || degree <= 0 || degree > FeatureFinderFitDigit::MaxDegree ||
        pieces.empty())
        throw FractalShark::FractalSharkSeriousException("Invalid derivative fitting dimensions");
    const int terms = entranceOnly ? degree : degree * (degree + 3) / 2;
    const size_t rows = bases.size() / stride;
    if (grids.size() > INT32_MAX || bases.size() > INT32_MAX || coefficients.size() > INT32_MAX ||
        grids.size() < rows * (degree + 1) || bases.size() != rows * stride ||
        coefficients.size() != pieces.size() * terms * stride)
        throw FractalShark::FractalSharkSeriousException("Inconsistent derivative fitting batch");
    for (const auto &piece : pieces)
        if (!piece.Count || piece.First >= rows || piece.Count > rows - piece.First)
            throw FractalShark::FractalSharkSeriousException("Invalid derivative fitting interval");
    for (const auto &grid : grids)
        if (grid.Count < 0 || grid.Count > stride || grid.Low < INT32_MIN / 4 ||
            grid.Low > INT32_MAX / 4)
            throw FractalShark::FractalSharkSeriousException("Invalid derivative coefficient grid");

    // This is an internal plan. Still check all device offsets before
    // launch and reject overlapping or out-of-order pairs in any round.
    size_t consumed = 0;
    size_t plannedRows = rows;
    for (auto round : rounds) {
        if (round.First != consumed || !round.Count || round.Count > joins.size() - consumed)
            throw FractalShark::FractalSharkSeriousException("Invalid Newton merge round");
        size_t firstFree = 0;
        for (unsigned j = 0; j < round.Count; ++j) {
            const auto &pair = joins[consumed++];
            if (pair.Left < firstFree || pair.Left >= pair.Right || pair.Right >= pieces.size() ||
                pair.LeftGrid >= plannedRows || pair.RightGrid >= plannedRows ||
                pair.FirstStage != plannedRows)
                throw FractalShark::FractalSharkSeriousException("Invalid Newton merge pair");
            firstFree = pair.Right + 1;
            plannedRows += degree;
        }
    }
    if (consumed != joins.size() || plannedRows * (degree + 1) != grids.size())
        throw FractalShark::FractalSharkSeriousException("Inconsistent Newton merge grids");

    auto intervals = UploadFit(pieces);
    auto layout = UploadFit(grids);
    auto inputs = UploadFit(bases);
    auto result = RefOrbitArithmetic::AllocateDevice<FeatureFinderFitDigit>(
        coefficients.size_bytes(), "cudaMalloc(derivative coefficients)");
    const int tiles = (stride + Outputs - 1) / Outputs;
    const int threads = std::min(MaxWarps, terms * tiles) * WarpSize;
    const size_t bytes = sizeof(FeatureFinderFitDigit) * 2 * (terms + 1) * stride;
    constexpr size_t portableShared = 48 * 1024;
    const size_t shared = bytes <= portableShared ? bytes : 0;
    const auto launch = [&]<bool EntranceOnly>() {
        auto *kernel = FitFeaturePieces<EntranceOnly>;
        const auto count = static_cast<unsigned>(pieces.size());
        int device{}, allowed{}, sms{}, active{};
        if (!rounds.empty()) {
            RefOrbitArithmetic::CheckCuda(cudaGetDevice(&device), "cudaGetDevice(Newton fit)");
            RefOrbitArithmetic::CheckCuda(
                cudaDeviceGetAttribute(&allowed, cudaDevAttrCooperativeLaunch, device),
                "cudaDeviceGetAttribute(cooperative Newton fit)");
        }
        if (allowed) {
            RefOrbitArithmetic::CheckCuda(
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
                "cudaDeviceGetAttribute(Newton fit processors)");
            RefOrbitArithmetic::CheckCuda(
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, shared),
                "cudaOccupancyMaxActiveBlocksPerMultiprocessor(Newton fit)");
        }

        // Never launch more cooperating blocks than can be resident. This
        // also bounds the number of wide working banks in global memory.
        const auto resident = static_cast<unsigned>(sms * active);
        const auto blocks = resident ? std::min(count, resident) : count;
        HpShark::CudaDevicePtr<FeatureFinderFitDigit> spill{};
        if (!shared)
            spill = RefOrbitArithmetic::AllocateDevice<FeatureFinderFitDigit>(
                blocks * bytes, "cudaMalloc(derivative fit banks)");
        HpShark::CudaDevicePtr<FeatureFinderFitJoin> pairs{};
        HpShark::CudaDevicePtr<RefOrbitFitPiece> levels{};
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(blocks);
        config.blockDim = dim3(threads);
        config.dynamicSmemBytes = shared;
        cudaLaunchAttribute cooperative{};
        if (resident) {
            pairs = UploadFit(joins);
            levels = UploadFit(rounds);
            cooperative.id = cudaLaunchAttributeCooperative;
            cooperative.val.cooperative = 1;
            config.attrs = &cooperative;
            config.numAttrs = 1;
        }
        RefOrbitArithmetic::CheckCuda(
            cudaLaunchKernelEx(&config,
                               kernel,
                               intervals.get(),
                               layout.get(),
                               inputs.get(),
                               spill.get(),
                               result.get(),
                               degree,
                               terms,
                               tiles,
                               (TileUnit + tiles - 1) / tiles,
                               stride,
                               critical,
                               count,
                               pairs.get(),
                               levels.get(),
                               resident ? static_cast<unsigned>(rounds.size()) : 0u),
            "FitFeaturePieces launch");
        RefOrbitArithmetic::CheckCuda(cudaGetLastError(), "FitFeaturePieces status");
        RefOrbitArithmetic::CheckCuda(
            cudaMemcpy(
                coefficients.data(), result.get(), coefficients.size_bytes(), cudaMemcpyDeviceToHost),
            "cudaMemcpy(derivative coefficients)");
        return resident != 0;
    };
    return entranceOnly ? launch.template operator()<true>() : launch.template operator()<false>();
}

} // namespace HpShark
