#include "stdafx.h"

#include "Crc64Ecma.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalState.h"

#include <bit>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace FractalShark {

const char *
FeatureFinderHierarchicalCheckpointFor(FeatureFinderBackend choice)
{
    // Keep Auto's existing filename and format. Every forced engine owns
    // its own rollback state, even when Auto happened to use that engine.
    switch (choice) {
        case FeatureFinderBackend::HierarchicalReturnMap:
            return FeatureFinderHierarchicalCheckpointName;
        case FeatureFinderBackend::HierarchicalCpuST:
            return "nr_adaptive_cpu_st_checkpoint.bin";
        case FeatureFinderBackend::HierarchicalCpuMT:
            return "nr_adaptive_cpu_mt_checkpoint.bin";
        case FeatureFinderBackend::HierarchicalGpuDirect:
            return "nr_adaptive_gpu_direct_checkpoint.bin";
        case FeatureFinderBackend::HierarchicalGpuNtt:
            return "nr_adaptive_gpu_ntt_checkpoint.bin";
        default:
            throw FractalSharkSeriousException("Expected a hierarchical Newton engine");
    }
}

namespace {

// Private, x64 MPIR/GMP checkpoint. No raw structs, pointers or padding.
// Version and checksum cover the whole trajectory including the rollback
// point. The history and fit are caches and are never required to resume.
static_assert(GMP_NUMB_BITS == 64 && sizeof(mp_limb_t) == sizeof(uint64_t));
static_assert(std::endian::native == std::endian::little);
constexpr uint64_t Magic = 0x31524e4148534646ULL;
constexpr uint64_t Version = 1;
constexpr int64_t ZeroRadius = std::numeric_limits<int64_t>::min();
constexpr size_t HeaderWords = 15;
constexpr size_t Components = 6 + 2 * 6; // coordinates/radii, current and safe jets
constexpr size_t JetBounds = 2 * 3;
constexpr size_t MaxWords =
    HeaderWords + JetBounds + 1 +
    Components *
        ((FractalLimits::MaxPrecisionBits + FeatureFinderHierarchicalGuardBits + GMP_NUMB_BITS - 1) /
             GMP_NUMB_BITS +
         4); // length, exponent and two spare limbs

void
Encode(std::vector<uint64_t> &words, mpf_srcptr value)
{
    const auto count = std::abs(value->_mp_size);
    words.push_back(static_cast<uint64_t>(value->_mp_size));
    words.push_back(count ? static_cast<uint64_t>(value->_mp_exp) : 0);
    words.insert(words.end(), value->_mp_d, value->_mp_d + count);
}

void
Encode(std::vector<uint64_t> &words, const FeatureFinderJet &jet)
{
    for (const auto *value : {&jet.Z, &jet.D, &jet.Q}) {
        Encode(words, value->Center.Real());
        Encode(words, value->Center.Imag());
        const auto bound = value->Error;
        if (!bound.IsFinite())
            throw FractalSharkSeriousException("Invalid hierarchical Newton checkpoint bound");
        // Widen to a dyadic upper power once. Saving an unchanged,
        // already rounded radius a second time must not double it.
        auto exponent = ZeroRadius;
        if (!bound.IsZero()) {
            exponent = bound.BinaryExponent();
            exponent += ReturnMapErrorBound::Less(ReturnMapErrorBound::PowerOfTwo(exponent), bound);
        }
        words.push_back(static_cast<uint64_t>(exponent));
    }
}

bool
Decode(std::span<const uint64_t> &input, mpf_ptr target)
{
    if (input.size() < 2)
        return false;
    const auto size = std::bit_cast<int64_t>(input[0]);
    const auto exponent = std::bit_cast<int64_t>(input[1]);
    input = input.subspan(2);
    // Validate both signed fields before any absolute value or conversion.
    // All live Z,D,Q exponents must be representable by the observer.
    constexpr auto limit = std::numeric_limits<int32_t>::max() / GMP_NUMB_BITS;
    const int64_t capacity = int64_t(target->_mp_prec) + 1;
    if (size < -capacity || size > capacity || exponent < -limit || exponent > limit ||
        (!size && exponent))
        return false;
    const auto count = static_cast<size_t>(std::abs(size));
    if (count > input.size() || (count && !input[count - 1]))
        return false;
    target->_mp_size = static_cast<decltype(target->_mp_size)>(size);
    target->_mp_exp = static_cast<mp_exp_t>(exponent);
    std::copy_n(input.begin(), count, target->_mp_d);
    input = input.subspan(count);
    return true;
}

bool
Decode(std::span<const uint64_t> &input, FeatureFinderJet &jet)
{
    for (auto *value : {&jet.Z, &jet.D, &jet.Q}) {
        if (!Decode(input, value->Center.Real()) || !Decode(input, value->Center.Imag()) ||
            input.empty())
            return false;
        const auto power = std::bit_cast<int64_t>(input.front());
        input = input.subspan(1);
        value->Error =
            power == ZeroRadius ? ReturnMapErrorBound{} : ReturnMapErrorBound::PowerOfTwo(power);
        if (!value->Error.IsFinite())
            return false;
    }
    return true;
}

} // namespace

void
WriteFeatureFinderHierarchicalState(const FeatureFinderHierarchicalState &state,
                                    FeatureFinderCheckpointSavePolicy policy)
{
    if (policy == FeatureFinderCheckpointSavePolicy::PreserveExisting)
        return;
    const auto &d = state.Data;
    std::vector<uint64_t> words{Magic,
                                Version,
                                d.period,
                                d.coordBits,
                                static_cast<uint64_t>(d.scaleExp2),
                                d.iteration,
                                d.numIterationsAtFind,
                                d.innerIteration,
                                static_cast<uint64_t>(state.Pass),
                                state.Width,
                                state.Goal,
                                state.SafeIndex,
                                state.HasSafe,
                                state.CheckedThrough,
                                GMP_NUMB_BITS};
    for (const auto *v :
         {&d.centerReal, &d.centerImag, &d.seedReal, &d.seedImag, &d.sqrRadius, &d.intrinsicRadius})
        Encode(words, v->backend());
    Encode(words, state.Point);
    Encode(words, state.Safe);
    words.push_back(Crc64Ecma::Update(0, words.data(), words.size() * sizeof(uint64_t)));

    const auto *path = FeatureFinderHierarchicalCheckpointFor(state.Choice);
    auto temporary = std::filesystem::path(path);
    temporary.replace_extension(".tmp");
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char *>(words.data()),
                 static_cast<std::streamsize>(words.size() * sizeof(uint64_t)));
    output.close();
    if (!output)
        throw FractalSharkSeriousException("Could not write hierarchical Newton checkpoint");
    std::filesystem::rename(temporary, path);
}

std::unique_ptr<FeatureFinderHierarchicalState>
LoadFeatureFinderHierarchicalState(FeatureFinderBackend choice)
{
    std::ifstream file(FeatureFinderHierarchicalCheckpointFor(choice), std::ios::binary | std::ios::ate);
    if (!file)
        return {};
    const auto bytes = static_cast<std::streamoff>(file.tellg());
    if (bytes <= 0 || bytes % sizeof(uint64_t) || uint64_t(bytes) / sizeof(uint64_t) > MaxWords)
        return {};
    std::vector<uint64_t> words(static_cast<size_t>(bytes) / sizeof(uint64_t));
    file.seekg(0);
    if (words.size() <= HeaderWords || !file.read(reinterpret_cast<char *>(words.data()), bytes) ||
        words[0] != Magic || words[1] != Version || words[14] != GMP_NUMB_BITS ||
        Crc64Ecma::Update(0, words.data(), (words.size() - 1) * sizeof(uint64_t)) != words.back())
        return {};

    const auto period = words[2], bits = words[3], index = words[7];
    const auto scale = std::bit_cast<int64_t>(words[4]);
    if (!period || !bits || bits > FractalLimits::MaxPrecisionBits || !std::in_range<int>(scale) ||
        words[5] > MaxFeatureFinderHierarchicalCorrections || index > period ||
        words[8] > static_cast<uint64_t>(FeatureFinderHierarchicalPass::Complete) || !words[9] ||
        words[9] >
            RoundToMpirLimbBits(static_cast<uint32_t>(bits) + FeatureFinderHierarchicalGuardBits) ||
        words[9] % GMP_NUMB_BITS || !words[10] || words[10] > bits || words[11] > index ||
        words[12] > 1 || (!words[12] && words[11]) || words[13] > index)
        return {};

    auto state = std::make_unique<FeatureFinderHierarchicalState>(static_cast<uint32_t>(bits), choice);
    auto &d = state->Data;
    d.period = period;
    d.scaleExp2 = static_cast<int>(scale);
    d.iteration = static_cast<uint32_t>(words[5]);
    d.numIterationsAtFind = words[6];
    d.innerIteration = index;
    state->Pass = static_cast<FeatureFinderHierarchicalPass>(words[8]);
    state->Width = static_cast<uint32_t>(words[9]);
    state->Goal = static_cast<uint32_t>(words[10]);
    state->SafeIndex = words[11];
    state->HasSafe = words[12] != 0;
    state->CheckedThrough = words[13];
    const bool complete = state->Pass == FeatureFinderHierarchicalPass::Complete;
    const bool scan = state->Pass == FeatureFinderHierarchicalPass::Validation;
    // A completed divisor check must describe a real, proper boundary.
    // The scan independently verifies that none were skipped on resume.
    const auto checked = state->CheckedThrough;
    if ((complete && index) || (checked && (!scan || checked == period || period % checked)) ||
        (state->Pass >= FeatureFinderHierarchicalPass::Suffix &&
         (state->HasSafe || state->Width != state->Full)))
        return {};
    d.phase = complete ? FeatureFinderCheckpointPhase::Complete
              : scan   ? FeatureFinderCheckpointPhase::Final
                       : FeatureFinderCheckpointPhase::Main;
    d.diag.activePrecisionBits = state->Width;

    std::span<const uint64_t> body{words.data() + HeaderWords, words.size() - HeaderWords - 1};
    for (auto *v :
         {&d.centerReal, &d.centerImag, &d.seedReal, &d.seedImag, &d.sqrRadius, &d.intrinsicRadius})
        if (!Decode(body, v->backend()))
            return {};
    const auto fresh = [](const FeatureFinderJet &point) {
        const auto upper = point.Upper();
        return upper.Z.IsZero() && upper.D.IsZero() && upper.Q.IsZero();
    };
    if (!Decode(body, state->Point) || !Decode(body, state->Safe) || !body.empty() ||
        mpf_sgn(d.sqrRadius.backend()) <= 0 || mpf_sgn(d.intrinsicRadius.backend()) < 0 ||
        (!index && !fresh(state->Point)) || (!state->SafeIndex && !fresh(state->Safe)) ||
        (state->Pass >= FeatureFinderHierarchicalPass::Ordinary &&
         !state->Point.Errors().Weight(0).IsZero()))
        return {};
    return state;
}

bool
FeatureFinderHierarchical::ReadHierarchicalCheckpoint(FeatureFinderCheckpointData &out,
                                                      FeatureFinderBackend choice)
{
    const auto state = LoadFeatureFinderHierarchicalState(choice);
    if (!state)
        return false;
    out = state->Data;
    return true;
}

} // namespace FractalShark
