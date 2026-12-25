#include "GPU_Render.h"

namespace FractalShark {
namespace {
// The signed endpoint difference and step / 2^Depth are exactly representable.
// Every integer between the endpoints is also representable. Rounding the
// fused operation down therefore cannot cross an integer before truncation.
__device__ uint16_t
Channel(int from, int to, float t)
{
    return static_cast<uint16_t>(__fmaf_rd(static_cast<float>(to - from), t, static_cast<float>(from)));
}

template <unsigned Depth>
__global__ void
GenerateTransition(Color16 *output, Color16 from, Color16 to, bool prefix)
{
    constexpr unsigned length = 1u << Depth;
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= length)
        return;
    if (prefix && !index)
        output[0] = from;
    const float t = static_cast<float>(index + 1) * (1.0f / length);
    output[index + prefix] = {
        Channel(from.r, to.r, t), Channel(from.g, to.g, t), Channel(from.b, to.b, t), 0};
}

template <unsigned Depth>
uint32_t
Generate(PaletteSource source, Color16 *destination, cudaStream_t stream)
{
    constexpr unsigned length = 1u << Depth;
    constexpr unsigned threads = length < 256 ? length : 256;
    const unsigned samples = source.Count - source.StartsWhite;
    if (!samples || samples % length)
        return cudaErrorInvalidValue;
    // One launch per transition keeps all inputs scalar and needs no temporary
    // device allocation. The optional white prefix belongs to the first launch.
    for (unsigned i = 0; i < samples / length; ++i) {
        GenerateTransition<Depth><<<length / threads, threads, 0, stream>>>(
            destination + (i ? source.StartsWhite : 0) + i * length,
            source.Colors[i],
            source.Colors[i + 1],
            source.StartsWhite && i == 0);
        const auto result = cudaGetLastError();
        if (result != cudaSuccess)
            return result;
    }
    return cudaSuccess;
}
} // namespace
uint32_t
GeneratePaletteGpu(PaletteSource source, Color16 *destination, cudaStream_t stream)
{
    if (!source.Colors || !source.Count || !destination)
        return cudaErrorInvalidValue;
    switch (source.Depth) {
        case 5:
            return Generate<5>(source, destination, stream);
        case 6:
            return Generate<6>(source, destination, stream);
        case 8:
            return Generate<8>(source, destination, stream);
        case 12:
            return Generate<12>(source, destination, stream);
        case 16:
            return Generate<16>(source, destination, stream);
        case 20:
            return Generate<20>(source, destination, stream);
        default:
            return cudaErrorInvalidValue;
    }
}
} // namespace FractalShark
