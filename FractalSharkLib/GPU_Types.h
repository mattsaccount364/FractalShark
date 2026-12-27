#pragma once
#include "PaletteGeneration.h"
#include <memory>

#include "PerturbationResultsHelpers.h"
#include "RenderAlgorithm.h"
#include "dblflt.h"

namespace FractalShark {

template <typename IterType, class T, class SubType, PerturbExtras PExtras> class LAReference;

struct Color32 {
    uint32_t r, g, b;
};

} // namespace FractalShark

namespace FractalShark {
enum class ColoringMode { PaletteLookup, BasicGrayscale };
}

namespace FractalShark {

struct AntialiasedColors {
#ifdef __CUDACC__
    Color16 *__restrict__ aa_colors;
#else
    Color16 *aa_colors;
#endif
};

#ifndef __CUDACC__
using cudaStream_t = void *;
#endif

enum class RendererIndex { Renderer0, Renderer1, Renderer2, Renderer3, Count };

static constexpr size_t NumRenderers = static_cast<size_t>(RendererIndex::Count);

struct ReductionResults {
    ReductionResults() : Min{}, Max{}, Sum{} {}

    uint64_t Min;
    uint64_t Max;
    uint64_t Sum;
};

struct Palette {
    Palette()
        : local_pal(nullptr), local_palIters(0), palette_aux_depth(0),
          cached_hostPalInterleaved(nullptr), cached_paletteGeneration(0)
    {
    }

    Palette(Color16 *localPal,
            uint32_t localPalIters,
            uint32_t paletteAuxDepth,
            const Color16 *cachedHostPalInterleaved)
        : local_pal(localPal), local_palIters(localPalIters), palette_aux_depth(paletteAuxDepth),
          cached_hostPalInterleaved(cachedHostPalInterleaved), cached_paletteGeneration(0)
    {
    }

    Color16 *local_pal;
    uint32_t local_palIters;
    uint32_t palette_aux_depth;

    const Color16 *cached_hostPalInterleaved;
    uint64_t cached_paletteGeneration;
    PaletteMapping Mapping{};
    uint64_t m_MaxPossibleIterations{};
};

} // namespace FractalShark

#include "GPU_ReferenceIter.h"

namespace FractalShark {

template <typename IterType, class T, PerturbExtras PExtras> class GPUPerturbResults {
public:
    GPUPerturbResults(IterType compressed_size,
                      IterType uncompressed_size,
                      T OrbitXLow,
                      T OrbitYLow,
                      const GPUReferenceIter<T, PExtras> *in_orb,
                      IterType PeriodMaybeZero)
        : FullOrbit(in_orb), OrbitSize(compressed_size), UncompressedSize(uncompressed_size),
          PeriodMaybeZero(PeriodMaybeZero), OrbitXLow(OrbitXLow), OrbitYLow(OrbitYLow)
    {

        // char(*__kaboom1)[sizeof(GPUReferenceIter<float>)] = 1;
        // char(*__kaboom2)[sizeof(GPUReferenceIter<double>)] = 1;
        // char(*__kaboom3)[sizeof(GPUReferenceIter<MattDblflt>)] = 1;

        if constexpr (PExtras == PerturbExtras::Disable) {
            static_assert(sizeof(GPUReferenceIter<float, PExtras>) == 8, "Float");
            static_assert(sizeof(GPUReferenceIter<double, PExtras>) == 16, "Double");
            static_assert(sizeof(GPUReferenceIter<MattDblflt, PExtras>) == 16, "MattDblflt");
        } else if constexpr (PExtras == PerturbExtras::Bad) {
            static_assert(sizeof(GPUReferenceIter<float, PExtras>) == 16, "Float");
            static_assert(sizeof(GPUReferenceIter<double, PExtras>) == 24, "Double");
            static_assert(sizeof(GPUReferenceIter<MattDblflt, PExtras>) == 24, "MattDblflt");
        } else {
            static_assert(sizeof(GPUReferenceIter<float, PExtras>) == 16, "Float");
            static_assert(sizeof(GPUReferenceIter<double, PExtras>) == 24, "Double");
            static_assert(sizeof(GPUReferenceIter<MattDblflt, PExtras>) == 24, "MattDblflt");
        }

        // static_assert(sizeof(GPUReferenceIter<HDRFloat<MattDblflt>>) == 12 * 4, "MattDblflt");
        static_assert(sizeof(MattDblflt) == 8, "MattDblflt type");

        // TODO use a template, remove "bad" completely when it's not used.
        // TODO - better though, remove this class and copy from original results
        // to GPUPerturbSingleResults directly
    }

    ~GPUPerturbResults() = default;

    const GPUReferenceIter<T, PExtras> *
    GetFullOrbit() const
    {
        return FullOrbit;
    }

    IterType
    GetCompressedSize() const
    {
        return OrbitSize;
    }

    IterType
    GetUncompressedSize() const
    {
        return UncompressedSize;
    }

    IterType
    GetPeriodMaybeZero() const
    {
        return PeriodMaybeZero;
    }

    T
    GetOrbitXLow() const
    {
        return OrbitXLow;
    }

    T
    GetOrbitYLow() const
    {
        return OrbitYLow;
    }

private:
    // May be compressed
    const GPUReferenceIter<T, PExtras> *FullOrbit;

    // May be either compressed or uncompressed count
    IterType OrbitSize;

    IterType UncompressedSize;

    // Actual period
    IterType PeriodMaybeZero;

    T OrbitXLow;
    T OrbitYLow;
};

template <typename IterType, typename Type, PerturbExtras PExtras> class GPUPerturbSingleResults;

template <typename IterType, class T, class SubType> class GPU_LAReference;

namespace OrbitStorage::Blocks {
class Upload;
}

struct PerturbResultsCollection {
private:
    // The CUDA translation unit owns the complete types and their stream-bound destructors.
    struct InternalResults;
    std::unique_ptr<InternalResults> m_Results1;
    std::unique_ptr<InternalResults> m_Results2;

public:
    PerturbResultsCollection();
    ~PerturbResultsCollection();

    template <typename IterType, typename Type, PerturbExtras PExtras>
    void SetPtr1(size_t GenerationNumber,
                 std::unique_ptr<GPUPerturbSingleResults<IterType, Type, PExtras>> ptr);

    template <typename IterType, typename Type, PerturbExtras PExtras>
    void SetPtr2(size_t GenerationNumber,
                 std::unique_ptr<GPUPerturbSingleResults<IterType, Type, PExtras>> ptr);

    template <typename IterType, typename Type, typename SubType>
    void SetLaReference1(size_t LaGenerationNumber,
                         std::unique_ptr<GPU_LAReference<IterType, Type, SubType>> LaReference);

    template <typename IterType, typename Type, PerturbExtras PExtras>
    GPUPerturbSingleResults<IterType, Type, PExtras> *GetPtr1();

    template <typename IterType, typename Type, PerturbExtras PExtras>
    GPUPerturbSingleResults<IterType, Type, PExtras> *GetPtr2();

    void SetOrbitBlocks(size_t generation, std::unique_ptr<OrbitStorage::Blocks::Upload> orbit);
    const OrbitStorage::Blocks::Upload *GetBlocks() const;
    size_t GetHostGenerationNumber1() const;
    size_t GetHostGenerationNumber2() const;
    size_t GetHostLaGenerationNumber1() const;
    size_t GetHostLaGenerationNumber2() const;

    template <typename IterType, typename Type, typename SubType>
    GPU_LAReference<IterType, Type, SubType> *GetLaReference1();

    template <typename IterType, typename Type, typename SubType>
    GPU_LAReference<IterType, Type, SubType> *GetLaReference2();

    void DeleteAll();
};

} // namespace FractalShark
