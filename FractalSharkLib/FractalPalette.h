#pragma once

#include <array>

#include "GPU_Types.h"

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <vector>

namespace FractalShark {

class FractalPalette {
public:
    FractalPalette();

    static constexpr auto PaletteDepths =
        std::array{uint32_t{5}, uint32_t{6}, uint32_t{8}, uint32_t{12}, uint32_t{16}, uint32_t{20}};
    static constexpr size_t DefaultPaletteDepthIndex = 2;
    static constexpr uint32_t DefaultPaletteDepth = PaletteDepths[DefaultPaletteDepthIndex];

    using RandomStops = std::array<Color16, 12>;
    const RandomStops &
    GetRandomStops() const
    {
        return m_RandomStops;
    }
    void SetRandomStops(const RandomStops &stops);
    const std::vector<Color16> &
    GetCustomSource() const
    {
        return m_CustomSource;
    }
    PaletteMapping
    GetMapping() const
    {
        return m_Mapping;
    }
    void
    SetMapping(PaletteMapping mapping)
    {
        m_Mapping = mapping;
    }
    void
    ClearFit()
    {
        m_Mapping.Low = m_Mapping.High = 0;
    }
    void Fit(const struct ItersMemoryContainer &iters, IterTypeFull limit);
    void CreateNewRandomPalette();
    void LoadCustomPalette(const std::filesystem::path &path);

    void UsePaletteType(FractalPaletteType type);
    FractalPaletteType GetPaletteType() const;
    bool HasCustomPalette() const;
    void UsePalette(int depth);
    void UseNextPaletteDepth();
    uint32_t GetPaletteDepth() const;
    uint32_t GetPaletteDepthFromIndex(size_t index) const;
    void SetPaletteAuxDepth(int32_t depth);
    void UseNextPaletteAuxDepth(int32_t inc);

    void ResetPaletteRotation();
    void RotatePalette(int delta, IterTypeFull maxIters);

    IterTypeFull GetPaletteRotation() const;
    int GetPaletteDepthIndex() const;
    int32_t GetAuxDepth() const;

    // Only CPU coloring and file snapshots require a host table for gradients.
    PaletteSource GetSource() const;
    const std::vector<Color16> &GetHostColors() const;
    std::vector<Color16> GetSnapshotColors(IterTypeFull limit) const;
    const Color16 *
    GetCurrentPalInterleaved() const
    {
        return GetHostColors().data();
    }
    uint32_t
    GetCurrentNumColors() const
    {
        return GetSource().Count;
    }
    uint64_t
    GetPaletteGeneration() const
    {
        return m_PaletteGeneration;
    }

    void SetDefaults();

private:
    // The render pool serializes mutations. Readers of a single selection may
    // run in parallel, so protect construction and publish a complete table.
    mutable std::mutex m_CacheMutex;
    mutable std::vector<Color16> m_HostColors;
    mutable FractalPaletteType m_CachedType = FractalPaletteType::Num;
    mutable uint32_t m_CachedDepth = 0;
    mutable uint64_t m_CachedGeneration = 0;
    RandomStops m_RandomStops{};
    std::vector<Color16> m_CustomSource;
    FractalPaletteType m_WhichPalette;
    PaletteMapping m_Mapping{};
    int m_PaletteDepthIndex;
    int m_PaletteAuxDepth;
    uint64_t m_PaletteGeneration = 0;
};

} // namespace FractalShark
