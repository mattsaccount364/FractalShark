#pragma once

#include <array>

#include "GPU_Types.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace FractalShark {

enum FractalPaletteType : size_t { Basic = 0, Default, Patriotic, Summer, Random, Custom, Num };

class FractalPalette {
public:
    FractalPalette();

    static constexpr auto PaletteDepths =
        std::array{uint32_t{5}, uint32_t{6}, uint32_t{8}, uint32_t{12}, uint32_t{16}, uint32_t{20}};
    static constexpr size_t DefaultPaletteDepthIndex = 2;
    static constexpr uint32_t DefaultPaletteDepth = PaletteDepths[DefaultPaletteDepthIndex];

    void InitializeAllPalettes();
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

    // Data access for GPU upload and drawing
    const Color16 *GetCurrentPalInterleaved() const;
    uint32_t GetCurrentNumColors() const;
    uint64_t GetPaletteGeneration() const;

    // Access palette arrays for PngParallelSave
    const std::vector<Color16> *GetPalInterleaved(size_t whichPalette) const;
    const std::vector<uint32_t> &GetPalIters(size_t whichPalette) const;

    void SetDefaults();

private:
    void PalTransition(size_t WhichPalette, size_t paletteIndex, int length, int r, int g, int b);

    static constexpr size_t NumBitDepths = PaletteDepths.size();

    std::vector<Color16> m_PalInterleaved[FractalPaletteType::Num][NumBitDepths];
    std::vector<uint32_t> m_PalIters[FractalPaletteType::Num];
    FractalPaletteType m_WhichPalette;

    IterTypeFull m_PaletteRotate;
    int m_PaletteDepthIndex;
    int m_PaletteAuxDepth;
    uint64_t m_PaletteGeneration = 0;
    bool m_HasCustomPalette = false;
};

} // namespace FractalShark
