#pragma once

#include <array>
#include <string_view>

namespace FractalShark::Tests {

namespace RenderTests {
struct GoldenChecksum {
    const char *CaseId;
    const char *Crc;
};

// Shared Windows Release baseline: CRC-64 of decoded RGBA16 PNG bytes or canonical reference text.
inline constexpr std::array<GoldenChecksum, 2599> GoldenChecksums{{
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits32_Store0_Ref2_AA2_Step1_Comp20_LA0_Threads1_Load0",
     "479379cedd831754"},
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits32_Store0_Ref2_AA3_Step1_Comp20_LA0_Threads1_Load0",
     "81e0ae419df2eb5e"},
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits32_Store0_Ref2_AA4_Step1_Comp20_LA0_Threads1_Load0",
     "e35853603b430b45"},
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits64_Store0_Ref2_AA2_Step1_Comp20_LA0_Threads1_Load0",
     "479379cedd831754"},
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits64_Store0_Ref2_AA3_Step1_Comp20_LA0_Threads1_Load0",
     "81e0ae419df2eb5e"},
    {"RenderGolden_Antialiasing_Gpu1x32_View0_Bits64_Store0_Ref2_AA4_Step1_Comp20_LA0_Threads1_Load0",
     "e35853603b430b45"},
    {"RenderGolden_AutoSelection_AutoSelect_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_AutoSelection_AutoSelect_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_AutoSelection_AutoSelect_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_AutoSelection_AutoSelect_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_AutoSelection_AutoSelect_View1_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "e5254e437538598b"},
    {"RenderGolden_AutoSelection_AutoSelect_View1_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "bbb55a80347d6095"},
    {"RenderGolden_AutoSelection_AutoSelect_View1_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "e5254e437538598b"},
    {"RenderGolden_AutoSelection_AutoSelect_View1_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "bbb55a80347d6095"},
    {"RenderGolden_AutoSelection_AutoSelect_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_AutoSelection_AutoSelect_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "e38965a5f68c2c28"},
    {"RenderGolden_AutoSelection_AutoSelect_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_AutoSelection_AutoSelect_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "e38965a5f68c2c28"},
    {"RenderGolden_AutoSelection_AutoSelect_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "17471ab59b9f2bc9"},
    {"RenderGolden_AutoSelection_AutoSelect_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "bd323eb296428466"},
    {"RenderGolden_AutoSelection_AutoSelect_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "17471ab59b9f2bc9"},
    {"RenderGolden_AutoSelection_AutoSelect_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0_AutoGpu",
     "bd323eb296428466"},
    {"RenderGolden_Basic_AutoSelect_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_AutoSelect_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_AutoSelect_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_AutoSelect_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_AutoSelect_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "INCOMPLETE"},
    {"RenderGolden_Basic_AutoSelect_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "INCOMPLETE"},
    {"RenderGolden_Basic_AutoSelect_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "INCOMPLETE"},
    {"RenderGolden_Basic_AutoSelect_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "INCOMPLETE"},
    {"RenderGolden_Basic_AutoSelect_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "e38965a5f68c2c28"},
    {"RenderGolden_Basic_AutoSelect_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "e38965a5f68c2c28"},
    {"RenderGolden_Basic_AutoSelect_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "e38965a5f68c2c28"},
    {"RenderGolden_Basic_AutoSelect_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "AutoGpu",
     "e38965a5f68c2c28"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAHDR_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAHDR_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAHDR_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAHDR_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c035f9711a8b40cb"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c035f9711a8b40cb"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c035f9711a8b40cb"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c035f9711a8b40cb"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9967c837782ec759"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9967c837782ec759"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9967c837782ec759"},
    {"RenderGolden_Basic_Cpu32PerturbedBLAV2HDR_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9967c837782ec759"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAHDR_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAHDR_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAHDR_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAHDR_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_Basic_Cpu64PerturbedBLA_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLA_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLA_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLA_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7ac616d58f727c7a"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7ac616d58f727c7a"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7ac616d58f727c7a"},
    {"RenderGolden_Basic_Cpu64PerturbedBLAV2HDR_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7ac616d58f727c7a"},
    {"RenderGolden_Basic_Cpu64_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_Cpu64_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_CpuHDR32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_CpuHDR32_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_CpuHDR32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_CpuHDR32_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_CpuHDR64_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_CpuHDR64_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_CpuHDR64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_CpuHDR64_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_CpuHigh_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "884150a4c0ddc619"},
    {"RenderGolden_Basic_CpuHigh_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "884150a4c0ddc619"},
    {"RenderGolden_Basic_CpuHigh_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "884150a4c0ddc619"},
    {"RenderGolden_Basic_CpuHigh_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "884150a4c0ddc619"},
    {"RenderGolden_Basic_Gpu1x32Custom_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_Gpu1x32Custom_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_Gpu1x32Custom_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_Gpu1x32Custom_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "57820dd8dc0a28e7"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "57820dd8dc0a28e7"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "57820dd8dc0a28e7"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "57820dd8dc0a28e7"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "b5a7786962cd497d"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "b5a7786962cd497d"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "b5a7786962cd497d"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "b5a7786962cd497d"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "3813422f7ce746b6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "3813422f7ce746b6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "3813422f7ce746b6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "3813422f7ce746b6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2LAO_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "cdbb8a5635f8ebef"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "cdbb8a5635f8ebef"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "cdbb8a5635f8ebef"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2PO_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "cdbb8a5635f8ebef"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "89d2eee3550b87ec"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "89d2eee3550b87ec"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "89d2eee3550b87ec"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv2_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "89d2eee3550b87ec"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "d26b7012a62609e6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "d26b7012a62609e6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "d26b7012a62609e6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "d26b7012a62609e6"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "9f7b90018bc3a135"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "9f7b90018bc3a135"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "9f7b90018bc3a135"},
    {"RenderGolden_Basic_Gpu1x32PerturbedScaled_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "9f7b90018bc3a135"},
    {"RenderGolden_Basic_Gpu1x32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_Gpu1x32_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_Gpu1x32_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Basic_Gpu1x64Custom_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b15d1aa27f8ef123"},
    {"RenderGolden_Basic_Gpu1x64Custom_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b15d1aa27f8ef123"},
    {"RenderGolden_Basic_Gpu1x64Custom_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b15d1aa27f8ef123"},
    {"RenderGolden_Basic_Gpu1x64Custom_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b15d1aa27f8ef123"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1bd52049deb5b3ee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1bd52049deb5b3ee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1bd52049deb5b3ee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedBLA_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1bd52049deb5b3ee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "aaa64f66346466c5"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "aaa64f66346466c5"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "aaa64f66346466c5"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "aaa64f66346466c5"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "80ca1c6c6e0a0886"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "80ca1c6c6e0a0886"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "80ca1c6c6e0a0886"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "80ca1c6c6e0a0886"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "5889bcf28148f6d3"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "5889bcf28148f6d3"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "5889bcf28148f6d3"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "5889bcf28148f6d3"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9a6a74feaeeedfeb"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9a6a74feaeeedfeb"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9a6a74feaeeedfeb"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2LAO_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "9a6a74feaeeedfeb"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "16ca96b30e8dbb0c"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "16ca96b30e8dbb0c"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "16ca96b30e8dbb0c"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2PO_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "16ca96b30e8dbb0c"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "eeb4b79bcee11fad"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "eeb4b79bcee11fad"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "eeb4b79bcee11fad"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "eeb4b79bcee11fad"},
    {"RenderGolden_Basic_Gpu1x64_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "93a693dd26960f62"},
    {"RenderGolden_Basic_Gpu1x64_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "93a693dd26960f62"},
    {"RenderGolden_Basic_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "93a693dd26960f62"},
    {"RenderGolden_Basic_Gpu1x64_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "93a693dd26960f62"},
    {"RenderGolden_Basic_Gpu2x32Custom_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_Gpu2x32Custom_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_Gpu2x32Custom_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_Gpu2x32Custom_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "467e196cf7246532"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "467e196cf7246532"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "467e196cf7246532"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "467e196cf7246532"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "71d36e1e59945a90"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "71d36e1e59945a90"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "71d36e1e59945a90"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "71d36e1e59945a90"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "08777b4058bf7182"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "08777b4058bf7182"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "08777b4058bf7182"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "08777b4058bf7182"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2LAO_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "9af09b1c8da12e1f"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "3de9590daad8e528"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "3de9590daad8e528"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "3de9590daad8e528"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2PO_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0_Iters50000",
     "3de9590daad8e528"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "c01f3638f42e80b2"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "c01f3638f42e80b2"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "c01f3638f42e80b2"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv2_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "c01f3638f42e80b2"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "8d816797a30c844b"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "8d816797a30c844b"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "8d816797a30c844b"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "8d816797a30c844b"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3f4f0c060983667f"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3f4f0c060983667f"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3f4f0c060983667f"},
    {"RenderGolden_Basic_Gpu2x32PerturbedScaled_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3f4f0c060983667f"},
    {"RenderGolden_Basic_Gpu2x32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "22bf7726ec0f93ad"},
    {"RenderGolden_Basic_Gpu2x32_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "22bf7726ec0f93ad"},
    {"RenderGolden_Basic_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "22bf7726ec0f93ad"},
    {"RenderGolden_Basic_Gpu2x32_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "22bf7726ec0f93ad"},
    {"RenderGolden_Basic_Gpu2x64_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f6eeed57e0e631db"},
    {"RenderGolden_Basic_Gpu2x64_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f6eeed57e0e631db"},
    {"RenderGolden_Basic_Gpu2x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f6eeed57e0e631db"},
    {"RenderGolden_Basic_Gpu2x64_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f6eeed57e0e631db"},
    {"RenderGolden_Basic_Gpu4x32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "c8854877fb713573"},
    {"RenderGolden_Basic_Gpu4x32_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "c8854877fb713573"},
    {"RenderGolden_Basic_Gpu4x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "c8854877fb713573"},
    {"RenderGolden_Basic_Gpu4x32_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "c8854877fb713573"},
    {"RenderGolden_Basic_Gpu4x64_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f42a11532f9377a7"},
    {"RenderGolden_Basic_Gpu4x64_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f42a11532f9377a7"},
    {"RenderGolden_Basic_Gpu4x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f42a11532f9377a7"},
    {"RenderGolden_Basic_Gpu4x64_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "f42a11532f9377a7"},
    {"RenderGolden_Basic_GpuAutoCustom_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_GpuAutoCustom_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_GpuAutoCustom_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_GpuAutoCustom_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b1ef8ac69a9889a5"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View10_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View10_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View10_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "2b256d48b984ef60"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "2b256d48b984ef60"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "2b256d48b984ef60"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "2b256d48b984ef60"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "095015505f8166f5"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "095015505f8166f5"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "095015505f8166f5"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "095015505f8166f5"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View10_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View10_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View10_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View10_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View10_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View10_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2LAO_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "19e9cac3258490f4"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "19e9cac3258490f4"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "19e9cac3258490f4"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "19e9cac3258490f4"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "521105524aeb1181"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "521105524aeb1181"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "521105524aeb1181"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2PO_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "521105524aeb1181"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "9d51940da55ab6b2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "9d51940da55ab6b2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "9d51940da55ab6b2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "9d51940da55ab6b2"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "25414bfbf1bb7e8a"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "25414bfbf1bb7e8a"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "25414bfbf1bb7e8a"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "25414bfbf1bb7e8a"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "0a554428cbeba4cd"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "0a554428cbeba4cd"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "0a554428cbeba4cd"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "0a554428cbeba4cd"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1cf0625d7158a2bb"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1cf0625d7158a2bb"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1cf0625d7158a2bb"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedBLA_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "1cf0625d7158a2bb"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View10_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View10_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View10_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5a1a68c9f628533b"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5a1a68c9f628533b"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5a1a68c9f628533b"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5a1a68c9f628533b"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "8246d961ae550d64"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "8246d961ae550d64"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "8246d961ae550d64"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "8246d961ae550d64"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "8530650d919679d8"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "8530650d919679d8"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "8530650d919679d8"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "8530650d919679d8"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "b15380b9fe208644"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "b15380b9fe208644"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "b15380b9fe208644"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "b15380b9fe208644"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb5c0129d9d35b90"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb5c0129d9d35b90"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb5c0129d9d35b90"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2LAO_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb5c0129d9d35b90"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "5267d50602a85cc6"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "5267d50602a85cc6"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "5267d50602a85cc6"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "5267d50602a85cc6"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2PO_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b07c2fa7bea0c162"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e6b4d8292b0e47fc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e6b4d8292b0e47fc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e6b4d8292b0e47fc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e6b4d8292b0e47fc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bb26bab1e662bb63"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bb26bab1e662bb63"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bb26bab1e662bb63"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bb26bab1e662bb63"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "8af0b860dc82bf7a"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "8af0b860dc82bf7a"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "8af0b860dc82bf7a"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "8af0b860dc82bf7a"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3fd48a4568a5e2de"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3fd48a4568a5e2de"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3fd48a4568a5e2de"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3fd48a4568a5e2de"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "741434d6e7273a9c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "741434d6e7273a9c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "741434d6e7273a9c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedScaled_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "741434d6e7273a9c"},
    {"RenderGolden_Basic_GpuHDRx32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_GpuHDRx32_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_GpuHDRx32_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "b2e675207abbf134"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "b2e675207abbf134"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "b2e675207abbf134"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "b2e675207abbf134"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "ce3c678a6198a762"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "ce3c678a6198a762"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "ce3c678a6198a762"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedBLA_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_Threads1_"
     "Load0",
     "ce3c678a6198a762"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View10_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View10_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View10_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "5de4ff96ca9467be"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e4a0b45d6dd453c2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e4a0b45d6dd453c2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e4a0b45d6dd453c2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "e4a0b45d6dd453c2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "a19d610860dc3cbf"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "a19d610860dc3cbf"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "a19d610860dc3cbf"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "a19d610860dc3cbf"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "554343e3db1ae089"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2LAO_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "04a0ad9aec7e8de2"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb3bc48c001d8f76"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb3bc48c001d8f76"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb3bc48c001d8f76"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "bb3bc48c001d8f76"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "727d1611d9eb363e"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "727d1611d9eb363e"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "727d1611d9eb363e"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2PO_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "727d1611d9eb363e"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View10_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View10_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View10_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "80af93e1a87c9353"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "80af93e1a87c9353"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "80af93e1a87c9353"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "80af93e1a87c9353"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7f9c0341eedb5716"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7f9c0341eedb5716"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7f9c0341eedb5716"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "7f9c0341eedb5716"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Decompressed",
     "12b40dbbd0e97a3e"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Decompressed",
     "ec8635ec22c52253"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Decompressed",
     "c19421c627eac443"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Decompressed",
     "9be8f521a1c6e122"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Decompressed",
     "7844e6051e35ab48"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Decompressed",
     "29195600b3b0f46e"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Decompressed",
     "29195600b3b0f46e"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Decompressed",
     "2f32ebf6214ce5b5"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Decompressed",
     "1bd1bf4e04da7fcd"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Decompressed",
     "a413def01722502f"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Decompressed",
     "5e8a419bae84d686"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "2be4a29de8b0841d"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Decompressed",
     "5e8a419bae84d686"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Decompressed",
     "3649192a6a22103d"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Decompressed",
     "a2c4e6ea77374e4f"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Decompressed",
     "a7148b8ca8fe3d5d"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Decompressed",
     "37fe00b1acf11f4b"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Decompressed",
     "b2f2637ba3bfa147"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Decompressed",
     "507442c7cf725568"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Decompressed",
     "2bf2fd20560eaee2"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp10_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "024debc62c55fa52"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp10_"
     "LA0_"
     "Threads1_Load0_Original",
     "bc1d55cd113a63fc"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp10_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp11_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "2b1219cd3ce78034"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp11_"
     "LA0_"
     "Threads1_Load0_Original",
     "e98946cf08fbdc0d"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp11_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp12_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "f1066adb003c84c7"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp12_"
     "LA0_"
     "Threads1_Load0_Original",
     "7ac7013de252c6ed"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp12_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp13_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "0b1d3c45673c4ba0"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp13_"
     "LA0_"
     "Threads1_Load0_Original",
     "4bf0fc128415387d"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp13_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp14_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "0b4a44fbfcc4db47"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp14_"
     "LA0_"
     "Threads1_Load0_Original",
     "b5ff5da4ad05c457"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp14_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp15_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "11e1ad53101bc051"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp15_"
     "LA0_"
     "Threads1_Load0_Original",
     "a4cd3cbe62f6bae2"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp15_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp16_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "a3a18c5ba47779bb"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp16_"
     "LA0_"
     "Threads1_Load0_Original",
     "fe4c534154c2ec13"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp16_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp17_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "2467e079ef062d14"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp17_"
     "LA0_"
     "Threads1_Load0_Original",
     "e90a908f9b411ef9"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp17_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp18_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "52ae1c8f18cc6727"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp18_"
     "LA0_"
     "Threads1_Load0_Original",
     "914b13e3b63a2ef4"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp18_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp19_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "81c8984988a2daf1"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp19_"
     "LA0_"
     "Threads1_Load0_Original",
     "ce7d4036bb1a07ce"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp19_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "baf5837d44ebea45"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Original",
     "7cf7af378f789997"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "92615548eb418d20"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0_Original",
     "eeb4b79bcee11fad"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "b661a0a3e8eb4cef"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Original",
     "0d12c1100f0e3d84"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "0ec6f530e85c4698"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Original",
     "902358428d24cf06"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "d67570e54abc1378"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Original",
     "3f8a0728a50a1358"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "483abe4edc64cc22"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Original",
     "841999cf1f252596"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "97d56c764e90455f"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Original",
     "8f127b062196fb05"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "2097685b3b33b96f"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Original",
     "43abe29843a7cd89"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "c2df806a44b645f3"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Original",
     "eb09be8264cedce4"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "123a6a3ee51a6e2c"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Original",
     "fe75965e117c37df"},
    {"RenderGolden_Compression_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Decompressed",
     "74fa75e326b18641"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Decompressed",
     "039703737d212efd"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Decompressed",
     "d4a08db07b00cf4b"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Decompressed",
     "434515d253a11db2"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Decompressed",
     "434515d253a11db2"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Decompressed",
     "434515d253a11db2"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Decompressed",
     "434515d253a11db2"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Decompressed",
     "b87ffb2ab12ba2bc"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Decompressed",
     "b87ffb2ab12ba2bc"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Decompressed",
     "9b0e0be07697518b"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Decompressed",
     "c307067bf9df47fc"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "14559bd6adb6d9eb"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Decompressed",
     "faea2d524cd7bb14"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Decompressed",
     "faea2d524cd7bb14"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Decompressed",
     "faea2d524cd7bb14"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Decompressed",
     "246d4eec2cd49e62"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Decompressed",
     "99aea4042c4aed10"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Decompressed",
     "032542cbe02d5bf3"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Decompressed",
     "ea8b2a3c22fba12a"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Decompressed",
     "55685147fdf96b10"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Decompressed",
     "ae4c02e16cbaf354"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Original",
     "8a472ebd8d7404bb"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Decompressed",
     "5874c7dcb4762118"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Original",
     "63efd2361038abbd"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Decompressed",
     "a31d659b207a119d"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Original",
     "83da75afa12e7132"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Decompressed",
     "a8748df31eaa6934"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Original",
     "233598a0b7dcd657"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Decompressed",
     "da2c7d1415d2a336"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Original",
     "f25115332c3b0734"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Decompressed",
     "f2094e59e7f1f29c"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Original",
     "077d4a9babbe87c3"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Decompressed",
     "afd2f298477f3c5f"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Original",
     "472b7c5a9b65439a"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Decompressed",
     "115ac18b27ee8e9f"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Original",
     "8120090eccd8116a"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Decompressed",
     "318284eefab29b30"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Original",
     "2fb0852bf9bd61b1"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Decompressed",
     "df89ec4ba3b6ac09"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Original",
     "bf4f9251de271b4a"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Decompressed",
     "e775a49234b0b75c"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Original",
     "33595ab386b2319c"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "7b752ce002824c29"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "25414bfbf1bb7e8a"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Decompressed",
     "359964dabd2b31c3"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Original",
     "962da998b2846e1c"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Decompressed",
     "fa14806f723d216b"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Original",
     "d3b5a1914c5da584"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Decompressed",
     "db69573d0e5212eb"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Original",
     "e1d74d991515352e"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Decompressed",
     "659d348cb1a53df4"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Original",
     "7cb3d0a2e6e2ee3c"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Decompressed",
     "01396a4f25138a16"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Original",
     "04d2622d2ab3f124"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Decompressed",
     "930a3120a325a2c6"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Original",
     "218efec5c4e3ec3a"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Decompressed",
     "55419df35ae3163f"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Original",
     "8f58fd68da1e01d0"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Decompressed",
     "502c8a4a2bd55989"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Original",
     "bbbed02db32f04ab"},
    {"RenderGolden_Compression_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Decompressed",
     "eff381da06dfd442"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Decompressed",
     "b61d11986f808e10"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Decompressed",
     "d3d66172d6aa6aad"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Decompressed",
     "b8de6b0246add2ab"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Decompressed",
     "5935bd4126fb9df8"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Decompressed",
     "283814f08aed7803"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Decompressed",
     "543e8b7a92cebb26"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Decompressed",
     "b5f6ed1e002b2d07"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Decompressed",
     "199f0e66b9cc8997"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Decompressed",
     "199f0e66b9cc8997"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Decompressed",
     "3cb796e7971f9b64"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "199f0e66b9cc8997"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Decompressed",
     "0e62d5be7359144b"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Decompressed",
     "4b72fe4239930575"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Decompressed",
     "fd95a87fa7d25143"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Decompressed",
     "0df52b21b2beadc1"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Decompressed",
     "7c8a3672b4ce604a"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Decompressed",
     "e041db217cc31875"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Decompressed",
     "f6deb24c30ce2382"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Decompressed",
     "c53a375c901fa794"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Decompressed",
     "54adb3922567af09"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Original",
     "aa06475b8ba95d7c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Decompressed",
     "9ffc255301236bc9"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Original",
     "def708f00072b11f"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Decompressed",
     "d23358ce8a0c9d36"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Original",
     "01400237edc24183"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Decompressed",
     "0d1b3185266427ce"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Original",
     "e2b88b062d6aa9c9"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Decompressed",
     "07ab21cac27331b5"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Original",
     "82df0492954ae941"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Decompressed",
     "a42e3993f97d663d"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Original",
     "0749765c16cac0ce"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Decompressed",
     "07becf05571792af"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Original",
     "97452483f9a4ef47"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Decompressed",
     "0413a11ce774ca38"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Original",
     "94f436b50b023837"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Decompressed",
     "b0c8dc1ebe0e749f"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Original",
     "bb26bab1e662bb63"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Decompressed",
     "b0c8dc1ebe0e749f"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Original",
     "bb26bab1e662bb63"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "74286f362761a9ab"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Original",
     "6777a700f8e9dcd3"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "b0c8dc1ebe0e749f"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "bb26bab1e662bb63"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "0bfe0c23e799de07"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Original",
     "d79292036184c74e"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "e98216c2afa63549"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Original",
     "8c24d4be492d8752"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "ddc8f55a5ab702f2"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Original",
     "610d84453a1f0a57"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "209cac0455b11615"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Original",
     "ac1a8b82158d7f69"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "8aeaa5ac3c7d8bce"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Original",
     "b4b99875c4957798"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "291d37d92e400a69"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Original",
     "230bbc7e30370e5f"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "1c51faa4a62d2ad3"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Original",
     "5c751e21e2237307"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "d246e27dd7bde730"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Original",
     "3a2398654e02c269"},
    {"RenderGolden_Compression_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Decompressed",
     "eaa336a5df1af02c"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Decompressed",
     "b03c24c810528d0f"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Decompressed",
     "9d34962f6a492cc8"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Decompressed",
     "0d5cd1a97dfff764"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Decompressed",
     "0d5cd1a97dfff764"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Decompressed",
     "0d5cd1a97dfff764"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Decompressed",
     "0d5cd1a97dfff764"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Decompressed",
     "bcb97df0f1a37836"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Decompressed",
     "bcb97df0f1a37836"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Decompressed",
     "472e4929f4163a10"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Decompressed",
     "b95d712b504b6127"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp1_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "738ea82cde486de0"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Decompressed",
     "a949852db8a11e8d"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp2_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Decompressed",
     "a949852db8a11e8d"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp3_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Decompressed",
     "a949852db8a11e8d"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp4_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Decompressed",
     "e5755b40cedca3a2"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp5_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Decompressed",
     "00b918c8ef50024f"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp6_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Decompressed",
     "f2ba1a3215a4df64"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp7_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Decompressed",
     "44023d89fb00fc0f"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp8_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Decompressed",
     "84a96777ca4cc5f1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp9_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Decompressed",
     "21b381c895c63f31"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Original",
     "7983ecfa33705576"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp10_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Decompressed",
     "bd81d32b1d4495d1"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Original",
     "282fa41b1d46431a"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp11_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Decompressed",
     "3f8be07d083af61f"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Original",
     "cadee55a45fb7654"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp12_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Decompressed",
     "d406c43c164b437b"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Original",
     "afcd519848b1b256"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp13_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Decompressed",
     "0065e9402b4c0be5"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Original",
     "b2cbfbcd2c2bf4d8"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp14_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Decompressed",
     "fe94396a055cb183"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Original",
     "d47ee7e5fce3eed2"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp15_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Decompressed",
     "5c9a88c999cef960"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Original",
     "46b641f4abfaec41"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp16_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Decompressed",
     "c32827ad48e4aafa"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Original",
     "e62169c0dc2484f9"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp17_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Decompressed",
     "b28fd73a04cc31a6"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Original",
     "065e432fc8b002f2"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Decompressed",
     "a371fe0da2fa51ab"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Original",
     "a8db38700be624d7"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "76e293242bda7902"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Original",
     "8eb3ad6448727c16"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp1_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "a97ace170445164b"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "7f9c0341eedb5716"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "e8f35c2c4863f238"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Original",
     "aec41f88c0b5b714"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp2_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "44e574f026d220d6"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Original",
     "a7114cfde99aff17"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp3_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "dc8eafe668afdf52"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Original",
     "fc470e9c70a1ae53"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp4_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "76cbefb105f03337"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Original",
     "e86f32f8d3545e96"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp5_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "083db0930664634b"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Original",
     "fb7c33bf593f323e"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp6_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "b56a5b4f9ae8a0aa"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Original",
     "c39cf706d009636a"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp7_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "cc0e34e151913398"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Original",
     "1445b415f44ffff6"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp8_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Decompressed",
     "1963656829cc8193"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Original",
     "842253492159fdf7"},
    {"RenderGolden_Compression_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp9_"
     "LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "b30ae7f6b5207005"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Original",
     "ac4d745e9d080441"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "b30ae7f6b5207005"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Original",
     "ac4d745e9d080441"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "b30ae7f6b5207005"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Original",
     "ac4d745e9d080441"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "ac4d745e9d080441"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Original",
     "ac4d745e9d080441"},
    {"RenderGolden_CpuReferenceSave_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_GpuColors_AA1_Bits32_Pass0", "e1d954f65c5b4381"},
    {"RenderGolden_GpuColors_AA1_Bits32_Pass1", "e1d954f65c5b4381"},
    {"RenderGolden_GpuColors_AA1_Bits64_Pass0", "e1d954f65c5b4381"},
    {"RenderGolden_GpuColors_AA1_Bits64_Pass1", "e1d954f65c5b4381"},
    {"RenderGolden_GpuColors_AA2_Bits32_Pass0", "a0511e5782cddf69"},
    {"RenderGolden_GpuColors_AA2_Bits32_Pass1", "a0511e5782cddf69"},
    {"RenderGolden_GpuColors_AA2_Bits64_Pass0", "a0511e5782cddf69"},
    {"RenderGolden_GpuColors_AA2_Bits64_Pass1", "a0511e5782cddf69"},
    {"RenderGolden_GpuColors_AA3_Bits32_Pass0", "1ee95b902258e0a8"},
    {"RenderGolden_GpuColors_AA3_Bits32_Pass1", "1ee95b902258e0a8"},
    {"RenderGolden_GpuColors_AA3_Bits64_Pass0", "1ee95b902258e0a8"},
    {"RenderGolden_GpuColors_AA3_Bits64_Pass1", "1ee95b902258e0a8"},
    {"RenderGolden_GpuColors_AA4_Bits32_Pass0", "fa69c6bcb1efc804"},
    {"RenderGolden_GpuColors_AA4_Bits32_Pass1", "fa69c6bcb1efc804"},
    {"RenderGolden_GpuColors_AA4_Bits64_Pass0", "fa69c6bcb1efc804"},
    {"RenderGolden_GpuColors_AA4_Bits64_Pass1", "fa69c6bcb1efc804"},
    {"RenderGolden_GpuReferenceBucket_1024_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_1024_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_1024_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_131072_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_131072_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_131072_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_16384_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_16384_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_16384_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_2048_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_2048_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_2048_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_256_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_256_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_256_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_262144_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_262144_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_262144_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_32768_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_32768_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_32768_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_4096_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_4096_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_4096_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_512_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_512_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_512_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_524288_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_524288_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_524288_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_65536_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_65536_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_65536_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReferenceBucket_8192_Dblflt", "aad115d4f4dba249"},
    {"RenderGolden_GpuReferenceBucket_8192_Double", "a590b21058b320d5"},
    {"RenderGolden_GpuReferenceBucket_8192_Float", "922654ed7c75473e"},
    {"RenderGolden_GpuReference_GpuHDRx2x32PerturbedLAv2_uncompressed_View11_Bits32_Store0_Ref10_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_GpuReference_GpuHDRx2x32PerturbedLAv2_uncompressed_View11_Bits64_Store0_Ref10_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_GpuReference_GpuHDRx32PerturbedLAv2_uncompressed_View11_Bits32_Store0_Ref10_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0",
     "8530650d919679d8"},
    {"RenderGolden_GpuReference_GpuHDRx32PerturbedLAv2_uncompressed_View11_Bits64_Store0_Ref10_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0",
     "8530650d919679d8"},
    {"RenderGolden_GpuReference_GpuHDRx64PerturbedLAv2_uncompressed_View11_Bits32_Store0_Ref10_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_GpuReference_GpuHDRx64PerturbedLAv2_uncompressed_View11_Bits64_Store0_Ref10_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0",
     "e43583c39e6a9ffe"},
    {"RenderGolden_HardView_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp18_LA1_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_HardView_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp19_LA1_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_HardView_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA1_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_HardView_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp21_LA1_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_HardView_GpuHDRx2x32PerturbedLAv2_lossy-rc_View27_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp22_LA1_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View0.im_Imagina",
     "f9744fb191589e18"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View0.im_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_ViewEasy1.im_Imagina",
     "85a6deb0fa154385"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View14.im_Imagina",
     "1963d0eb59aa0fe9"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View14.im_Original",
     "1963d0eb59aa0fe9"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View15_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View15.im_Imagina",
     "a26dd2d9e2d44597"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View15_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View15.im_Original",
     "a26dd2d9e2d44597"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View19_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View19.im_Imagina",
     "0cb8f1ecf5b374f4"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View19_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View19.im_Original",
     "0cb8f1ecf5b374f4"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View5.im_Imagina",
     "ac4d745e9d080441"},
    {"RenderGolden_Imagina_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View5.im_Original",
     "ac4d745e9d080441"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View0.im_Imagina",
     "f9744fb191589e18"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View0.im_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_ViewEasy1.im_Imagina",
     "85a6deb0fa154385"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View14.im_Imagina",
     "73cf98d1b2cbf9b8"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View14.im_Original",
     "73cf98d1b2cbf9b8"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View15_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View15.im_Imagina",
     "a26dd2d9e2d44597"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View15_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View15.im_Original",
     "a26dd2d9e2d44597"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View19_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View19.im_Imagina",
     "8d4dd24c8da4c05e"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View19_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View19.im_Original",
     "8d4dd24c8da4c05e"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View5.im_Imagina",
     "3036a36bb06d6ae1"},
    {"RenderGolden_Imagina_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_View5.im_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_LASettings_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads0_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_LASettings_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_LASettings_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA1_"
     "Threads0_Load0",
     "a0213706848d5e23"},
    {"RenderGolden_LASettings_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA1_"
     "Threads1_Load0",
     "a0213706848d5e23"},
    {"RenderGolden_LASettings_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA2_"
     "Threads0_Load0",
     "0fd8dc0d45d9a687"},
    {"RenderGolden_LASettings_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA2_"
     "Threads1_Load0",
     "0fd8dc0d45d9a687"},
    {"RenderGolden_Legacy_view0-cpu64", "3114e041e28ed0ef"},
    {"RenderGolden_Legacy_view0-cpu64-aa4", "53faa727a0e6671c"},
    {"RenderGolden_Legacy_view0-cpuhdr", "133514f8b492253c"},
    {"RenderGolden_Legacy_view0-cpuhdr64", "3114e041e28ed0ef"},
    {"RenderGolden_Legacy_view1-cpu-bla", "e5254e437538598b"},
    {"RenderGolden_Legacy_view5-cpu-bla-v2", "c035f9711a8b40cb"},
    {"RenderGolden_Legacy_view5-cpu-perturbed-bla", "555d67e771654902"},
    {"RenderGolden_Legacy_view5-cpu32-bla-hdr", "1cf0625d7158a2bb"},
    {"RenderGolden_Legacy_view5-cpu32-rc-bla-v2", "9967c837782ec759"},
    {"RenderGolden_Legacy_view5-cpu64-bla-hdr", "ce3c678a6198a762"},
    {"RenderGolden_Legacy_view5-cpu64-bla-v2", "ac4d745e9d080441"},
    {"RenderGolden_Legacy_view5-cpu64-rc-bla-v2", "7ac616d58f727c7a"},
    {"RenderGolden_OutputPaths_Dotted", "73cdde6c15026968"},
    {"RenderGolden_OutputPaths_Extension", "73cdde6c15026968"},
    {"RenderGolden_OutputPaths_Unicode", "73cdde6c15026968"},
    {"RenderGolden_PerturbedPerturb_Gpu1x64PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_HdrOriginal",
     "ebdbcd51b638c53e"},
    {"RenderGolden_PerturbedPerturb_Gpu1x64PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_HdrPerturbed",
     "aeb775beeb68d6bc"},
    {"RenderGolden_PerturbedPerturb_Gpu1x64PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_HdrOriginal",
     "8166243f9ff05195"},
    {"RenderGolden_PerturbedPerturb_Gpu1x64PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_HdrPerturbed",
     "f94b006e2c33018b"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx2x32PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Original",
     "0f3be1b572b6116e"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx2x32PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Perturbed",
     "aeb775beeb68d6bc"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx2x32PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_"
     "Comp20_LA0_Threads1_Load0_Original",
     "6cae6b8aa5c5dca3"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx2x32PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_"
     "Comp20_LA0_Threads1_Load0_Perturbed",
     "16ee045e0e251d1c"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Original",
     "40d26a28bfb5f74b"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Perturbed",
     "84295ea9f4ebf930"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "b98812440c0f422c"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Perturbed",
     "04e60d1e78c35cb1"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Original",
     "ebdbcd51b638c53e"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits32_Store0_Ref7_AA4_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_Perturbed",
     "aeb775beeb68d6bc"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "8166243f9ff05195"},
    {"RenderGolden_PerturbedPerturb_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits32_Store0_Ref7_AA4_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Perturbed",
     "f94b006e2c33018b"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits32_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "9c640c5cc55d01c8"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits32_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "7dab2cbbfe2e5c97"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits32_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "3c6fa656b9f91873"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "9c640c5cc55d01c8"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "7dab2cbbfe2e5c97"},
    {"RenderGolden_Precision_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "3c6fa656b9f91873"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits32_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "55ab2fcd669d051a"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "93a693dd26960f62"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits32_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "f6cbc39c7e6618a4"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits32_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "754dfc2e043ff3ca"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "55ab2fcd669d051a"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "93a693dd26960f62"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "f6cbc39c7e6618a4"},
    {"RenderGolden_Precision_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "754dfc2e043ff3ca"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits32_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "21b45da72ed3b31e"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "22bf7726ec0f93ad"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits32_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "97416b80e84db0d2"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits32_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "4d1c685a5baf7774"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "21b45da72ed3b31e"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "22bf7726ec0f93ad"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "97416b80e84db0d2"},
    {"RenderGolden_Precision_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "4d1c685a5baf7774"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits32_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "cb8b126d1f836556"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits32_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "2e100746ddac700c"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits32_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "bbac8e33dc220d2c"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step16_Comp20_LA0_Threads1_Load0",
     "cb8b126d1f836556"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0",
     "b14e452df6506a9d"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step4_Comp20_LA0_Threads1_Load0",
     "2e100746ddac700c"},
    {"RenderGolden_Precision_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step8_Comp20_LA0_Threads1_Load0",
     "bbac8e33dc220d2c"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref0_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "f5cc6fe1fb8f6388"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref10_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref11_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref1_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "f5cc6fe1fb8f6388"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref3_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref4_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref4_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref5_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref5_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref6_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref6_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref7_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref7_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref8_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref9_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref0_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "f5cc6fe1fb8f6388"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref10_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref11_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref1_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "f5cc6fe1fb8f6388"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref3_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref4_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref4_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref5_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref5_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref6_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref6_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref7_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref7_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0_ReusedAfterZoom",
     "2d6866a640c6014e"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref8_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref9_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_ReferenceSave_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Decompressed",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_ReferenceSave_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Original",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_ReferenceSave_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Reset",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_ReferenceSave_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Original",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_ReferenceSave_Gpu1x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Reset",
     "1c7ed65ad0ad3996"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "2be4a29de8b0841d"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "bc37698d84e93149"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "5889bcf28148f6d3"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "92615548eb418d20"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "eeb4b79bcee11fad"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "bc37698d84e93149"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "eeb4b79bcee11fad"},
    {"RenderGolden_ReferenceSave_Gpu1x64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Decompressed",
     "93a693dd26960f62"},
    {"RenderGolden_ReferenceSave_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Original",
     "93a693dd26960f62"},
    {"RenderGolden_ReferenceSave_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Reset",
     "93a693dd26960f62"},
    {"RenderGolden_ReferenceSave_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Original",
     "93a693dd26960f62"},
    {"RenderGolden_ReferenceSave_Gpu1x64_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Reset",
     "93a693dd26960f62"},
    {"RenderGolden_ReferenceSave_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Decompressed",
     "22bf7726ec0f93ad"},
    {"RenderGolden_ReferenceSave_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Original",
     "22bf7726ec0f93ad"},
    {"RenderGolden_ReferenceSave_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Reset",
     "22bf7726ec0f93ad"},
    {"RenderGolden_ReferenceSave_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Original",
     "22bf7726ec0f93ad"},
    {"RenderGolden_ReferenceSave_Gpu2x32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Reset",
     "22bf7726ec0f93ad"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Original",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Original",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_"
     "LA0_Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "14559bd6adb6d9eb"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "e96b9ccf6dd54fad"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Original",
     "31c8da8913dfe584"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Original",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "7b752ce002824c29"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "25414bfbf1bb7e8a"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "e96b9ccf6dd54fad"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Original",
     "25414bfbf1bb7e8a"},
    {"RenderGolden_ReferenceSave_GpuHDRx2x32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Reset",
     "51255fd35bef4286"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "c225b8b2bdd35d59"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Original",
     "95a118b8e30625dd"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "1f4f077ee9b9f714"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Original",
     "95a118b8e30625dd"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "519bbd95e6ad3591"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Original",
     "f09dce055b6a385f"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "30e9dc075f67c6e1"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Original",
     "f09dce055b6a385f"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "199f0e66b9cc8997"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "b15380b9fe208644"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "e38965a5f68c2c28"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "b15380b9fe208644"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "e082d6894bf6f275"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "8224dd1d7eb95233"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "1f4f077ee9b9f714"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Original",
     "8224dd1d7eb95233"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "09f69837e292558d"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "64b788b1d1c59eed"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "30e9dc075f67c6e1"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Original",
     "64b788b1d1c59eed"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "b0c8dc1ebe0e749f"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "bb26bab1e662bb63"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "e38965a5f68c2c28"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "bb26bab1e662bb63"},
    {"RenderGolden_ReferenceSave_GpuHDRx32PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "133514f8b492253c"},
    {"RenderGolden_ReferenceSave_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Decompressed",
     "b14e452df6506a9d"},
    {"RenderGolden_ReferenceSave_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Original",
     "b14e452df6506a9d"},
    {"RenderGolden_ReferenceSave_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load0_"
     "Reset",
     "b14e452df6506a9d"},
    {"RenderGolden_ReferenceSave_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Decompressed",
     "c4a07c667e68bfee"},
    {"RenderGolden_ReferenceSave_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Original",
     "b14e452df6506a9d"},
    {"RenderGolden_ReferenceSave_GpuHDRx32_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_Threads1_Load1_"
     "Reset",
     "b14e452df6506a9d"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View10_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "dc823bfb27b6f8b7"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Original",
     "791a22b61e5725a6"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "553710e435cc234e"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Original",
     "791a22b61e5725a6"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View13_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "c93a4f68e681a7ec"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Original",
     "73cf98d1b2cbf9b8"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "dc1518e932ce9af8"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Original",
     "73cf98d1b2cbf9b8"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View14_Bits64_Store0_Ref2_AA1_"
     "Step1_Comp20_LA0_"
     "Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "738ea82cde486de0"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "e96b9ccf6dd54fad"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "3036a36bb06d6ae1"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View10_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1",
     "INCOMPLETE"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "82835ab0fa0a4067"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "a80ba4a42052af74"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "553710e435cc234e"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Original",
     "a80ba4a42052af74"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View13_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Decompressed",
     "3e796b89bb3fbc92"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Original",
     "902bb8593b691ab4"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Decompressed",
     "dc1518e932ce9af8"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Original",
     "902bb8593b691ab4"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View14_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_"
     "LA0_Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Decompressed",
     "a97ace170445164b"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Original",
     "7f9c0341eedb5716"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Decompressed",
     "e96b9ccf6dd54fad"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Original",
     "7f9c0341eedb5716"},
    {"RenderGolden_ReferenceSave_GpuHDRx64PerturbedLAv2_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load1_Reset",
     "3114e041e28ed0ef"},
    {"RenderGolden_ResizeCpu_Frame0", "e658ad1c319d8320"},
    {"RenderGolden_ResizeCpu_Frame1", "31f51e77cfc84dcf"},
    {"RenderGolden_ResizeCpu_Frame10", "b20bbae2d53b4b6c"},
    {"RenderGolden_ResizeCpu_Frame100", "fca7240ce7c8890f"},
    {"RenderGolden_ResizeCpu_Frame101", "920058b29d49425c"},
    {"RenderGolden_ResizeCpu_Frame102", "b0b48ef674ce271b"},
    {"RenderGolden_ResizeCpu_Frame103", "2185fe093a1e2a8c"},
    {"RenderGolden_ResizeCpu_Frame104", "5f845a652f9354d3"},
    {"RenderGolden_ResizeCpu_Frame105", "c69c543a800d0f13"},
    {"RenderGolden_ResizeCpu_Frame106", "dc99dfd2071de851"},
    {"RenderGolden_ResizeCpu_Frame107", "5180cb901ec91075"},
    {"RenderGolden_ResizeCpu_Frame108", "74237c060daca3ca"},
    {"RenderGolden_ResizeCpu_Frame109", "7975b95782ed2413"},
    {"RenderGolden_ResizeCpu_Frame11", "c1bfe8b68cd76467"},
    {"RenderGolden_ResizeCpu_Frame110", "397d4b60ff746edc"},
    {"RenderGolden_ResizeCpu_Frame111", "b588364792286076"},
    {"RenderGolden_ResizeCpu_Frame112", "aab87926783dec73"},
    {"RenderGolden_ResizeCpu_Frame113", "cd3d81f990aa8ad2"},
    {"RenderGolden_ResizeCpu_Frame114", "0682b44425f6eb97"},
    {"RenderGolden_ResizeCpu_Frame115", "781afe80e198cbe0"},
    {"RenderGolden_ResizeCpu_Frame116", "6f87e7584175237a"},
    {"RenderGolden_ResizeCpu_Frame117", "377e15c8affa8ec8"},
    {"RenderGolden_ResizeCpu_Frame118", "483e2caf3b1261cc"},
    {"RenderGolden_ResizeCpu_Frame119", "fc3723c0b4284edb"},
    {"RenderGolden_ResizeCpu_Frame12", "89ffdf5eb173f7ae"},
    {"RenderGolden_ResizeCpu_Frame120", "7d728be8c8c1105b"},
    {"RenderGolden_ResizeCpu_Frame121", "425e1925fd1b4440"},
    {"RenderGolden_ResizeCpu_Frame122", "5de4f4f83760c355"},
    {"RenderGolden_ResizeCpu_Frame123", "0103efbe7b4eedb8"},
    {"RenderGolden_ResizeCpu_Frame124", "d216c09ac55fe396"},
    {"RenderGolden_ResizeCpu_Frame125", "09dc00ec254b7342"},
    {"RenderGolden_ResizeCpu_Frame126", "b8cdfe52d912be3b"},
    {"RenderGolden_ResizeCpu_Frame127", "7155106d9bcde200"},
    {"RenderGolden_ResizeCpu_Frame128", "6ecd2e6f40d8123c"},
    {"RenderGolden_ResizeCpu_Frame129", "e7ea31c657882ef1"},
    {"RenderGolden_ResizeCpu_Frame13", "04c1f6497108a83e"},
    {"RenderGolden_ResizeCpu_Frame130", "00d5a3d5ef6ea760"},
    {"RenderGolden_ResizeCpu_Frame131", "09994db4aa68a89e"},
    {"RenderGolden_ResizeCpu_Frame132", "43409aa289304952"},
    {"RenderGolden_ResizeCpu_Frame133", "4d6746874d90a372"},
    {"RenderGolden_ResizeCpu_Frame134", "afa7d1e39cc9e72c"},
    {"RenderGolden_ResizeCpu_Frame135", "db3e61ca50d9afcc"},
    {"RenderGolden_ResizeCpu_Frame136", "b31792648a53dfbc"},
    {"RenderGolden_ResizeCpu_Frame137", "60a99cc9a9aade4a"},
    {"RenderGolden_ResizeCpu_Frame138", "d13b6f255700a470"},
    {"RenderGolden_ResizeCpu_Frame139", "b4c85c3dd1400de7"},
    {"RenderGolden_ResizeCpu_Frame14", "67903335137b48f8"},
    {"RenderGolden_ResizeCpu_Frame140", "8f535f873eb7d0cd"},
    {"RenderGolden_ResizeCpu_Frame141", "bc1862ee6ea70543"},
    {"RenderGolden_ResizeCpu_Frame142", "6bedac818ddde9e0"},
    {"RenderGolden_ResizeCpu_Frame143", "1698637ad512ee2b"},
    {"RenderGolden_ResizeCpu_Frame144", "28c0546acf7705a1"},
    {"RenderGolden_ResizeCpu_Frame145", "82f19c9fbe827da3"},
    {"RenderGolden_ResizeCpu_Frame146", "f01451676cd2da0b"},
    {"RenderGolden_ResizeCpu_Frame147", "84795db55e677125"},
    {"RenderGolden_ResizeCpu_Frame148", "5409605c1f446d0a"},
    {"RenderGolden_ResizeCpu_Frame149", "129b8980b9790b2e"},
    {"RenderGolden_ResizeCpu_Frame15", "3366d5656e019659"},
    {"RenderGolden_ResizeCpu_Frame150", "a1e3386995994104"},
    {"RenderGolden_ResizeCpu_Frame151", "b290f246a3cbd223"},
    {"RenderGolden_ResizeCpu_Frame152", "2c42db9c74efd3b4"},
    {"RenderGolden_ResizeCpu_Frame153", "7ba07ff57a0251c9"},
    {"RenderGolden_ResizeCpu_Frame154", "10332e46791eeec7"},
    {"RenderGolden_ResizeCpu_Frame155", "6dee26738f2002a7"},
    {"RenderGolden_ResizeCpu_Frame156", "e3305af4fdca71a8"},
    {"RenderGolden_ResizeCpu_Frame157", "3f765f60671325e1"},
    {"RenderGolden_ResizeCpu_Frame158", "ea39fb59b8c0a661"},
    {"RenderGolden_ResizeCpu_Frame159", "c9bccd9b43c42482"},
    {"RenderGolden_ResizeCpu_Frame16", "af80ad52aa77cdc5"},
    {"RenderGolden_ResizeCpu_Frame160", "28d53ef7e20c0160"},
    {"RenderGolden_ResizeCpu_Frame161", "7a9d57e2afaf37d6"},
    {"RenderGolden_ResizeCpu_Frame162", "a5b4ecf9b39df02b"},
    {"RenderGolden_ResizeCpu_Frame163", "7eaded0ac229ec0f"},
    {"RenderGolden_ResizeCpu_Frame164", "6bc2888683eee285"},
    {"RenderGolden_ResizeCpu_Frame165", "146c78a15e2e8cdd"},
    {"RenderGolden_ResizeCpu_Frame166", "84d6e46b0c1942b6"},
    {"RenderGolden_ResizeCpu_Frame167", "ea0ffad32f33c071"},
    {"RenderGolden_ResizeCpu_Frame168", "135d57e410a2c786"},
    {"RenderGolden_ResizeCpu_Frame169", "3eb592d7f735f5a4"},
    {"RenderGolden_ResizeCpu_Frame17", "db8d3a33b8e73fc6"},
    {"RenderGolden_ResizeCpu_Frame170", "6b18a93b47b01164"},
    {"RenderGolden_ResizeCpu_Frame171", "927c4d60f81af537"},
    {"RenderGolden_ResizeCpu_Frame172", "5971b1f6b8e17351"},
    {"RenderGolden_ResizeCpu_Frame173", "a33f784a19df33b9"},
    {"RenderGolden_ResizeCpu_Frame174", "9d836254b549950a"},
    {"RenderGolden_ResizeCpu_Frame175", "c508e4086f154410"},
    {"RenderGolden_ResizeCpu_Frame176", "d75dcc0d87dd77c1"},
    {"RenderGolden_ResizeCpu_Frame177", "56df1ffb7b955736"},
    {"RenderGolden_ResizeCpu_Frame178", "2b5064237709b100"},
    {"RenderGolden_ResizeCpu_Frame179", "1e10b0d6b1ff1ac1"},
    {"RenderGolden_ResizeCpu_Frame18", "60aaa7b27c630e99"},
    {"RenderGolden_ResizeCpu_Frame180", "6dd274fee036126a"},
    {"RenderGolden_ResizeCpu_Frame181", "eb40a14bfdf8ebaa"},
    {"RenderGolden_ResizeCpu_Frame182", "219a1b0a44d1afc4"},
    {"RenderGolden_ResizeCpu_Frame183", "6379007b337971cf"},
    {"RenderGolden_ResizeCpu_Frame184", "b8f12855217d6944"},
    {"RenderGolden_ResizeCpu_Frame185", "9726f041047ddcab"},
    {"RenderGolden_ResizeCpu_Frame186", "d70a17d8b3bd5400"},
    {"RenderGolden_ResizeCpu_Frame187", "938e3753b8d819c1"},
    {"RenderGolden_ResizeCpu_Frame188", "d4b4d39d877add40"},
    {"RenderGolden_ResizeCpu_Frame189", "8fa272c811e140cf"},
    {"RenderGolden_ResizeCpu_Frame19", "bcc88f1ace92f7ac"},
    {"RenderGolden_ResizeCpu_Frame190", "e62c983f69b7013f"},
    {"RenderGolden_ResizeCpu_Frame191", "442ffc514437e660"},
    {"RenderGolden_ResizeCpu_Frame192", "c00cdd6c8f111bb4"},
    {"RenderGolden_ResizeCpu_Frame193", "833646c2968cb71e"},
    {"RenderGolden_ResizeCpu_Frame194", "f5dc059d3013da2d"},
    {"RenderGolden_ResizeCpu_Frame195", "a6edc6cddbcb79d2"},
    {"RenderGolden_ResizeCpu_Frame196", "e041392fc2c4aa10"},
    {"RenderGolden_ResizeCpu_Frame197", "47f8e4c5f86c3729"},
    {"RenderGolden_ResizeCpu_Frame198", "acb6655ed42a8584"},
    {"RenderGolden_ResizeCpu_Frame199", "936cd4320c0e647a"},
    {"RenderGolden_ResizeCpu_Frame2", "4c5ef5e0c5858bd6"},
    {"RenderGolden_ResizeCpu_Frame20", "448d80817e980bfc"},
    {"RenderGolden_ResizeCpu_Frame200", "f813476d44198d2a"},
    {"RenderGolden_ResizeCpu_Frame201", "e9ea27b3198587d2"},
    {"RenderGolden_ResizeCpu_Frame202", "d2044dcdae81f5f5"},
    {"RenderGolden_ResizeCpu_Frame203", "1806c1a40c99883a"},
    {"RenderGolden_ResizeCpu_Frame204", "4a542b6586d129c2"},
    {"RenderGolden_ResizeCpu_Frame205", "06cb9ee2fff8c5d1"},
    {"RenderGolden_ResizeCpu_Frame206", "f90fb6a4377c75ef"},
    {"RenderGolden_ResizeCpu_Frame207", "29137bde9c0f66d4"},
    {"RenderGolden_ResizeCpu_Frame208", "89f5a25a85d9da02"},
    {"RenderGolden_ResizeCpu_Frame209", "610e47046618abcc"},
    {"RenderGolden_ResizeCpu_Frame21", "42c5ab5b117b84e1"},
    {"RenderGolden_ResizeCpu_Frame210", "ebbc292360873ca7"},
    {"RenderGolden_ResizeCpu_Frame211", "fb4647c119b78389"},
    {"RenderGolden_ResizeCpu_Frame212", "5aa5ca470509fc8c"},
    {"RenderGolden_ResizeCpu_Frame213", "1163a11b1c3bfc7c"},
    {"RenderGolden_ResizeCpu_Frame214", "ae58ab94eda0db05"},
    {"RenderGolden_ResizeCpu_Frame215", "6eb30938f262689e"},
    {"RenderGolden_ResizeCpu_Frame216", "715a65174ea53c33"},
    {"RenderGolden_ResizeCpu_Frame217", "98b2d373738dee31"},
    {"RenderGolden_ResizeCpu_Frame218", "5c44d2fd944eeae2"},
    {"RenderGolden_ResizeCpu_Frame219", "2fd778d15428b3cd"},
    {"RenderGolden_ResizeCpu_Frame22", "122eefd142badd93"},
    {"RenderGolden_ResizeCpu_Frame220", "898ce786dc4e184a"},
    {"RenderGolden_ResizeCpu_Frame221", "79de11c5f46dd058"},
    {"RenderGolden_ResizeCpu_Frame222", "aa4e2a4f6522d2ea"},
    {"RenderGolden_ResizeCpu_Frame223", "07f9c60f411a9582"},
    {"RenderGolden_ResizeCpu_Frame224", "3e3ec6bf978055fc"},
    {"RenderGolden_ResizeCpu_Frame225", "f8589a5a0b871fcc"},
    {"RenderGolden_ResizeCpu_Frame226", "e367e713a51b94f9"},
    {"RenderGolden_ResizeCpu_Frame227", "f439cf3305788f40"},
    {"RenderGolden_ResizeCpu_Frame228", "819fed288036aac0"},
    {"RenderGolden_ResizeCpu_Frame229", "8fe802e4774857d2"},
    {"RenderGolden_ResizeCpu_Frame23", "346fd63cd826078b"},
    {"RenderGolden_ResizeCpu_Frame230", "45a5476fe08ab146"},
    {"RenderGolden_ResizeCpu_Frame231", "92c8461d6da664cd"},
    {"RenderGolden_ResizeCpu_Frame232", "bd75f669d1483f3c"},
    {"RenderGolden_ResizeCpu_Frame233", "da40d85b57ba3356"},
    {"RenderGolden_ResizeCpu_Frame234", "9be7f0509a2ff10e"},
    {"RenderGolden_ResizeCpu_Frame235", "f40a5db921494aff"},
    {"RenderGolden_ResizeCpu_Frame236", "c342c372df96e55f"},
    {"RenderGolden_ResizeCpu_Frame237", "3ffef20fa47dce74"},
    {"RenderGolden_ResizeCpu_Frame238", "b9b08d84073dad24"},
    {"RenderGolden_ResizeCpu_Frame239", "f8f6cc8e003fee5b"},
    {"RenderGolden_ResizeCpu_Frame24", "8b04f55ba2c49eb6"},
    {"RenderGolden_ResizeCpu_Frame240", "7f4fcdf522423dd3"},
    {"RenderGolden_ResizeCpu_Frame241", "ee59a012d757e8de"},
    {"RenderGolden_ResizeCpu_Frame242", "c106df27c5567b3a"},
    {"RenderGolden_ResizeCpu_Frame243", "229d0a97bd3c846d"},
    {"RenderGolden_ResizeCpu_Frame244", "ba485b2869cf8160"},
    {"RenderGolden_ResizeCpu_Frame245", "0a947ed7385cc469"},
    {"RenderGolden_ResizeCpu_Frame246", "081164ecb8c7fdc6"},
    {"RenderGolden_ResizeCpu_Frame247", "63b23aea637f096f"},
    {"RenderGolden_ResizeCpu_Frame248", "c4bf2e2adb8e9b0a"},
    {"RenderGolden_ResizeCpu_Frame249", "fbf17cebe662f54a"},
    {"RenderGolden_ResizeCpu_Frame25", "c12cbd0102412624"},
    {"RenderGolden_ResizeCpu_Frame250", "9089c3c0ae41a5b5"},
    {"RenderGolden_ResizeCpu_Frame251", "96f05eb45d99e5b6"},
    {"RenderGolden_ResizeCpu_Frame252", "8b682bf84e1fb134"},
    {"RenderGolden_ResizeCpu_Frame253", "c20c27fb2a9e5be8"},
    {"RenderGolden_ResizeCpu_Frame254", "17966e943b5f8ecb"},
    {"RenderGolden_ResizeCpu_Frame255", "50401991a1e9d07c"},
    {"RenderGolden_ResizeCpu_Frame256", "a8e019c7459ae9ed"},
    {"RenderGolden_ResizeCpu_Frame257", "32427e6dc7e54087"},
    {"RenderGolden_ResizeCpu_Frame258", "333e75ba7daf3976"},
    {"RenderGolden_ResizeCpu_Frame259", "607c47e318bab7b0"},
    {"RenderGolden_ResizeCpu_Frame26", "17a84d811b6cbbf6"},
    {"RenderGolden_ResizeCpu_Frame260", "4c0145ebce14da12"},
    {"RenderGolden_ResizeCpu_Frame261", "5f8823a9e4496276"},
    {"RenderGolden_ResizeCpu_Frame262", "a0252d99803e9a5e"},
    {"RenderGolden_ResizeCpu_Frame263", "a4c7c142c8008141"},
    {"RenderGolden_ResizeCpu_Frame264", "2a5d15954230ecd2"},
    {"RenderGolden_ResizeCpu_Frame265", "abfaabae1d883643"},
    {"RenderGolden_ResizeCpu_Frame266", "03bca85e8b949dac"},
    {"RenderGolden_ResizeCpu_Frame267", "81db44705a8cf9bf"},
    {"RenderGolden_ResizeCpu_Frame268", "92257552af91c211"},
    {"RenderGolden_ResizeCpu_Frame269", "bcbb05fba5ac56ae"},
    {"RenderGolden_ResizeCpu_Frame27", "fdb363877f988b81"},
    {"RenderGolden_ResizeCpu_Frame270", "7214874573855c46"},
    {"RenderGolden_ResizeCpu_Frame271", "9c07b9a08a51bd58"},
    {"RenderGolden_ResizeCpu_Frame272", "f9cf473ee9dd05c9"},
    {"RenderGolden_ResizeCpu_Frame273", "d7a2fb6cfc9faa20"},
    {"RenderGolden_ResizeCpu_Frame274", "cc0d048bfc05cfd6"},
    {"RenderGolden_ResizeCpu_Frame275", "b81b7e765f7dd78e"},
    {"RenderGolden_ResizeCpu_Frame276", "82885d1f653fa7e8"},
    {"RenderGolden_ResizeCpu_Frame277", "1d090474c0c2227b"},
    {"RenderGolden_ResizeCpu_Frame278", "86738c32375457e3"},
    {"RenderGolden_ResizeCpu_Frame279", "fb77f51f90d798a0"},
    {"RenderGolden_ResizeCpu_Frame28", "466c1d7614fcb232"},
    {"RenderGolden_ResizeCpu_Frame280", "0f1fab75979bf5ed"},
    {"RenderGolden_ResizeCpu_Frame281", "6438b2d074575062"},
    {"RenderGolden_ResizeCpu_Frame282", "9924f9150246e2c9"},
    {"RenderGolden_ResizeCpu_Frame283", "f9f2db5159c88b20"},
    {"RenderGolden_ResizeCpu_Frame284", "8df439dd95452087"},
    {"RenderGolden_ResizeCpu_Frame285", "f0c2aecca8c5ab21"},
    {"RenderGolden_ResizeCpu_Frame286", "2269c025712372f6"},
    {"RenderGolden_ResizeCpu_Frame287", "8dec2b81b2d4f878"},
    {"RenderGolden_ResizeCpu_Frame288", "cb8caa899c8fd2d2"},
    {"RenderGolden_ResizeCpu_Frame289", "6ad7659db2e010aa"},
    {"RenderGolden_ResizeCpu_Frame29", "16bd86a5f2c34c10"},
    {"RenderGolden_ResizeCpu_Frame290", "0a4354d032aa624a"},
    {"RenderGolden_ResizeCpu_Frame291", "f76da0e42599b854"},
    {"RenderGolden_ResizeCpu_Frame292", "a238883e481018fd"},
    {"RenderGolden_ResizeCpu_Frame293", "884fcf8304156d26"},
    {"RenderGolden_ResizeCpu_Frame294", "0099d021514f3e94"},
    {"RenderGolden_ResizeCpu_Frame295", "e8dbb79510255d5e"},
    {"RenderGolden_ResizeCpu_Frame296", "4a025fa5bd37e339"},
    {"RenderGolden_ResizeCpu_Frame297", "3b5dc382a57b737c"},
    {"RenderGolden_ResizeCpu_Frame298", "4e5ff0cadd9c5809"},
    {"RenderGolden_ResizeCpu_Frame299", "92f440ea3792c036"},
    {"RenderGolden_ResizeCpu_Frame3", "d7328adccc2777fb"},
    {"RenderGolden_ResizeCpu_Frame30", "e6bd43235419eb7d"},
    {"RenderGolden_ResizeCpu_Frame300", "c368adab263d639d"},
    {"RenderGolden_ResizeCpu_Frame301", "901705d38f490483"},
    {"RenderGolden_ResizeCpu_Frame302", "05a9b19edb6663d0"},
    {"RenderGolden_ResizeCpu_Frame303", "7f66ff1084729d13"},
    {"RenderGolden_ResizeCpu_Frame304", "0c4ce8f8a062a6e3"},
    {"RenderGolden_ResizeCpu_Frame305", "ef42731d6fa1ea7b"},
    {"RenderGolden_ResizeCpu_Frame306", "b0288e63c6dc8ff2"},
    {"RenderGolden_ResizeCpu_Frame307", "7db4baf91e4674e8"},
    {"RenderGolden_ResizeCpu_Frame308", "dae4cf5c66ee343e"},
    {"RenderGolden_ResizeCpu_Frame309", "9fa444add1171e8e"},
    {"RenderGolden_ResizeCpu_Frame31", "46c968e599d2f73b"},
    {"RenderGolden_ResizeCpu_Frame310", "358fb3e63cc8135f"},
    {"RenderGolden_ResizeCpu_Frame311", "9590b406e6180dc6"},
    {"RenderGolden_ResizeCpu_Frame312", "b3645d8d6b56ec17"},
    {"RenderGolden_ResizeCpu_Frame313", "9edc76740bca048c"},
    {"RenderGolden_ResizeCpu_Frame314", "9ad79efb39fa2d8d"},
    {"RenderGolden_ResizeCpu_Frame315", "b322a5de54dbbc2f"},
    {"RenderGolden_ResizeCpu_Frame316", "d079c9bcc5c0a917"},
    {"RenderGolden_ResizeCpu_Frame317", "93655300aed98c77"},
    {"RenderGolden_ResizeCpu_Frame318", "28971a260cca89e3"},
    {"RenderGolden_ResizeCpu_Frame319", "0d628bb824c5703a"},
    {"RenderGolden_ResizeCpu_Frame32", "a409c63a0dc638ff"},
    {"RenderGolden_ResizeCpu_Frame320", "f4f8d55ec92fa14f"},
    {"RenderGolden_ResizeCpu_Frame321", "d15202a86689a438"},
    {"RenderGolden_ResizeCpu_Frame322", "ff34c4d84bcb8445"},
    {"RenderGolden_ResizeCpu_Frame323", "f5341285d8d079c9"},
    {"RenderGolden_ResizeCpu_Frame324", "23a285fc82f665b3"},
    {"RenderGolden_ResizeCpu_Frame325", "0bcb5c6bae378af8"},
    {"RenderGolden_ResizeCpu_Frame326", "f2137967410c7204"},
    {"RenderGolden_ResizeCpu_Frame327", "706b6f7034a8a391"},
    {"RenderGolden_ResizeCpu_Frame328", "4fcaaafb25055ebc"},
    {"RenderGolden_ResizeCpu_Frame329", "2507f487d2d97309"},
    {"RenderGolden_ResizeCpu_Frame33", "ede272f53595198c"},
    {"RenderGolden_ResizeCpu_Frame330", "32369cf59589f224"},
    {"RenderGolden_ResizeCpu_Frame331", "7e46d9b84da9f07b"},
    {"RenderGolden_ResizeCpu_Frame332", "86d8d787d156f001"},
    {"RenderGolden_ResizeCpu_Frame333", "abea0971d7b07150"},
    {"RenderGolden_ResizeCpu_Frame334", "20ca8ff6e598af4d"},
    {"RenderGolden_ResizeCpu_Frame335", "4baf81d56646c952"},
    {"RenderGolden_ResizeCpu_Frame336", "7bc01f148661a044"},
    {"RenderGolden_ResizeCpu_Frame337", "822c7dae096aaec2"},
    {"RenderGolden_ResizeCpu_Frame338", "498d2fac2d018469"},
    {"RenderGolden_ResizeCpu_Frame339", "ac7b1cae9ce5a6fc"},
    {"RenderGolden_ResizeCpu_Frame34", "3fadf51997701165"},
    {"RenderGolden_ResizeCpu_Frame340", "1d3534720d47cf48"},
    {"RenderGolden_ResizeCpu_Frame341", "f23d9a974f44ca12"},
    {"RenderGolden_ResizeCpu_Frame342", "6c2ce39f8f086e67"},
    {"RenderGolden_ResizeCpu_Frame343", "20566af9d0c49b87"},
    {"RenderGolden_ResizeCpu_Frame344", "6129758e7341776a"},
    {"RenderGolden_ResizeCpu_Frame345", "ea63b3b28bd6f203"},
    {"RenderGolden_ResizeCpu_Frame346", "db5c352aa2aabaa3"},
    {"RenderGolden_ResizeCpu_Frame347", "ad89f66abc7797dc"},
    {"RenderGolden_ResizeCpu_Frame348", "42d4ae09136b3c4e"},
    {"RenderGolden_ResizeCpu_Frame349", "81c01f5748783fc2"},
    {"RenderGolden_ResizeCpu_Frame35", "d617785adf6adb23"},
    {"RenderGolden_ResizeCpu_Frame350", "a3446da5a39a9df0"},
    {"RenderGolden_ResizeCpu_Frame351", "78ee3bec7eb96403"},
    {"RenderGolden_ResizeCpu_Frame352", "d3a404d077e62f1f"},
    {"RenderGolden_ResizeCpu_Frame353", "0e88b4677dd1a0db"},
    {"RenderGolden_ResizeCpu_Frame354", "085b4a53a343efe7"},
    {"RenderGolden_ResizeCpu_Frame355", "2743c177244ccdf6"},
    {"RenderGolden_ResizeCpu_Frame356", "5f1187d243778999"},
    {"RenderGolden_ResizeCpu_Frame357", "d1f827c08e9aa309"},
    {"RenderGolden_ResizeCpu_Frame358", "613d5c68d17b0672"},
    {"RenderGolden_ResizeCpu_Frame359", "e9d81202c669e6be"},
    {"RenderGolden_ResizeCpu_Frame36", "9033741515b57c9e"},
    {"RenderGolden_ResizeCpu_Frame360", "4ca393c83f1e7f12"},
    {"RenderGolden_ResizeCpu_Frame361", "39106f112ec7e2f7"},
    {"RenderGolden_ResizeCpu_Frame362", "23963109c421f5ba"},
    {"RenderGolden_ResizeCpu_Frame363", "4c9018baa9ad1677"},
    {"RenderGolden_ResizeCpu_Frame364", "71698310da5c53cc"},
    {"RenderGolden_ResizeCpu_Frame365", "c7daf4eec2fe9c6d"},
    {"RenderGolden_ResizeCpu_Frame366", "52b83fa34087cab5"},
    {"RenderGolden_ResizeCpu_Frame367", "0763ee127a60c9e0"},
    {"RenderGolden_ResizeCpu_Frame368", "b80fa69e70e38dc8"},
    {"RenderGolden_ResizeCpu_Frame369", "0df2012f1cae97dd"},
    {"RenderGolden_ResizeCpu_Frame37", "f1b3c2797b9d4374"},
    {"RenderGolden_ResizeCpu_Frame370", "fa5466b8d57b3d2e"},
    {"RenderGolden_ResizeCpu_Frame371", "3c9824777cfe68f9"},
    {"RenderGolden_ResizeCpu_Frame372", "c62c1511b5793d1b"},
    {"RenderGolden_ResizeCpu_Frame373", "02b607401a6f6370"},
    {"RenderGolden_ResizeCpu_Frame374", "cb9b7d747b51f482"},
    {"RenderGolden_ResizeCpu_Frame375", "72625c25111b5dfe"},
    {"RenderGolden_ResizeCpu_Frame376", "223328e332ffba26"},
    {"RenderGolden_ResizeCpu_Frame377", "c41fe01da4b325f5"},
    {"RenderGolden_ResizeCpu_Frame378", "9f53149de2ab8a53"},
    {"RenderGolden_ResizeCpu_Frame379", "8a750ab926c16deb"},
    {"RenderGolden_ResizeCpu_Frame38", "178df3009afb4cbc"},
    {"RenderGolden_ResizeCpu_Frame380", "9ddff0922f14801e"},
    {"RenderGolden_ResizeCpu_Frame381", "2726a8e65a143efb"},
    {"RenderGolden_ResizeCpu_Frame382", "189aac62fe89e305"},
    {"RenderGolden_ResizeCpu_Frame383", "3c87eb36506362d0"},
    {"RenderGolden_ResizeCpu_Frame384", "9e2184fb08a96bdf"},
    {"RenderGolden_ResizeCpu_Frame385", "89d472009ba8fab5"},
    {"RenderGolden_ResizeCpu_Frame386", "c8346ab9b3441c07"},
    {"RenderGolden_ResizeCpu_Frame387", "f02f87b326cbc15a"},
    {"RenderGolden_ResizeCpu_Frame388", "8f512be5bb1ca163"},
    {"RenderGolden_ResizeCpu_Frame389", "a630e5af6d7e1eb9"},
    {"RenderGolden_ResizeCpu_Frame39", "d219b4959db52982"},
    {"RenderGolden_ResizeCpu_Frame390", "4e87aada0a1ea624"},
    {"RenderGolden_ResizeCpu_Frame391", "3f4a677ae935e657"},
    {"RenderGolden_ResizeCpu_Frame392", "aee68be3500b6659"},
    {"RenderGolden_ResizeCpu_Frame393", "a79c20e832f32897"},
    {"RenderGolden_ResizeCpu_Frame394", "0b31b09d54a2be77"},
    {"RenderGolden_ResizeCpu_Frame395", "09e89095cbbff605"},
    {"RenderGolden_ResizeCpu_Frame396", "53228b675f0e504c"},
    {"RenderGolden_ResizeCpu_Frame397", "9c2788e2642b4ae2"},
    {"RenderGolden_ResizeCpu_Frame398", "52e11dc9bda32fd4"},
    {"RenderGolden_ResizeCpu_Frame399", "8728132197b7a691"},
    {"RenderGolden_ResizeCpu_Frame4", "09f1e7e7d31ca890"},
    {"RenderGolden_ResizeCpu_Frame40", "772547dd076f2b40"},
    {"RenderGolden_ResizeCpu_Frame400", "35c467a54cfa75d3"},
    {"RenderGolden_ResizeCpu_Frame401", "e8ac66c3351c3971"},
    {"RenderGolden_ResizeCpu_Frame402", "ee2d0a6bded3f6cf"},
    {"RenderGolden_ResizeCpu_Frame403", "7bbaf67cf771e151"},
    {"RenderGolden_ResizeCpu_Frame404", "06186f32d2e3360d"},
    {"RenderGolden_ResizeCpu_Frame405", "00900fa58750d6ce"},
    {"RenderGolden_ResizeCpu_Frame406", "d49dcb313fb2a8d5"},
    {"RenderGolden_ResizeCpu_Frame407", "271cc8d76ce742c5"},
    {"RenderGolden_ResizeCpu_Frame408", "88b5e068f7962d4e"},
    {"RenderGolden_ResizeCpu_Frame409", "d8e7c044eb9f9139"},
    {"RenderGolden_ResizeCpu_Frame41", "0db67eb186d3ee8c"},
    {"RenderGolden_ResizeCpu_Frame410", "7ef4ab2435e622a1"},
    {"RenderGolden_ResizeCpu_Frame411", "bef7d413f5e62b1d"},
    {"RenderGolden_ResizeCpu_Frame412", "4a8c980b73fd6373"},
    {"RenderGolden_ResizeCpu_Frame413", "bab18dc73c0dad8c"},
    {"RenderGolden_ResizeCpu_Frame414", "f1e3109cf51aa93a"},
    {"RenderGolden_ResizeCpu_Frame415", "15eda191642ccf2e"},
    {"RenderGolden_ResizeCpu_Frame416", "eb6d198dcd0cba98"},
    {"RenderGolden_ResizeCpu_Frame417", "6d3056b19b33d37d"},
    {"RenderGolden_ResizeCpu_Frame418", "5da4059aa4ff645a"},
    {"RenderGolden_ResizeCpu_Frame419", "644ad1589197116b"},
    {"RenderGolden_ResizeCpu_Frame42", "627afa7ec3bc4afe"},
    {"RenderGolden_ResizeCpu_Frame420", "fd45dd3701195160"},
    {"RenderGolden_ResizeCpu_Frame421", "50cace3cff5716ae"},
    {"RenderGolden_ResizeCpu_Frame422", "7e389701a7388596"},
    {"RenderGolden_ResizeCpu_Frame423", "f8c731f73fc0c477"},
    {"RenderGolden_ResizeCpu_Frame424", "11d4031d1de04631"},
    {"RenderGolden_ResizeCpu_Frame425", "d8b3f00e46a869fc"},
    {"RenderGolden_ResizeCpu_Frame426", "1d374828c2ec74d3"},
    {"RenderGolden_ResizeCpu_Frame427", "9b932c2ca2a6e315"},
    {"RenderGolden_ResizeCpu_Frame428", "c41cf3e5d225b7d5"},
    {"RenderGolden_ResizeCpu_Frame429", "88c050628f96b818"},
    {"RenderGolden_ResizeCpu_Frame43", "a7bfa37c3d93a08c"},
    {"RenderGolden_ResizeCpu_Frame430", "58aa627224e06c17"},
    {"RenderGolden_ResizeCpu_Frame431", "0e91e69a37d9804f"},
    {"RenderGolden_ResizeCpu_Frame432", "3d09fc5ec8746122"},
    {"RenderGolden_ResizeCpu_Frame433", "19bf41fbe9533481"},
    {"RenderGolden_ResizeCpu_Frame434", "5ed708dc8c4e53f4"},
    {"RenderGolden_ResizeCpu_Frame435", "8665bbea280cf19c"},
    {"RenderGolden_ResizeCpu_Frame436", "4623617dfb25e43d"},
    {"RenderGolden_ResizeCpu_Frame437", "3e4149354fa41e03"},
    {"RenderGolden_ResizeCpu_Frame438", "aacb2ca961679d94"},
    {"RenderGolden_ResizeCpu_Frame439", "d85abb0ffb2bb43a"},
    {"RenderGolden_ResizeCpu_Frame44", "a1132a3c9b5a9612"},
    {"RenderGolden_ResizeCpu_Frame440", "d00596d04ecc6005"},
    {"RenderGolden_ResizeCpu_Frame441", "fcef916c28f17300"},
    {"RenderGolden_ResizeCpu_Frame442", "67e083e8b5cf8022"},
    {"RenderGolden_ResizeCpu_Frame443", "9a4c5724cfae62da"},
    {"RenderGolden_ResizeCpu_Frame444", "bfd5a71e3ea0f7a3"},
    {"RenderGolden_ResizeCpu_Frame445", "dc28e4db82e1eed0"},
    {"RenderGolden_ResizeCpu_Frame446", "b51f08861e4b8687"},
    {"RenderGolden_ResizeCpu_Frame447", "635ea5a0035d6157"},
    {"RenderGolden_ResizeCpu_Frame448", "a349782d17189a8b"},
    {"RenderGolden_ResizeCpu_Frame449", "6d508a97431c6af5"},
    {"RenderGolden_ResizeCpu_Frame45", "6c8a5c0e63fd0771"},
    {"RenderGolden_ResizeCpu_Frame450", "ba527fb784f83f1d"},
    {"RenderGolden_ResizeCpu_Frame451", "d7cf9668cc5e19e4"},
    {"RenderGolden_ResizeCpu_Frame452", "d208fe7d994687b6"},
    {"RenderGolden_ResizeCpu_Frame453", "5dc2a23beabdd4d3"},
    {"RenderGolden_ResizeCpu_Frame454", "9bb8ade02656977c"},
    {"RenderGolden_ResizeCpu_Frame455", "ad56df8c0e394203"},
    {"RenderGolden_ResizeCpu_Frame456", "7e577be4670f006c"},
    {"RenderGolden_ResizeCpu_Frame457", "e23f1f38a59399b2"},
    {"RenderGolden_ResizeCpu_Frame458", "7d4b3a3195fd6f42"},
    {"RenderGolden_ResizeCpu_Frame459", "17c6dcae7f12c037"},
    {"RenderGolden_ResizeCpu_Frame46", "c2aaf51a85da2532"},
    {"RenderGolden_ResizeCpu_Frame460", "29aa99918080ff50"},
    {"RenderGolden_ResizeCpu_Frame461", "50a13ffebf5f3d69"},
    {"RenderGolden_ResizeCpu_Frame462", "7ce2535391b826f5"},
    {"RenderGolden_ResizeCpu_Frame463", "8c133f92d7527f6a"},
    {"RenderGolden_ResizeCpu_Frame464", "b52fbd63354a4bb9"},
    {"RenderGolden_ResizeCpu_Frame465", "33dbd760232adc79"},
    {"RenderGolden_ResizeCpu_Frame466", "f08b606c5829af53"},
    {"RenderGolden_ResizeCpu_Frame467", "bfb36cfe6ea3d016"},
    {"RenderGolden_ResizeCpu_Frame468", "e20ac41511624114"},
    {"RenderGolden_ResizeCpu_Frame469", "941d4e1d20e8b88e"},
    {"RenderGolden_ResizeCpu_Frame47", "bd0e827c9f374df4"},
    {"RenderGolden_ResizeCpu_Frame470", "97e5591102ce824a"},
    {"RenderGolden_ResizeCpu_Frame471", "2dcd5927a03fac81"},
    {"RenderGolden_ResizeCpu_Frame472", "149c245c6424b08c"},
    {"RenderGolden_ResizeCpu_Frame473", "1b6b89c8b4abc2a7"},
    {"RenderGolden_ResizeCpu_Frame474", "2460bff6009d03d4"},
    {"RenderGolden_ResizeCpu_Frame475", "4c31bf9fe532b79a"},
    {"RenderGolden_ResizeCpu_Frame476", "a2a95d5e1f69c93a"},
    {"RenderGolden_ResizeCpu_Frame477", "a6b7906c7ff3fff9"},
    {"RenderGolden_ResizeCpu_Frame478", "8ce659116cf0bc24"},
    {"RenderGolden_ResizeCpu_Frame479", "cb938486c90c3b41"},
    {"RenderGolden_ResizeCpu_Frame48", "02be70934b25351c"},
    {"RenderGolden_ResizeCpu_Frame480", "8c014a988acbd8e9"},
    {"RenderGolden_ResizeCpu_Frame481", "79e71bdc5d8a1f11"},
    {"RenderGolden_ResizeCpu_Frame482", "754c2e684f74aaea"},
    {"RenderGolden_ResizeCpu_Frame483", "561ac41e6e1efc39"},
    {"RenderGolden_ResizeCpu_Frame484", "c57cbe79af90433d"},
    {"RenderGolden_ResizeCpu_Frame485", "4578bd728294df04"},
    {"RenderGolden_ResizeCpu_Frame486", "305670286084bc20"},
    {"RenderGolden_ResizeCpu_Frame487", "234c64be83485aee"},
    {"RenderGolden_ResizeCpu_Frame488", "9351baa831589f42"},
    {"RenderGolden_ResizeCpu_Frame489", "b9f265820610363c"},
    {"RenderGolden_ResizeCpu_Frame49", "f06c5ae6a9176670"},
    {"RenderGolden_ResizeCpu_Frame490", "33e0e4fca83b6189"},
    {"RenderGolden_ResizeCpu_Frame491", "7427258865a76000"},
    {"RenderGolden_ResizeCpu_Frame492", "d7f1c4d55190fa50"},
    {"RenderGolden_ResizeCpu_Frame493", "cb2fa481cc456236"},
    {"RenderGolden_ResizeCpu_Frame494", "f8ee1d5e38354b26"},
    {"RenderGolden_ResizeCpu_Frame495", "bde52e9268a179c4"},
    {"RenderGolden_ResizeCpu_Frame496", "22dd29cd0d5043bd"},
    {"RenderGolden_ResizeCpu_Frame497", "9fcfedc8c7e96ffb"},
    {"RenderGolden_ResizeCpu_Frame498", "d3fb60f88f29a32e"},
    {"RenderGolden_ResizeCpu_Frame499", "e7bd07d17dc9053c"},
    {"RenderGolden_ResizeCpu_Frame5", "f48daf2a8fc1381a"},
    {"RenderGolden_ResizeCpu_Frame50", "941b863508afff57"},
    {"RenderGolden_ResizeCpu_Frame500", "cabbcd5a81ac242c"},
    {"RenderGolden_ResizeCpu_Frame501", "5f3f745128e5d3bc"},
    {"RenderGolden_ResizeCpu_Frame502", "a24e51615a1d6c9e"},
    {"RenderGolden_ResizeCpu_Frame503", "07475295323afdae"},
    {"RenderGolden_ResizeCpu_Frame504", "b2981d96e8f83c83"},
    {"RenderGolden_ResizeCpu_Frame505", "d7017ccb40580ad5"},
    {"RenderGolden_ResizeCpu_Frame506", "76430cbf1f0389b3"},
    {"RenderGolden_ResizeCpu_Frame507", "f8d8a13edb39cb08"},
    {"RenderGolden_ResizeCpu_Frame508", "e3d8ece3a7090d4c"},
    {"RenderGolden_ResizeCpu_Frame509", "2d127606fddf3584"},
    {"RenderGolden_ResizeCpu_Frame51", "fcc75c480caff1cc"},
    {"RenderGolden_ResizeCpu_Frame510", "7741266aaa65b297"},
    {"RenderGolden_ResizeCpu_Frame511", "d1dd97da8f8b2f25"},
    {"RenderGolden_ResizeCpu_Frame512", "9cf4ef2c3b7644f9"},
    {"RenderGolden_ResizeCpu_Frame513", "0a28d9045768bb77"},
    {"RenderGolden_ResizeCpu_Frame514", "618a52195e00ac60"},
    {"RenderGolden_ResizeCpu_Frame515", "7074a953e0761fae"},
    {"RenderGolden_ResizeCpu_Frame516", "da6c340d1b01b5b8"},
    {"RenderGolden_ResizeCpu_Frame517", "39ba8c23ad58fc41"},
    {"RenderGolden_ResizeCpu_Frame518", "e89939dc13e23722"},
    {"RenderGolden_ResizeCpu_Frame519", "850fc580d43a51c7"},
    {"RenderGolden_ResizeCpu_Frame52", "c7baab28efd0e353"},
    {"RenderGolden_ResizeCpu_Frame520", "eda87e42a5b875b2"},
    {"RenderGolden_ResizeCpu_Frame53", "499bc03501d6f86a"},
    {"RenderGolden_ResizeCpu_Frame54", "f12723d21f216378"},
    {"RenderGolden_ResizeCpu_Frame55", "34f680a0013d463f"},
    {"RenderGolden_ResizeCpu_Frame56", "c8e4db6e36bc7c0c"},
    {"RenderGolden_ResizeCpu_Frame57", "88de1203dc2120e1"},
    {"RenderGolden_ResizeCpu_Frame58", "1df55e681d65b697"},
    {"RenderGolden_ResizeCpu_Frame59", "4396b7d75d5b2b43"},
    {"RenderGolden_ResizeCpu_Frame6", "e6ece29733cd88fa"},
    {"RenderGolden_ResizeCpu_Frame60", "137ef93cfe857718"},
    {"RenderGolden_ResizeCpu_Frame61", "eed19a6f7b911149"},
    {"RenderGolden_ResizeCpu_Frame62", "3a6bedb3f4f56af3"},
    {"RenderGolden_ResizeCpu_Frame63", "8db1fe4c2abaa1d0"},
    {"RenderGolden_ResizeCpu_Frame64", "8d90736d16c75989"},
    {"RenderGolden_ResizeCpu_Frame65", "ea611c5f4eb5807a"},
    {"RenderGolden_ResizeCpu_Frame66", "3d8277231077387a"},
    {"RenderGolden_ResizeCpu_Frame67", "ea233f4c7a234eab"},
    {"RenderGolden_ResizeCpu_Frame68", "0bdfe43316199200"},
    {"RenderGolden_ResizeCpu_Frame69", "553b4de6b3add7cb"},
    {"RenderGolden_ResizeCpu_Frame7", "2da1bfafa150a28a"},
    {"RenderGolden_ResizeCpu_Frame70", "2f70c264982ff1ff"},
    {"RenderGolden_ResizeCpu_Frame71", "4ca1f95f307db9c4"},
    {"RenderGolden_ResizeCpu_Frame72", "583cf2d0ea1a4c4a"},
    {"RenderGolden_ResizeCpu_Frame73", "4eb60825f2cb158a"},
    {"RenderGolden_ResizeCpu_Frame74", "80bfc621c485b496"},
    {"RenderGolden_ResizeCpu_Frame75", "626035d792e6cce4"},
    {"RenderGolden_ResizeCpu_Frame76", "7dd2e2a06ae48657"},
    {"RenderGolden_ResizeCpu_Frame77", "b03b729c8ec26ef3"},
    {"RenderGolden_ResizeCpu_Frame78", "faad1940cf2ed71c"},
    {"RenderGolden_ResizeCpu_Frame79", "e100f84db63d5454"},
    {"RenderGolden_ResizeCpu_Frame8", "1b689dcb439d84fe"},
    {"RenderGolden_ResizeCpu_Frame80", "7a45ec46146a742d"},
    {"RenderGolden_ResizeCpu_Frame81", "339f84747b3a7c6e"},
    {"RenderGolden_ResizeCpu_Frame82", "8cec866d68bb2e58"},
    {"RenderGolden_ResizeCpu_Frame83", "163316b94878dbcd"},
    {"RenderGolden_ResizeCpu_Frame84", "315414f155678c86"},
    {"RenderGolden_ResizeCpu_Frame85", "87b0ce462f636b95"},
    {"RenderGolden_ResizeCpu_Frame86", "1162dbadede15971"},
    {"RenderGolden_ResizeCpu_Frame87", "338a03eee4a65eb5"},
    {"RenderGolden_ResizeCpu_Frame88", "a65214479fd77b9c"},
    {"RenderGolden_ResizeCpu_Frame89", "434b43bf82475c28"},
    {"RenderGolden_ResizeCpu_Frame9", "154c3ad751e23556"},
    {"RenderGolden_ResizeCpu_Frame90", "3d126b2cd483ea92"},
    {"RenderGolden_ResizeCpu_Frame91", "07339b16542dbf9f"},
    {"RenderGolden_ResizeCpu_Frame92", "0e7b88246be388ba"},
    {"RenderGolden_ResizeCpu_Frame93", "9bf141379c70cce8"},
    {"RenderGolden_ResizeCpu_Frame94", "f5e486dd529911ba"},
    {"RenderGolden_ResizeCpu_Frame95", "4a9b69a7647adc78"},
    {"RenderGolden_ResizeCpu_Frame96", "59fb43f24aedc561"},
    {"RenderGolden_ResizeCpu_Frame97", "edb699812b094308"},
    {"RenderGolden_ResizeCpu_Frame98", "880b7f85ae9a5f94"},
    {"RenderGolden_ResizeCpu_Frame99", "fd2663cbd6543cf5"},
    {"RenderGolden_ResizeGpu_Frame0", "c58b1a7ed4fde94f"},
    {"RenderGolden_ResizeGpu_Frame1", "1d7fdd6b7ecf19e0"},
    {"RenderGolden_ResizeGpu_Frame10", "802fccb6e16865b9"},
    {"RenderGolden_ResizeGpu_Frame100", "dcbb8411169a12b7"},
    {"RenderGolden_ResizeGpu_Frame101", "f118f0fb9153c3e7"},
    {"RenderGolden_ResizeGpu_Frame102", "a475299381ab74af"},
    {"RenderGolden_ResizeGpu_Frame103", "16df52cd044819f5"},
    {"RenderGolden_ResizeGpu_Frame104", "dd4ea8e2059c39ec"},
    {"RenderGolden_ResizeGpu_Frame105", "2a45f23681db1b31"},
    {"RenderGolden_ResizeGpu_Frame106", "9f291c1e2f678e7d"},
    {"RenderGolden_ResizeGpu_Frame107", "2657e3289f600e14"},
    {"RenderGolden_ResizeGpu_Frame108", "d5426a9dd20d07eb"},
    {"RenderGolden_ResizeGpu_Frame109", "5740fb9051d700e8"},
    {"RenderGolden_ResizeGpu_Frame11", "fb11073120fc083c"},
    {"RenderGolden_ResizeGpu_Frame110", "2c91589d757287a9"},
    {"RenderGolden_ResizeGpu_Frame111", "705d5f84aac04308"},
    {"RenderGolden_ResizeGpu_Frame112", "c2a952beba70f722"},
    {"RenderGolden_ResizeGpu_Frame113", "5f4343aec165ad96"},
    {"RenderGolden_ResizeGpu_Frame114", "e31bb46c47afdd75"},
    {"RenderGolden_ResizeGpu_Frame115", "5a517166ce5e1955"},
    {"RenderGolden_ResizeGpu_Frame116", "289990ece1b33268"},
    {"RenderGolden_ResizeGpu_Frame117", "f2bf142fbd77b51a"},
    {"RenderGolden_ResizeGpu_Frame118", "64a1f88e5ff7f12f"},
    {"RenderGolden_ResizeGpu_Frame119", "2e619c0d6ff986d9"},
    {"RenderGolden_ResizeGpu_Frame12", "f0680afb8159f623"},
    {"RenderGolden_ResizeGpu_Frame120", "3defd4dd14a0afb3"},
    {"RenderGolden_ResizeGpu_Frame121", "501f1e364864a417"},
    {"RenderGolden_ResizeGpu_Frame122", "75a8861e03a14ceb"},
    {"RenderGolden_ResizeGpu_Frame123", "7b6a5498b5332821"},
    {"RenderGolden_ResizeGpu_Frame124", "80c2a20bfcc4f396"},
    {"RenderGolden_ResizeGpu_Frame125", "e81318990bece27e"},
    {"RenderGolden_ResizeGpu_Frame126", "f2c982fc1e088997"},
    {"RenderGolden_ResizeGpu_Frame127", "f1e0253b9793f3be"},
    {"RenderGolden_ResizeGpu_Frame128", "52cae3d6646d384b"},
    {"RenderGolden_ResizeGpu_Frame129", "86119cc57cc66ac9"},
    {"RenderGolden_ResizeGpu_Frame13", "4a0a98976944fe45"},
    {"RenderGolden_ResizeGpu_Frame130", "6584a767d40d23a4"},
    {"RenderGolden_ResizeGpu_Frame131", "7eb6e3315d0d6134"},
    {"RenderGolden_ResizeGpu_Frame132", "dd122d64f131372c"},
    {"RenderGolden_ResizeGpu_Frame133", "248d61075b428be9"},
    {"RenderGolden_ResizeGpu_Frame134", "09b25fe80d557f65"},
    {"RenderGolden_ResizeGpu_Frame135", "86b95550b1eccd54"},
    {"RenderGolden_ResizeGpu_Frame136", "2f13315f4b330f8e"},
    {"RenderGolden_ResizeGpu_Frame137", "e1865e41db94c320"},
    {"RenderGolden_ResizeGpu_Frame138", "cc388f9ecc6f0fb4"},
    {"RenderGolden_ResizeGpu_Frame139", "e8bdcec9a7f87030"},
    {"RenderGolden_ResizeGpu_Frame14", "0d5baa9e93be9fba"},
    {"RenderGolden_ResizeGpu_Frame140", "b205ba84b39f96c9"},
    {"RenderGolden_ResizeGpu_Frame141", "d158c6dae882639d"},
    {"RenderGolden_ResizeGpu_Frame142", "761426a88b9b2aa5"},
    {"RenderGolden_ResizeGpu_Frame143", "365192a268592cb6"},
    {"RenderGolden_ResizeGpu_Frame144", "f20a78d552462723"},
    {"RenderGolden_ResizeGpu_Frame145", "d10dd4e7b3f1cb7b"},
    {"RenderGolden_ResizeGpu_Frame146", "24a18be6482bda7b"},
    {"RenderGolden_ResizeGpu_Frame147", "68ba061feeee85d6"},
    {"RenderGolden_ResizeGpu_Frame148", "2a8117a78fbafd7f"},
    {"RenderGolden_ResizeGpu_Frame149", "7a57895d11585ade"},
    {"RenderGolden_ResizeGpu_Frame15", "ca49c89f8bdbf056"},
    {"RenderGolden_ResizeGpu_Frame150", "d558bcf0a8b8d3be"},
    {"RenderGolden_ResizeGpu_Frame151", "7ff952d852ef49b1"},
    {"RenderGolden_ResizeGpu_Frame152", "0ed3fb2550620b7a"},
    {"RenderGolden_ResizeGpu_Frame153", "070e75c5ac0c5355"},
    {"RenderGolden_ResizeGpu_Frame154", "c701ae7e7282db4c"},
    {"RenderGolden_ResizeGpu_Frame155", "bd21093a1da7efcc"},
    {"RenderGolden_ResizeGpu_Frame156", "2b8e2d34fbc4ac4a"},
    {"RenderGolden_ResizeGpu_Frame157", "f8aa75a1dd600244"},
    {"RenderGolden_ResizeGpu_Frame158", "e48c4fa6e26185c8"},
    {"RenderGolden_ResizeGpu_Frame159", "93a811677b84be70"},
    {"RenderGolden_ResizeGpu_Frame16", "741d4a36783fb538"},
    {"RenderGolden_ResizeGpu_Frame160", "9f1a65d3e25c5e19"},
    {"RenderGolden_ResizeGpu_Frame161", "f9879aa1c2a86335"},
    {"RenderGolden_ResizeGpu_Frame162", "0b47286677876319"},
    {"RenderGolden_ResizeGpu_Frame163", "3d195e6cdc9e26e1"},
    {"RenderGolden_ResizeGpu_Frame164", "0d218306283df51d"},
    {"RenderGolden_ResizeGpu_Frame165", "50feecba64ce52e8"},
    {"RenderGolden_ResizeGpu_Frame166", "ecb4583469e2b031"},
    {"RenderGolden_ResizeGpu_Frame167", "9005604364b08734"},
    {"RenderGolden_ResizeGpu_Frame168", "9f48507289a45028"},
    {"RenderGolden_ResizeGpu_Frame169", "c4a814f39f19c153"},
    {"RenderGolden_ResizeGpu_Frame17", "794e8c537ec4cd01"},
    {"RenderGolden_ResizeGpu_Frame170", "c0f501105df4bb67"},
    {"RenderGolden_ResizeGpu_Frame171", "38fba19c490fb4e8"},
    {"RenderGolden_ResizeGpu_Frame172", "f3f92d76e65be05d"},
    {"RenderGolden_ResizeGpu_Frame173", "e1a98ca01587887f"},
    {"RenderGolden_ResizeGpu_Frame174", "683ee2453b1ed9d9"},
    {"RenderGolden_ResizeGpu_Frame175", "84b8a2d51409addb"},
    {"RenderGolden_ResizeGpu_Frame176", "f34bbd4084880006"},
    {"RenderGolden_ResizeGpu_Frame177", "55cf149b5bab6284"},
    {"RenderGolden_ResizeGpu_Frame178", "2ae0fdbf7e5f4dde"},
    {"RenderGolden_ResizeGpu_Frame179", "078d0fd7265a559a"},
    {"RenderGolden_ResizeGpu_Frame18", "91e83db47c21a7b8"},
    {"RenderGolden_ResizeGpu_Frame180", "a32251385a025378"},
    {"RenderGolden_ResizeGpu_Frame181", "427fd739917fd7c9"},
    {"RenderGolden_ResizeGpu_Frame182", "43e6ba3892d88e60"},
    {"RenderGolden_ResizeGpu_Frame183", "c3f085186854ec84"},
    {"RenderGolden_ResizeGpu_Frame184", "b5900429065f2e4c"},
    {"RenderGolden_ResizeGpu_Frame185", "279adc22c90c8e4b"},
    {"RenderGolden_ResizeGpu_Frame186", "6ba504a7ba4a509b"},
    {"RenderGolden_ResizeGpu_Frame187", "50e8aa774c88471d"},
    {"RenderGolden_ResizeGpu_Frame188", "0dad4fc834cf9ca8"},
    {"RenderGolden_ResizeGpu_Frame189", "eadb11156d601bb5"},
    {"RenderGolden_ResizeGpu_Frame19", "a7625915e572aeca"},
    {"RenderGolden_ResizeGpu_Frame190", "4e563de4559ebd8d"},
    {"RenderGolden_ResizeGpu_Frame191", "ba0635e8b3403bd3"},
    {"RenderGolden_ResizeGpu_Frame192", "909a3145641521cf"},
    {"RenderGolden_ResizeGpu_Frame193", "5d887426f2142316"},
    {"RenderGolden_ResizeGpu_Frame194", "7d8bdeb2642fb90e"},
    {"RenderGolden_ResizeGpu_Frame195", "db20771ce65e0c8a"},
    {"RenderGolden_ResizeGpu_Frame196", "9c35f1ac449eef63"},
    {"RenderGolden_ResizeGpu_Frame197", "e169d316e69b01c3"},
    {"RenderGolden_ResizeGpu_Frame198", "daecf7dc4924b22a"},
    {"RenderGolden_ResizeGpu_Frame199", "9a8685d32bd39e34"},
    {"RenderGolden_ResizeGpu_Frame2", "841f1cd5ae756379"},
    {"RenderGolden_ResizeGpu_Frame20", "258ccb7e7390b0bb"},
    {"RenderGolden_ResizeGpu_Frame200", "0a4f5cebf93a666a"},
    {"RenderGolden_ResizeGpu_Frame201", "df835c6474fa8bd9"},
    {"RenderGolden_ResizeGpu_Frame202", "00cf07ec2d204514"},
    {"RenderGolden_ResizeGpu_Frame203", "15d254c58c99400e"},
    {"RenderGolden_ResizeGpu_Frame204", "504dc9139c47a551"},
    {"RenderGolden_ResizeGpu_Frame205", "eaf830f66654f0bc"},
    {"RenderGolden_ResizeGpu_Frame206", "538d17d81fe34d96"},
    {"RenderGolden_ResizeGpu_Frame207", "e363b0adc80827df"},
    {"RenderGolden_ResizeGpu_Frame208", "c7504c5f05387a2c"},
    {"RenderGolden_ResizeGpu_Frame209", "9cc3c656b9f08227"},
    {"RenderGolden_ResizeGpu_Frame21", "f1870eb6f0b46d47"},
    {"RenderGolden_ResizeGpu_Frame210", "52726b7572eeac1e"},
    {"RenderGolden_ResizeGpu_Frame211", "3c777e63cd18673c"},
    {"RenderGolden_ResizeGpu_Frame212", "17c4fc4a778c3761"},
    {"RenderGolden_ResizeGpu_Frame213", "9c0af3e685120684"},
    {"RenderGolden_ResizeGpu_Frame214", "fc17676dac56841f"},
    {"RenderGolden_ResizeGpu_Frame215", "a5ae4d911825f3d8"},
    {"RenderGolden_ResizeGpu_Frame216", "53db3979f02f5c61"},
    {"RenderGolden_ResizeGpu_Frame217", "a341c767c6a7ffc5"},
    {"RenderGolden_ResizeGpu_Frame218", "d511fd4a5b6a91f2"},
    {"RenderGolden_ResizeGpu_Frame219", "636b648b1a10b05b"},
    {"RenderGolden_ResizeGpu_Frame22", "72ea33bec1799cc1"},
    {"RenderGolden_ResizeGpu_Frame220", "72519dbf4e1668eb"},
    {"RenderGolden_ResizeGpu_Frame221", "a8841f7b188182e8"},
    {"RenderGolden_ResizeGpu_Frame222", "1673b90b989342c6"},
    {"RenderGolden_ResizeGpu_Frame223", "f05f703da56e1232"},
    {"RenderGolden_ResizeGpu_Frame224", "8de456393cd7bb54"},
    {"RenderGolden_ResizeGpu_Frame225", "23df48bfceed0bc9"},
    {"RenderGolden_ResizeGpu_Frame226", "4e04d59ee6a020e5"},
    {"RenderGolden_ResizeGpu_Frame227", "158639ce6147c99b"},
    {"RenderGolden_ResizeGpu_Frame228", "fe050f616834f339"},
    {"RenderGolden_ResizeGpu_Frame229", "0c1cebc9018c197f"},
    {"RenderGolden_ResizeGpu_Frame23", "638bc461ca4760fd"},
    {"RenderGolden_ResizeGpu_Frame230", "f5232b0d590eafbe"},
    {"RenderGolden_ResizeGpu_Frame231", "70a8ca959ab1bb86"},
    {"RenderGolden_ResizeGpu_Frame232", "d8005ff4023b7624"},
    {"RenderGolden_ResizeGpu_Frame233", "27f0d3885193ab6b"},
    {"RenderGolden_ResizeGpu_Frame234", "bd150dd6aacf549e"},
    {"RenderGolden_ResizeGpu_Frame235", "4fe2b5d3057f053a"},
    {"RenderGolden_ResizeGpu_Frame236", "8ce02f927e41487a"},
    {"RenderGolden_ResizeGpu_Frame237", "f4ed2b158d44354b"},
    {"RenderGolden_ResizeGpu_Frame238", "7097e358c87f6f15"},
    {"RenderGolden_ResizeGpu_Frame239", "7d15ba859bd2eeb6"},
    {"RenderGolden_ResizeGpu_Frame24", "7e9db4edf3650773"},
    {"RenderGolden_ResizeGpu_Frame240", "4f1cb6bb40fdedb5"},
    {"RenderGolden_ResizeGpu_Frame241", "495d5e0180666703"},
    {"RenderGolden_ResizeGpu_Frame242", "fb54ddea3b98a50f"},
    {"RenderGolden_ResizeGpu_Frame243", "83b5929df52571c3"},
    {"RenderGolden_ResizeGpu_Frame244", "a05bf3fe9ae6d482"},
    {"RenderGolden_ResizeGpu_Frame245", "d46375991062acce"},
    {"RenderGolden_ResizeGpu_Frame246", "4613639af14f4b82"},
    {"RenderGolden_ResizeGpu_Frame247", "f838aa7ecf113304"},
    {"RenderGolden_ResizeGpu_Frame248", "a275e1c3fc280b89"},
    {"RenderGolden_ResizeGpu_Frame249", "e0f9d5054b977d32"},
    {"RenderGolden_ResizeGpu_Frame25", "324c02993b105bfe"},
    {"RenderGolden_ResizeGpu_Frame250", "128c7c40bac4935a"},
    {"RenderGolden_ResizeGpu_Frame251", "316fa28953de286a"},
    {"RenderGolden_ResizeGpu_Frame252", "56b69af50761197d"},
    {"RenderGolden_ResizeGpu_Frame253", "062d28f6011e6167"},
    {"RenderGolden_ResizeGpu_Frame254", "2ef2afdab7673565"},
    {"RenderGolden_ResizeGpu_Frame255", "7d759b136888c2e3"},
    {"RenderGolden_ResizeGpu_Frame256", "9b7d8816e3aef9ba"},
    {"RenderGolden_ResizeGpu_Frame257", "033fc2cec867f1d7"},
    {"RenderGolden_ResizeGpu_Frame258", "78d30689ba801c91"},
    {"RenderGolden_ResizeGpu_Frame259", "a31bcf5f5e87bd1e"},
    {"RenderGolden_ResizeGpu_Frame26", "beb793ba43ed81df"},
    {"RenderGolden_ResizeGpu_Frame260", "a979d7e6ac3fb82b"},
    {"RenderGolden_ResizeGpu_Frame261", "42a69ab7ac9bbe57"},
    {"RenderGolden_ResizeGpu_Frame262", "b99a33b8805c9fd3"},
    {"RenderGolden_ResizeGpu_Frame263", "ea2882e0d0e552e9"},
    {"RenderGolden_ResizeGpu_Frame264", "4c230e18c0c8e40d"},
    {"RenderGolden_ResizeGpu_Frame265", "87e04060c5142960"},
    {"RenderGolden_ResizeGpu_Frame266", "d71179c01e7a2b28"},
    {"RenderGolden_ResizeGpu_Frame267", "45973d6b6d53102b"},
    {"RenderGolden_ResizeGpu_Frame268", "7b714149d7926dd1"},
    {"RenderGolden_ResizeGpu_Frame269", "223fc82dfed63d67"},
    {"RenderGolden_ResizeGpu_Frame27", "e44212f7029d7591"},
    {"RenderGolden_ResizeGpu_Frame270", "2064b581416bc39a"},
    {"RenderGolden_ResizeGpu_Frame271", "2f781f2812868780"},
    {"RenderGolden_ResizeGpu_Frame272", "89c309eaccedda89"},
    {"RenderGolden_ResizeGpu_Frame273", "6892774ff09f64b6"},
    {"RenderGolden_ResizeGpu_Frame274", "bdfc39183a9bc388"},
    {"RenderGolden_ResizeGpu_Frame275", "dae7b65a383565da"},
    {"RenderGolden_ResizeGpu_Frame276", "70296a371ad4f011"},
    {"RenderGolden_ResizeGpu_Frame277", "84e27cb4056eeb61"},
    {"RenderGolden_ResizeGpu_Frame278", "b0e9f366c71c6f0f"},
    {"RenderGolden_ResizeGpu_Frame279", "0698b3e65af296f1"},
    {"RenderGolden_ResizeGpu_Frame28", "6ad9498c0bf0b707"},
    {"RenderGolden_ResizeGpu_Frame280", "d150d9ffc683a4b6"},
    {"RenderGolden_ResizeGpu_Frame281", "09c34a48492f61d2"},
    {"RenderGolden_ResizeGpu_Frame282", "759fe4ef3d03f900"},
    {"RenderGolden_ResizeGpu_Frame283", "368a659623b7999b"},
    {"RenderGolden_ResizeGpu_Frame284", "5ecdda2e1bdfd33d"},
    {"RenderGolden_ResizeGpu_Frame285", "647c02236b9c1370"},
    {"RenderGolden_ResizeGpu_Frame286", "f310103326e3d241"},
    {"RenderGolden_ResizeGpu_Frame287", "8e4cebccb7367505"},
    {"RenderGolden_ResizeGpu_Frame288", "b8743f43f971d2a1"},
    {"RenderGolden_ResizeGpu_Frame289", "0395f16b4ae9d844"},
    {"RenderGolden_ResizeGpu_Frame29", "2fe5f7e96b744f19"},
    {"RenderGolden_ResizeGpu_Frame290", "1edda99255bda3a6"},
    {"RenderGolden_ResizeGpu_Frame291", "45dce4a7ac722751"},
    {"RenderGolden_ResizeGpu_Frame292", "1c30ba8e94d657ca"},
    {"RenderGolden_ResizeGpu_Frame293", "8a742c9c8d5be352"},
    {"RenderGolden_ResizeGpu_Frame294", "81ff1e1793d0ecce"},
    {"RenderGolden_ResizeGpu_Frame295", "e5c0a72c3041f1e0"},
    {"RenderGolden_ResizeGpu_Frame296", "5f99237208e9e2af"},
    {"RenderGolden_ResizeGpu_Frame297", "a46b4d9a76cbf5db"},
    {"RenderGolden_ResizeGpu_Frame298", "6e595261807a97b0"},
    {"RenderGolden_ResizeGpu_Frame299", "0d5986c8c2a23204"},
    {"RenderGolden_ResizeGpu_Frame3", "098e0f1d2f7a5a91"},
    {"RenderGolden_ResizeGpu_Frame30", "3f174780042213fc"},
    {"RenderGolden_ResizeGpu_Frame300", "d9c8df32a096870b"},
    {"RenderGolden_ResizeGpu_Frame301", "9cdaffe5e94f52ce"},
    {"RenderGolden_ResizeGpu_Frame302", "50f9b240ecbf2c6f"},
    {"RenderGolden_ResizeGpu_Frame303", "152a9e0a8af79380"},
    {"RenderGolden_ResizeGpu_Frame304", "430a415e4060d473"},
    {"RenderGolden_ResizeGpu_Frame305", "fc9ce88ed055ab61"},
    {"RenderGolden_ResizeGpu_Frame306", "af2ff56a3e416ab7"},
    {"RenderGolden_ResizeGpu_Frame307", "4e8366833c5694ae"},
    {"RenderGolden_ResizeGpu_Frame308", "1d7216b2d5f8d16d"},
    {"RenderGolden_ResizeGpu_Frame309", "9b55bd78de04e463"},
    {"RenderGolden_ResizeGpu_Frame31", "0de49a55724b7eae"},
    {"RenderGolden_ResizeGpu_Frame310", "78ed2648d3079dae"},
    {"RenderGolden_ResizeGpu_Frame311", "565a291ef7da9643"},
    {"RenderGolden_ResizeGpu_Frame312", "2bba01f02a1b5e6e"},
    {"RenderGolden_ResizeGpu_Frame313", "fb39e456a50dcb8b"},
    {"RenderGolden_ResizeGpu_Frame314", "5286944faf134e6a"},
    {"RenderGolden_ResizeGpu_Frame315", "7afc3182ca5fc901"},
    {"RenderGolden_ResizeGpu_Frame316", "92835600bb90ed2b"},
    {"RenderGolden_ResizeGpu_Frame317", "7642e1a326ae58f7"},
    {"RenderGolden_ResizeGpu_Frame318", "47290a2e2213d0be"},
    {"RenderGolden_ResizeGpu_Frame319", "334fa5b507739ea6"},
    {"RenderGolden_ResizeGpu_Frame32", "60cbaecdc26cd0e6"},
    {"RenderGolden_ResizeGpu_Frame320", "da905c93e59b8d63"},
    {"RenderGolden_ResizeGpu_Frame321", "c5367dd8aa3f774e"},
    {"RenderGolden_ResizeGpu_Frame322", "a18b1dfaae6828e0"},
    {"RenderGolden_ResizeGpu_Frame323", "e5dfbf72a13e7c84"},
    {"RenderGolden_ResizeGpu_Frame324", "7341f32ab1a1210f"},
    {"RenderGolden_ResizeGpu_Frame325", "b2680ba9a230b57e"},
    {"RenderGolden_ResizeGpu_Frame326", "26cabef3448fe33f"},
    {"RenderGolden_ResizeGpu_Frame327", "546a95a2fae47388"},
    {"RenderGolden_ResizeGpu_Frame328", "31685a72a52812f0"},
    {"RenderGolden_ResizeGpu_Frame329", "5115f131132f44ae"},
    {"RenderGolden_ResizeGpu_Frame33", "b617cbdbc2cdcff4"},
    {"RenderGolden_ResizeGpu_Frame330", "a1913ac2c5775e58"},
    {"RenderGolden_ResizeGpu_Frame331", "c851e056498a80cf"},
    {"RenderGolden_ResizeGpu_Frame332", "02ee663ba78d5583"},
    {"RenderGolden_ResizeGpu_Frame333", "2b563aff23d1c687"},
    {"RenderGolden_ResizeGpu_Frame334", "46ff899b97e13a55"},
    {"RenderGolden_ResizeGpu_Frame335", "34ba73c247e19af2"},
    {"RenderGolden_ResizeGpu_Frame336", "3d5712e1f2189fc0"},
    {"RenderGolden_ResizeGpu_Frame337", "2a28040c913dcc6d"},
    {"RenderGolden_ResizeGpu_Frame338", "1f2cbef94f21e6e3"},
    {"RenderGolden_ResizeGpu_Frame339", "908527c2caae5829"},
    {"RenderGolden_ResizeGpu_Frame34", "dae11512d8ae9bcd"},
    {"RenderGolden_ResizeGpu_Frame340", "c4beb72b93f5bafb"},
    {"RenderGolden_ResizeGpu_Frame341", "7d9cb018f675839e"},
    {"RenderGolden_ResizeGpu_Frame342", "d633a3526181d25e"},
    {"RenderGolden_ResizeGpu_Frame343", "22f6bfc3bbf5c11f"},
    {"RenderGolden_ResizeGpu_Frame344", "f7c88e496e899287"},
    {"RenderGolden_ResizeGpu_Frame345", "44ad9e8812a29d30"},
    {"RenderGolden_ResizeGpu_Frame346", "c34e65779d7bcc49"},
    {"RenderGolden_ResizeGpu_Frame347", "7865bcb46507235a"},
    {"RenderGolden_ResizeGpu_Frame348", "2ef3c12b1cf4eb3e"},
    {"RenderGolden_ResizeGpu_Frame349", "fb511ea01dc169fb"},
    {"RenderGolden_ResizeGpu_Frame35", "a6c7e44fdeb4979e"},
    {"RenderGolden_ResizeGpu_Frame350", "c53ecb8547061629"},
    {"RenderGolden_ResizeGpu_Frame351", "1f587e16f8f1b985"},
    {"RenderGolden_ResizeGpu_Frame352", "20bf95ee26fa0ae8"},
    {"RenderGolden_ResizeGpu_Frame353", "d02e22a7aa595f9b"},
    {"RenderGolden_ResizeGpu_Frame354", "3d46d4f261a4bf00"},
    {"RenderGolden_ResizeGpu_Frame355", "86bad95356fdb6bd"},
    {"RenderGolden_ResizeGpu_Frame356", "a6c6fbe7e6eb5722"},
    {"RenderGolden_ResizeGpu_Frame357", "7c3dd9f968c7dd99"},
    {"RenderGolden_ResizeGpu_Frame358", "841520a7dff1ff02"},
    {"RenderGolden_ResizeGpu_Frame359", "8aea9a16e2942a5b"},
    {"RenderGolden_ResizeGpu_Frame36", "99eb7342188b1ac7"},
    {"RenderGolden_ResizeGpu_Frame360", "63d33ca0166993f0"},
    {"RenderGolden_ResizeGpu_Frame361", "094d854b4aa9e714"},
    {"RenderGolden_ResizeGpu_Frame362", "338819680a67d4b6"},
    {"RenderGolden_ResizeGpu_Frame363", "0f669f13112d34c1"},
    {"RenderGolden_ResizeGpu_Frame364", "2a2ce808794958b7"},
    {"RenderGolden_ResizeGpu_Frame365", "7b2859f98057efee"},
    {"RenderGolden_ResizeGpu_Frame366", "6520beea08378937"},
    {"RenderGolden_ResizeGpu_Frame367", "b293c9b5b4b4a0bb"},
    {"RenderGolden_ResizeGpu_Frame368", "9f5357bbcf455149"},
    {"RenderGolden_ResizeGpu_Frame369", "4c93926ea63da9eb"},
    {"RenderGolden_ResizeGpu_Frame37", "03a88552be5b1857"},
    {"RenderGolden_ResizeGpu_Frame370", "24d3f8a50068d9d6"},
    {"RenderGolden_ResizeGpu_Frame371", "940541cf0ab00fa7"},
    {"RenderGolden_ResizeGpu_Frame372", "2e5086443d226b00"},
    {"RenderGolden_ResizeGpu_Frame373", "d122c20cbc5635a6"},
    {"RenderGolden_ResizeGpu_Frame374", "9dce931f60dd4369"},
    {"RenderGolden_ResizeGpu_Frame375", "6eda0a2417c1e8b7"},
    {"RenderGolden_ResizeGpu_Frame376", "e96ca27a3f6f4301"},
    {"RenderGolden_ResizeGpu_Frame377", "ce3e8d6b1412d34e"},
    {"RenderGolden_ResizeGpu_Frame378", "e757e99d0cbc91e0"},
    {"RenderGolden_ResizeGpu_Frame379", "42c7d91be15bde1f"},
    {"RenderGolden_ResizeGpu_Frame38", "7f394a032c4fa218"},
    {"RenderGolden_ResizeGpu_Frame380", "6297ed409fcad96e"},
    {"RenderGolden_ResizeGpu_Frame381", "a16ccc297b29e9fc"},
    {"RenderGolden_ResizeGpu_Frame382", "dec8840292d16f60"},
    {"RenderGolden_ResizeGpu_Frame383", "e9899da803df82d1"},
    {"RenderGolden_ResizeGpu_Frame384", "7edc62353cdfd1a9"},
    {"RenderGolden_ResizeGpu_Frame385", "10b84f28e2f2fc5c"},
    {"RenderGolden_ResizeGpu_Frame386", "805e645ab9a86412"},
    {"RenderGolden_ResizeGpu_Frame387", "5593dfbaef99dc47"},
    {"RenderGolden_ResizeGpu_Frame388", "11a17fee8a7b8589"},
    {"RenderGolden_ResizeGpu_Frame389", "eb113ea421258628"},
    {"RenderGolden_ResizeGpu_Frame39", "84b334c76bc6aecc"},
    {"RenderGolden_ResizeGpu_Frame390", "9c79d6d63adab59f"},
    {"RenderGolden_ResizeGpu_Frame391", "51e106163c9bad7c"},
    {"RenderGolden_ResizeGpu_Frame392", "fa529486296e3f77"},
    {"RenderGolden_ResizeGpu_Frame393", "723216effaccc9a9"},
    {"RenderGolden_ResizeGpu_Frame394", "ed8febbf44410aa0"},
    {"RenderGolden_ResizeGpu_Frame395", "26f747df8b526e4a"},
    {"RenderGolden_ResizeGpu_Frame396", "ed15b1e63877d908"},
    {"RenderGolden_ResizeGpu_Frame397", "f96caeb5f393902e"},
    {"RenderGolden_ResizeGpu_Frame398", "a17e147353417dbc"},
    {"RenderGolden_ResizeGpu_Frame399", "61fd698f30085f8a"},
    {"RenderGolden_ResizeGpu_Frame4", "c8bcb481f0e8a431"},
    {"RenderGolden_ResizeGpu_Frame40", "cc3d0501976babd4"},
    {"RenderGolden_ResizeGpu_Frame400", "22a5cbd56d7fd041"},
    {"RenderGolden_ResizeGpu_Frame401", "307149bc2ae578ee"},
    {"RenderGolden_ResizeGpu_Frame402", "0c85d2527abd959c"},
    {"RenderGolden_ResizeGpu_Frame403", "e5dbe399c9a3d97a"},
    {"RenderGolden_ResizeGpu_Frame404", "73f1c1255103fc57"},
    {"RenderGolden_ResizeGpu_Frame405", "5450717ec611e15a"},
    {"RenderGolden_ResizeGpu_Frame406", "62e83dee34d619d8"},
    {"RenderGolden_ResizeGpu_Frame407", "7630082617431b3c"},
    {"RenderGolden_ResizeGpu_Frame408", "d3c034f311691478"},
    {"RenderGolden_ResizeGpu_Frame409", "b58283e03001d863"},
    {"RenderGolden_ResizeGpu_Frame41", "4875039bd30b94e4"},
    {"RenderGolden_ResizeGpu_Frame410", "87e12332b3a36221"},
    {"RenderGolden_ResizeGpu_Frame411", "86962ce37f2bca10"},
    {"RenderGolden_ResizeGpu_Frame412", "1a99bc0fdfad8c8d"},
    {"RenderGolden_ResizeGpu_Frame413", "f2cffd930480d1c7"},
    {"RenderGolden_ResizeGpu_Frame414", "da8b84453658fd11"},
    {"RenderGolden_ResizeGpu_Frame415", "baadc9b83a036567"},
    {"RenderGolden_ResizeGpu_Frame416", "6dc07d077106c072"},
    {"RenderGolden_ResizeGpu_Frame417", "6b2c7ac64b5fb5ed"},
    {"RenderGolden_ResizeGpu_Frame418", "6309d7b90b46211a"},
    {"RenderGolden_ResizeGpu_Frame419", "5c687104c3ad54f6"},
    {"RenderGolden_ResizeGpu_Frame42", "2fe4978d9256f75f"},
    {"RenderGolden_ResizeGpu_Frame420", "4a7d3e65482ac601"},
    {"RenderGolden_ResizeGpu_Frame421", "0eb406570df074e1"},
    {"RenderGolden_ResizeGpu_Frame422", "ea520048f0681bbc"},
    {"RenderGolden_ResizeGpu_Frame423", "71b830ebc2f77ea6"},
    {"RenderGolden_ResizeGpu_Frame424", "67ddfa734e0e73e7"},
    {"RenderGolden_ResizeGpu_Frame425", "367053f8d4ebd1b7"},
    {"RenderGolden_ResizeGpu_Frame426", "3e803c2fd039c263"},
    {"RenderGolden_ResizeGpu_Frame427", "e1360769b28aa950"},
    {"RenderGolden_ResizeGpu_Frame428", "73315257d71d931e"},
    {"RenderGolden_ResizeGpu_Frame429", "c91e90e7ad2f2788"},
    {"RenderGolden_ResizeGpu_Frame43", "4e28efb543ad7e49"},
    {"RenderGolden_ResizeGpu_Frame430", "759197b9a7e17a18"},
    {"RenderGolden_ResizeGpu_Frame431", "fd44c42e3c007fa7"},
    {"RenderGolden_ResizeGpu_Frame432", "236a7fa3865a9c7e"},
    {"RenderGolden_ResizeGpu_Frame433", "eb5e2af616f5828d"},
    {"RenderGolden_ResizeGpu_Frame434", "786d1a17177d4714"},
    {"RenderGolden_ResizeGpu_Frame435", "5b2e6cc08a4bfb8c"},
    {"RenderGolden_ResizeGpu_Frame436", "3d8c97f79a96399f"},
    {"RenderGolden_ResizeGpu_Frame437", "643059cb98df13ed"},
    {"RenderGolden_ResizeGpu_Frame438", "7d9323bcce8820e2"},
    {"RenderGolden_ResizeGpu_Frame439", "25992971f9688ec7"},
    {"RenderGolden_ResizeGpu_Frame44", "6a5490247e14d161"},
    {"RenderGolden_ResizeGpu_Frame440", "08a2fa990e2329d0"},
    {"RenderGolden_ResizeGpu_Frame441", "360ad53af3679b36"},
    {"RenderGolden_ResizeGpu_Frame442", "1ecfc447639d941a"},
    {"RenderGolden_ResizeGpu_Frame443", "d569ee749633c159"},
    {"RenderGolden_ResizeGpu_Frame444", "4556888e5e07af40"},
    {"RenderGolden_ResizeGpu_Frame445", "89f5248446e2d2b1"},
    {"RenderGolden_ResizeGpu_Frame446", "12aecc677d8c7a86"},
    {"RenderGolden_ResizeGpu_Frame447", "26940d342f866a1a"},
    {"RenderGolden_ResizeGpu_Frame448", "6bdbb4af2d7bce11"},
    {"RenderGolden_ResizeGpu_Frame449", "f330b73025ec6fd1"},
    {"RenderGolden_ResizeGpu_Frame45", "fa6bbfb038224540"},
    {"RenderGolden_ResizeGpu_Frame450", "ab0393a2fe5dd921"},
    {"RenderGolden_ResizeGpu_Frame451", "c2ebfd84f888cfc1"},
    {"RenderGolden_ResizeGpu_Frame452", "e986506e60c733ca"},
    {"RenderGolden_ResizeGpu_Frame453", "c867b2aa9fbebed7"},
    {"RenderGolden_ResizeGpu_Frame454", "3cb768d440d923f9"},
    {"RenderGolden_ResizeGpu_Frame455", "476065c2fc809804"},
    {"RenderGolden_ResizeGpu_Frame456", "89a91d3de1e8e30a"},
    {"RenderGolden_ResizeGpu_Frame457", "f489bf76fa781c00"},
    {"RenderGolden_ResizeGpu_Frame458", "4c20bbe31a8692d9"},
    {"RenderGolden_ResizeGpu_Frame459", "693bf93261c98d14"},
    {"RenderGolden_ResizeGpu_Frame46", "9962301bfa4e24cf"},
    {"RenderGolden_ResizeGpu_Frame460", "c075979a2d4894cf"},
    {"RenderGolden_ResizeGpu_Frame461", "c161a973db733cfb"},
    {"RenderGolden_ResizeGpu_Frame462", "0ecab2177fa5c191"},
    {"RenderGolden_ResizeGpu_Frame463", "5bdafddb530a04c3"},
    {"RenderGolden_ResizeGpu_Frame464", "fb775f3b99bb6e96"},
    {"RenderGolden_ResizeGpu_Frame465", "6c1da85994b230bc"},
    {"RenderGolden_ResizeGpu_Frame466", "fb5fc4650f749cb0"},
    {"RenderGolden_ResizeGpu_Frame467", "7a6d05300c0cd758"},
    {"RenderGolden_ResizeGpu_Frame468", "8492bb62e8a3a876"},
    {"RenderGolden_ResizeGpu_Frame469", "f2d4f9d498aecf2e"},
    {"RenderGolden_ResizeGpu_Frame47", "ec36ba92f5b0f2d9"},
    {"RenderGolden_ResizeGpu_Frame470", "320d8e6da46469c4"},
    {"RenderGolden_ResizeGpu_Frame471", "ffcccdd67bcfaa27"},
    {"RenderGolden_ResizeGpu_Frame472", "ab0a8c6f70410727"},
    {"RenderGolden_ResizeGpu_Frame473", "416fa0fcf0788db6"},
    {"RenderGolden_ResizeGpu_Frame474", "434179a08dc440b7"},
    {"RenderGolden_ResizeGpu_Frame475", "f3ee42ba3aaebef6"},
    {"RenderGolden_ResizeGpu_Frame476", "8d61a249f2b5633d"},
    {"RenderGolden_ResizeGpu_Frame477", "27f9fe55f63a19bb"},
    {"RenderGolden_ResizeGpu_Frame478", "4670dfd250d156a8"},
    {"RenderGolden_ResizeGpu_Frame479", "3628863ca8ba8f1e"},
    {"RenderGolden_ResizeGpu_Frame48", "b257ac04c21ff2d7"},
    {"RenderGolden_ResizeGpu_Frame480", "0b41b5b1a900a50d"},
    {"RenderGolden_ResizeGpu_Frame481", "e65c60311c04c1eb"},
    {"RenderGolden_ResizeGpu_Frame482", "abe58e4b1455a150"},
    {"RenderGolden_ResizeGpu_Frame483", "c659b4b10cfd8ffa"},
    {"RenderGolden_ResizeGpu_Frame484", "ef3b6d07d1e4f0ee"},
    {"RenderGolden_ResizeGpu_Frame485", "d7b59f0f99f320dc"},
    {"RenderGolden_ResizeGpu_Frame486", "f9e7729cdfca0d8d"},
    {"RenderGolden_ResizeGpu_Frame487", "ec5e3a1e2ae384ab"},
    {"RenderGolden_ResizeGpu_Frame488", "c544c4e8ec264676"},
    {"RenderGolden_ResizeGpu_Frame489", "096ab05035c2346e"},
    {"RenderGolden_ResizeGpu_Frame49", "910560a7f168ea1e"},
    {"RenderGolden_ResizeGpu_Frame490", "05af9f9ab962d803"},
    {"RenderGolden_ResizeGpu_Frame491", "842888d1bd829953"},
    {"RenderGolden_ResizeGpu_Frame492", "31e4b70fb0436fc9"},
    {"RenderGolden_ResizeGpu_Frame493", "8446f0a3b189454c"},
    {"RenderGolden_ResizeGpu_Frame494", "db7da2b15c7961cc"},
    {"RenderGolden_ResizeGpu_Frame495", "1c1dee7307f01037"},
    {"RenderGolden_ResizeGpu_Frame496", "d9a9d375658b7950"},
    {"RenderGolden_ResizeGpu_Frame497", "e6866b48b3bb3766"},
    {"RenderGolden_ResizeGpu_Frame498", "7dcf870c4ae79654"},
    {"RenderGolden_ResizeGpu_Frame499", "8414f5d0c73dc793"},
    {"RenderGolden_ResizeGpu_Frame5", "3abe8d5c8ae634b6"},
    {"RenderGolden_ResizeGpu_Frame50", "debdf73ab99d533a"},
    {"RenderGolden_ResizeGpu_Frame500", "85c24e5464b5cf93"},
    {"RenderGolden_ResizeGpu_Frame501", "b9bafead0a840ffa"},
    {"RenderGolden_ResizeGpu_Frame502", "f3e9f08e8112514d"},
    {"RenderGolden_ResizeGpu_Frame503", "1a905fcc27ded5d0"},
    {"RenderGolden_ResizeGpu_Frame504", "fc36736d378d6628"},
    {"RenderGolden_ResizeGpu_Frame505", "762174ef28525e78"},
    {"RenderGolden_ResizeGpu_Frame506", "e8053a003f95f929"},
    {"RenderGolden_ResizeGpu_Frame507", "e6a127250b95f6e7"},
    {"RenderGolden_ResizeGpu_Frame508", "e7c726141a6eabc1"},
    {"RenderGolden_ResizeGpu_Frame509", "06618e78da25a5ef"},
    {"RenderGolden_ResizeGpu_Frame51", "4de4a60da40cfd97"},
    {"RenderGolden_ResizeGpu_Frame510", "713ffe4f5e318b2d"},
    {"RenderGolden_ResizeGpu_Frame511", "e58b9d86a15803c5"},
    {"RenderGolden_ResizeGpu_Frame512", "83b2342f3fc03fb4"},
    {"RenderGolden_ResizeGpu_Frame513", "6234259c48b671d3"},
    {"RenderGolden_ResizeGpu_Frame514", "b9072f64c5053bfe"},
    {"RenderGolden_ResizeGpu_Frame515", "309f7e54968b7fd1"},
    {"RenderGolden_ResizeGpu_Frame516", "55642d9a1527531f"},
    {"RenderGolden_ResizeGpu_Frame517", "82770a486e3f45ac"},
    {"RenderGolden_ResizeGpu_Frame518", "6942ea12f722ed6b"},
    {"RenderGolden_ResizeGpu_Frame519", "a854744c4ca58ab0"},
    {"RenderGolden_ResizeGpu_Frame52", "b09b9ad134c772ae"},
    {"RenderGolden_ResizeGpu_Frame520", "61c8a798f7fe9eb4"},
    {"RenderGolden_ResizeGpu_Frame53", "e41fed10ddb16db4"},
    {"RenderGolden_ResizeGpu_Frame54", "16e8987790ab1c5b"},
    {"RenderGolden_ResizeGpu_Frame55", "6971f75ab171dcc2"},
    {"RenderGolden_ResizeGpu_Frame56", "72314da1c0a34c82"},
    {"RenderGolden_ResizeGpu_Frame57", "f4cb9843568a8895"},
    {"RenderGolden_ResizeGpu_Frame58", "c6a7befc50a5d90b"},
    {"RenderGolden_ResizeGpu_Frame59", "d43ffa647585b741"},
    {"RenderGolden_ResizeGpu_Frame6", "6c052c7bfe660ca4"},
    {"RenderGolden_ResizeGpu_Frame60", "e95c28280472a741"},
    {"RenderGolden_ResizeGpu_Frame61", "1dec3c80d652d96d"},
    {"RenderGolden_ResizeGpu_Frame62", "767082790264e2d2"},
    {"RenderGolden_ResizeGpu_Frame63", "294b994f79be43c4"},
    {"RenderGolden_ResizeGpu_Frame64", "4466c95a79f3b110"},
    {"RenderGolden_ResizeGpu_Frame65", "9fd2df6055a5883a"},
    {"RenderGolden_ResizeGpu_Frame66", "6ce83800cac84e42"},
    {"RenderGolden_ResizeGpu_Frame67", "fc94479b8b402d62"},
    {"RenderGolden_ResizeGpu_Frame68", "a9502a92ae7b849f"},
    {"RenderGolden_ResizeGpu_Frame69", "35a32b285211e784"},
    {"RenderGolden_ResizeGpu_Frame7", "19e11a3fe99e3033"},
    {"RenderGolden_ResizeGpu_Frame70", "c828f7886197ea7e"},
    {"RenderGolden_ResizeGpu_Frame71", "0f24b53eceb27200"},
    {"RenderGolden_ResizeGpu_Frame72", "a0e8739b1a461dae"},
    {"RenderGolden_ResizeGpu_Frame73", "78b2142cc101d390"},
    {"RenderGolden_ResizeGpu_Frame74", "5ed1bfa689ef0a08"},
    {"RenderGolden_ResizeGpu_Frame75", "ff39272bfda0e90b"},
    {"RenderGolden_ResizeGpu_Frame76", "eda976098e38fa66"},
    {"RenderGolden_ResizeGpu_Frame77", "cc9f035a8ead502f"},
    {"RenderGolden_ResizeGpu_Frame78", "04e3dd40c0b21934"},
    {"RenderGolden_ResizeGpu_Frame79", "efb7f3ba37bb1bc1"},
    {"RenderGolden_ResizeGpu_Frame8", "e6132703dccb619c"},
    {"RenderGolden_ResizeGpu_Frame80", "daff6d7e24c30a5e"},
    {"RenderGolden_ResizeGpu_Frame81", "46b66b05bb8637ac"},
    {"RenderGolden_ResizeGpu_Frame82", "fea91ae3f31c74c4"},
    {"RenderGolden_ResizeGpu_Frame83", "38fc359efe2c1235"},
    {"RenderGolden_ResizeGpu_Frame84", "669d52b3ce094d0c"},
    {"RenderGolden_ResizeGpu_Frame85", "b6072083ca955db4"},
    {"RenderGolden_ResizeGpu_Frame86", "03d6c06ee6b32ea5"},
    {"RenderGolden_ResizeGpu_Frame87", "a790e106a571df31"},
    {"RenderGolden_ResizeGpu_Frame88", "39523ecb73112a4e"},
    {"RenderGolden_ResizeGpu_Frame89", "19e4c1eaabc940e8"},
    {"RenderGolden_ResizeGpu_Frame9", "c343071066153aad"},
    {"RenderGolden_ResizeGpu_Frame90", "78904507a8765186"},
    {"RenderGolden_ResizeGpu_Frame91", "e8743a498e7710b1"},
    {"RenderGolden_ResizeGpu_Frame92", "3a352ed255a2da14"},
    {"RenderGolden_ResizeGpu_Frame93", "12144ba97a4f3d29"},
    {"RenderGolden_ResizeGpu_Frame94", "284571bbc1da19ad"},
    {"RenderGolden_ResizeGpu_Frame95", "b3c988deaf1fad85"},
    {"RenderGolden_ResizeGpu_Frame96", "7e6638e3b4146a48"},
    {"RenderGolden_ResizeGpu_Frame97", "69c08d78cea14a85"},
    {"RenderGolden_ResizeGpu_Frame98", "60a1da4c93f832e2"},
    {"RenderGolden_ResizeGpu_Frame99", "c8f4bed926abf5e9"},
    {"RenderRegression_VectorBillion", "INCOMPLETE"},
    {"RefOrbitKaratsuba_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits32_Store0_Ref12_"
     "AA1_Step1_"
     "Comp20_LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RefOrbitKaratsuba_ReferenceBackend_Cpu64PerturbedBLAV2HDR_uncompressed_View5_Bits64_Store0_Ref12_"
     "AA1_Step1_"
     "Comp20_LA0_Threads1_Load0",
     "ac4d745e9d080441"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "a1a497c43776f207"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "a1a497c43776f207"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "a1a497c43776f207"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "a1a497c43776f207"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "e4f4515187411202"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "0eef7ac0fcb8101c"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "0eef7ac0fcb8101c"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "0eef7ac0fcb8101c"},
    {"RenderGolden_Basic_Gpu1x32PerturbedLAv3_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "0eef7ac0fcb8101c"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "bc37698d84e93149"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "bc37698d84e93149"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "bc37698d84e93149"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_uncompressed_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "bc37698d84e93149"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "c4a07c667e68bfee"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View5_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "05a65ea292029022"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View5_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "05a65ea292029022"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View5_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "05a65ea292029022"},
    {"RenderGolden_Basic_Gpu1x64PerturbedLAv3_lossy-rc_View5_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "05a65ea292029022"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "67a7ab53271019c8"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "67a7ab53271019c8"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "67a7ab53271019c8"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_uncompressed_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0_Iters50000",
     "67a7ab53271019c8"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View9_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "ebecd7b6b734ac59"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View9_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "ebecd7b6b734ac59"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View9_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "ebecd7b6b734ac59"},
    {"RenderGolden_Basic_Gpu2x32PerturbedLAv3_lossy-rc_View9_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_"
     "Load0_Iters50000",
     "ebecd7b6b734ac59"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "02ae3b6131e80d06"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "02ae3b6131e80d06"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "02ae3b6131e80d06"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_"
     "Comp20_LA0_"
     "Threads1_Load0",
     "02ae3b6131e80d06"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "51255fd35bef4286"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b2eb0ac6c95bb461"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b2eb0ac6c95bb461"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b2eb0ac6c95bb461"},
    {"RenderGolden_Basic_GpuHDRx2x32PerturbedLAv3_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_"
     "Threads1_Load0",
     "b2eb0ac6c95bb461"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "53ec988b780257dc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "53ec988b780257dc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "53ec988b780257dc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "53ec988b780257dc"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "133514f8b492253c"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "1f1aa77a355f92f5"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "1f1aa77a355f92f5"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "1f1aa77a355f92f5"},
    {"RenderGolden_Basic_GpuHDRx32PerturbedLAv3_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "1f1aa77a355f92f5"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "fac84cab43a95409"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "fac84cab43a95409"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "fac84cab43a95409"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_uncompressed_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_"
     "LA0_Threads1_"
     "Load0",
     "fac84cab43a95409"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View0_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View0_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View0_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View0_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "3114e041e28ed0ef"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View11_Bits32_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bc8b7532d3a090f4"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View11_Bits32_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bc8b7532d3a090f4"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View11_Bits64_Store0_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bc8b7532d3a090f4"},
    {"RenderGolden_Basic_GpuHDRx64PerturbedLAv3_lossy-rc_View11_Bits64_Store2_Ref2_AA1_Step1_Comp20_LA0_"
     "Threads1_Load0",
     "bc8b7532d3a090f4"},
}};
inline constexpr std::string_view IncompleteCrc = "INCOMPLETE";
} // namespace RenderTests

} // namespace FractalShark::Tests
