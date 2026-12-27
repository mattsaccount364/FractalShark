#pragma once

#include "ImaginaOrbit.h"
#include "OrbitStorageBlockBuilder.h"

#include <functional>
#include <iosfwd>

namespace FractalShark::ExactImagina {

// The ordinary Imagina reader ignores Reserved and stops after the two
// counted vectors. A flagged file must have a complete, valid footer.
inline constexpr uint64_t Marker = 0x5443415845534646ULL; // "FFSEXACT" little endian
inline constexpr uint64_t FooterBytes = 4 * sizeof(uint64_t);

// A reference may have originated at an off-center point, or before a
// subsequent zoom. Save the camera and render limit independently.
struct Metadata {
    HighPrecision X, Y, MinX, MinY, MaxX, MaxY;
    Imagina::HRReal Radius{};
    uint64_t Precision{}, Limit{}, ReferenceLimit{}, Period{};
    bool WideCounters{}, Paired{};
};

struct Recovery {
    Metadata Info;
    std::unique_ptr<OrbitStorage::Blocks::Orbit> Packed;
};

void Write(std::ostream &file,
           const Metadata &info,
           const OrbitStorage::Blocks::View &view,
           const std::function<void(std::ostream &)> &writePrefix);

// Null means a conventional file. Either marker alone indicates damage.
// The caller owns the temporary mapping after a successful recovery.
std::unique_ptr<Recovery> TryRead(std::istream &file,
                                  const Imagina::IMFileHeader &header,
                                  OrbitStorage::Dictionary upload,
                                  const std::wstring &scratch);

} // namespace FractalShark::ExactImagina
