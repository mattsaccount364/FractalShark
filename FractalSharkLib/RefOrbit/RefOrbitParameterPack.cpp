#include "stdafx.h"
#include "ExactImagina.h"
#include "RefOrbit/RefOrbitParameterPack.h"

namespace FractalShark {

RefOrbitParameterPack::RefOrbitParameterPack()
    : fileHeader{}, orbitX{}, orbitY{}, iterationLimit{}, halfH{}, extendedRange{},
      m_OrbitType{IncludedOrbit::NoOrbit}, file{}
{
}

RefOrbitParameterPack::RefOrbitParameterPack(const Imagina::IMFileHeader &fileHeader,
                                             HighPrecision &&orbitX,
                                             HighPrecision &&orbitY,
                                             uint64_t iterationLimit,
                                             Imagina::HRReal halfH,
                                             bool extendedRange,
                                             IncludedOrbit orbitType,
                                             std::unique_ptr<std::ifstream> &&file)
    : fileHeader(fileHeader), orbitX(std::move(orbitX)), orbitY(std::move(orbitY)),
      iterationLimit(iterationLimit), halfH(halfH), extendedRange(extendedRange), m_OrbitType(orbitType),
      file(std::move(file))
{
}

RefOrbitParameterPack &RefOrbitParameterPack::operator=(RefOrbitParameterPack &&) noexcept = default;

RefOrbitParameterPack::RefOrbitParameterPack(RefOrbitParameterPack &&) noexcept = default;

RefOrbitParameterPack::~RefOrbitParameterPack() = default;

} // namespace FractalShark
