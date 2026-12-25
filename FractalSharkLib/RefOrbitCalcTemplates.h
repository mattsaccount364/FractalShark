#pragma once

#define InstantiateAddPerturbationReferencePoint(IterTypeT, T, SubTypeT, PExtras, RefOrbitExtras)       \
    template void                                                                                       \
    RefOrbitCalc::AddPerturbationReferencePoint<IterTypeT, T, SubTypeT, PExtras, RefOrbitExtras>(       \
        const PointZoomBBConverter &);

namespace FractalShark {

InstantiateAddPerturbationReferencePoint(
    uint32_t, float, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint32_t, double, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint32_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint32_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);

InstantiateAddPerturbationReferencePoint(
    uint32_t, float, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);
InstantiateAddPerturbationReferencePoint(
    uint32_t, double, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);
InstantiateAddPerturbationReferencePoint(
    uint32_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);
InstantiateAddPerturbationReferencePoint(
    uint32_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);

InstantiateAddPerturbationReferencePoint(
    uint64_t, float, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, double, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Disable);

// Direct callers of the one-argument entry point also generate compressed
// and scaled references. The cache path passes an already resolved decision,
// so it no longer implicitly instantiates these overloads.
InstantiateAddPerturbationReferencePoint(
    uint64_t, float, float, PerturbExtras::SimpleCompression, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, double, double, PerturbExtras::SimpleCompression, RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(uint64_t,
                                         HDRFloat<float>,
                                         float,
                                         PerturbExtras::SimpleCompression,
                                         RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(uint64_t,
                                         HDRFloat<double>,
                                         double,
                                         PerturbExtras::SimpleCompression,
                                         RefOrbitCalc::BenchmarkMode::Disable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, HDRFloat<double>, double, PerturbExtras::Bad, RefOrbitCalc::BenchmarkMode::Disable);

InstantiateAddPerturbationReferencePoint(
    uint64_t, float, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, double, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);
InstantiateAddPerturbationReferencePoint(
    uint64_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::BenchmarkMode::Enable);

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// #define InstantiateGetAndCreateUsefulPerturbationResults(IterTypeT, T, SubTypeT, PExtras,
// RefOrbitExtras) \
//     template PerturbationResults<IterTypeT, T, PExtras>* \
//     RefOrbitCalc::GetAndCreateUsefulPerturbationResults< \
//         IterTypeT, \
//         T, \
//         SubTypeT, \
//         PExtras, \
//         RefOrbitExtras>();

#define InstantiateGetAndCreateUsefulPerturbationResults2(                                              \
    IterTypeT, T, SubType, PExtras, Ex, ConvertTType)                                                   \
    template PerturbationResults<IterTypeT, ConvertTType, PExtras> *RefOrbitCalc::                      \
        GetAndCreateUsefulPerturbationResults<IterTypeT, T, SubType, PExtras, Ex, ConvertTType>(        \
            const PointZoomBBConverter &);                                                              \
    template const PerturbationResults<IterTypeT, ConvertTType, PExtras> *                              \
    RefOrbitCalc::GetUsefulPerturbationResults<IterTypeT, T, SubType, PExtras, Ex, ConvertTType>()      \
        const;

#define InstantiateGetAndCreateUsefulPerturbationResults1(IterTypeT, T, SubType, PExtras, Ex)           \
    template PerturbationResults<IterTypeT, T, PExtras> *                                               \
    RefOrbitCalc::GetAndCreateUsefulPerturbationResults<IterTypeT, T, SubType, PExtras, Ex>(            \
        const PointZoomBBConverter &);                                                                  \
    template const PerturbationResults<IterTypeT, T, PExtras> *                                         \
    RefOrbitCalc::GetUsefulPerturbationResults<IterTypeT, T, SubType, PExtras, Ex>() const;

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, double, double, PerturbExtras::Bad, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, float, float, PerturbExtras::Bad, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<double>, double, PerturbExtras::Bad, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<float>, float, PerturbExtras::Bad, RefOrbitCalc::Extras::None);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, double, double, PerturbExtras::Disable, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::None,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, float, float, PerturbExtras::Disable, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::None,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::Extras::None);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, double, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::None,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, float, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<double>, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::None,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, double, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, float, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, double, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, float, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(uint32_t,
                                                  HDRFloat<float>,
                                                  float,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, double, double, PerturbExtras::Bad, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, float, float, PerturbExtras::Bad, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<double>, double, PerturbExtras::Bad, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<float>, float, PerturbExtras::Bad, RefOrbitCalc::Extras::None);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, double, double, PerturbExtras::Disable, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::None,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, float, float, PerturbExtras::Disable, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::None,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::Extras::None);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, double, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::None,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, float, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<double>, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::None,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::None);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, double, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, float, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv2);

InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, double, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, float, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults1(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(uint64_t,
                                                  HDRFloat<float>,
                                                  float,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv2);

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

///////////////////////////////////////////////////////////////////
// Explicit LA v3 uses the same arithmetic and compression matrix as LA v2.
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, double, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, float, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, double, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint32_t, float, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint32_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(uint32_t,
                                                  HDRFloat<float>,
                                                  float,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, double, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, float, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<double>, double, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::Disable,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, HDRFloat<float>, float, PerturbExtras::Disable, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, double, double, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  double,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  CudaDblflt<MattDblflt>);
InstantiateGetAndCreateUsefulPerturbationResults1(
    uint64_t, float, float, PerturbExtras::SimpleCompression, RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults1(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3);
InstantiateGetAndCreateUsefulPerturbationResults2(uint64_t,
                                                  HDRFloat<double>,
                                                  double,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3,
                                                  HDRFloat<CudaDblflt<MattDblflt>>);
InstantiateGetAndCreateUsefulPerturbationResults1(uint64_t,
                                                  HDRFloat<float>,
                                                  float,
                                                  PerturbExtras::SimpleCompression,
                                                  RefOrbitCalc::Extras::IncludeLAv3);

template PerturbationResults<uint32_t, float, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint32_t, double, PerturbExtras::Bad, float, PerturbExtras::Bad>(
        PerturbationResults<uint32_t, double, PerturbExtras::Bad> &);
template PerturbationResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint32_t,
                                  double,
                                  PerturbExtras::Bad,
                                  CudaDblflt<MattDblflt>,
                                  PerturbExtras::Bad>(
        PerturbationResults<uint32_t, double, PerturbExtras::Bad> &);
template PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint32_t,
                                  HDRFloat<double>,
                                  PerturbExtras::Bad,
                                  HDRFloat<float>,
                                  PerturbExtras::Bad>(
        PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Bad> &);
template PerturbationResults<uint32_t, float, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint32_t,
                                  HDRFloat<float>,
                                  PerturbExtras::Bad,
                                  float,
                                  PerturbExtras::Bad>(
        PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Bad> &);

template PerturbationResults<uint32_t, float, PerturbExtras::Disable> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint32_t,
                                  double,
                                  PerturbExtras::Disable,
                                  float,
                                  PerturbExtras::Disable>(
        PerturbationResults<uint32_t, double, PerturbExtras::Disable> &);
template PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint32_t,
                                  HDRFloat<double>,
                                  PerturbExtras::Disable,
                                  HDRFloat<float>,
                                  PerturbExtras::Disable>(
        PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> &);
template PerturbationResults<uint32_t, float, PerturbExtras::Disable> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint32_t,
                                  HDRFloat<float>,
                                  PerturbExtras::Disable,
                                  float,
                                  PerturbExtras::Disable>(
        PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> &);
///////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////
template PerturbationResults<uint64_t, float, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint64_t, double, PerturbExtras::Bad, float, PerturbExtras::Bad>(
        PerturbationResults<uint64_t, double, PerturbExtras::Bad> &);
template PerturbationResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint64_t,
                                  double,
                                  PerturbExtras::Bad,
                                  CudaDblflt<MattDblflt>,
                                  PerturbExtras::Bad>(
        PerturbationResults<uint64_t, double, PerturbExtras::Bad> &);
template PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint64_t,
                                  HDRFloat<double>,
                                  PerturbExtras::Bad,
                                  HDRFloat<float>,
                                  PerturbExtras::Bad>(
        PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Bad> &);
template PerturbationResults<uint64_t, float, PerturbExtras::Bad> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint64_t,
                                  HDRFloat<float>,
                                  PerturbExtras::Bad,
                                  float,
                                  PerturbExtras::Bad>(
        PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Bad> &);

template PerturbationResults<uint64_t, float, PerturbExtras::Disable> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint64_t,
                                  double,
                                  PerturbExtras::Disable,
                                  float,
                                  PerturbExtras::Disable>(
        PerturbationResults<uint64_t, double, PerturbExtras::Disable> &);
template PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Disable> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint64_t,
                                  HDRFloat<double>,
                                  PerturbExtras::Disable,
                                  HDRFloat<float>,
                                  PerturbExtras::Disable>(
        PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Disable> &);
template PerturbationResults<uint64_t, float, PerturbExtras::Disable> *RefOrbitCalc::
    CopyUsefulPerturbationResults<uint64_t,
                                  HDRFloat<float>,
                                  PerturbExtras::Disable,
                                  float,
                                  PerturbExtras::Disable>(
        PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Disable> &);

} // namespace FractalShark
///////////////////////////////////////////////////////////////////
