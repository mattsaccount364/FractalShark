// Both native mappings provide exactly the same element specializations.
#define InstantiateLAInfoDeepGrowableVector(IterType, T, SubType, PExtras)                              \
    template class GrowableVector<LAInfoDeep<IterType, T, SubType, PExtras>>

InstantiateLAInfoDeepGrowableVector(uint32_t, float, float, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint32_t, double, double, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint32_t,
                                    CudaDblflt<MattDblflt>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint32_t, HDRFloat<float>, float, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint32_t, HDRFloat<double>, double, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint32_t,
                                    HDRFloat<CudaDblflt<MattDblflt>>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Disable);

InstantiateLAInfoDeepGrowableVector(uint32_t, float, float, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint32_t, double, double, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint32_t,
                                    CudaDblflt<MattDblflt>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint32_t, HDRFloat<float>, float, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint32_t, HDRFloat<double>, double, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint32_t,
                                    HDRFloat<CudaDblflt<MattDblflt>>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Bad);

InstantiateLAInfoDeepGrowableVector(uint32_t, float, float, PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint32_t, double, double, PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint32_t,
                                    CudaDblflt<MattDblflt>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint32_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint32_t,
                                    HDRFloat<double>,
                                    double,
                                    PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint32_t,
                                    HDRFloat<CudaDblflt<MattDblflt>>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::SimpleCompression);

InstantiateLAInfoDeepGrowableVector(uint64_t, float, float, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint64_t, double, double, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint64_t,
                                    CudaDblflt<MattDblflt>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint64_t, HDRFloat<float>, float, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint64_t, HDRFloat<double>, double, PerturbExtras::Disable);
InstantiateLAInfoDeepGrowableVector(uint64_t,
                                    HDRFloat<CudaDblflt<MattDblflt>>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Disable);

InstantiateLAInfoDeepGrowableVector(uint64_t, float, float, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint64_t, double, double, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint64_t,
                                    CudaDblflt<MattDblflt>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint64_t, HDRFloat<float>, float, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint64_t, HDRFloat<double>, double, PerturbExtras::Bad);
InstantiateLAInfoDeepGrowableVector(uint64_t,
                                    HDRFloat<CudaDblflt<MattDblflt>>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::Bad);

InstantiateLAInfoDeepGrowableVector(uint64_t, float, float, PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint64_t, double, double, PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint64_t,
                                    CudaDblflt<MattDblflt>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint64_t, HDRFloat<float>, float, PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint64_t,
                                    HDRFloat<double>,
                                    double,
                                    PerturbExtras::SimpleCompression);
InstantiateLAInfoDeepGrowableVector(uint64_t,
                                    HDRFloat<CudaDblflt<MattDblflt>>,
                                    CudaDblflt<MattDblflt>,
                                    PerturbExtras::SimpleCompression);

#define InstantiateGrowableVector(EltT) template class GrowableVector<EltT>

template class GrowableVector<LAStageInfo<uint32_t, float>>;
template class GrowableVector<LAStageInfo<uint32_t, double>>;
template class GrowableVector<LAStageInfo<uint32_t, CudaDblflt<MattDblflt>>>;
template class GrowableVector<LAStageInfo<uint32_t, HDRFloat<float>>>;
template class GrowableVector<LAStageInfo<uint32_t, HDRFloat<double>>>;
template class GrowableVector<LAStageInfo<uint32_t, HDRFloat<CudaDblflt<MattDblflt>>>>;
template class GrowableVector<LAStageInfo<uint64_t, float>>;
template class GrowableVector<LAStageInfo<uint64_t, double>>;
template class GrowableVector<LAStageInfo<uint64_t, CudaDblflt<MattDblflt>>>;
template class GrowableVector<LAStageInfo<uint64_t, HDRFloat<float>>>;
template class GrowableVector<LAStageInfo<uint64_t, HDRFloat<double>>>;
template class GrowableVector<LAStageInfo<uint64_t, HDRFloat<CudaDblflt<MattDblflt>>>>;
template class GrowableVector<LAConstructionInfo<float>>;
template class GrowableVector<LAConstructionInfo<double>>;
template class GrowableVector<LAConstructionInfo<CudaDblflt<MattDblflt>>>;
template class GrowableVector<LAConstructionInfo<HDRFloat<float>>>;
template class GrowableVector<LAConstructionInfo<HDRFloat<double>>>;
template class GrowableVector<LAConstructionInfo<HDRFloat<CudaDblflt<MattDblflt>>>>;
InstantiateGrowableVector(uint8_t);
InstantiateGrowableVector(uint16_t);
InstantiateGrowableVector(uint32_t);
InstantiateGrowableVector(uint64_t);

#define InstantiateGPUReferenceIterGrowableVector(T, PExtras)                                           \
    template class GrowableVector<GPUReferenceIter<T, PExtras>>

InstantiateGPUReferenceIterGrowableVector(float, PerturbExtras::Disable);
InstantiateGPUReferenceIterGrowableVector(double, PerturbExtras::Disable);
InstantiateGPUReferenceIterGrowableVector(CudaDblflt<MattDblflt>, PerturbExtras::Disable);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<float>, PerturbExtras::Disable);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<double>, PerturbExtras::Disable);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable);

InstantiateGPUReferenceIterGrowableVector(float, PerturbExtras::SimpleCompression);
InstantiateGPUReferenceIterGrowableVector(double, PerturbExtras::SimpleCompression);
InstantiateGPUReferenceIterGrowableVector(CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<float>, PerturbExtras::SimpleCompression);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<double>, PerturbExtras::SimpleCompression);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<CudaDblflt<MattDblflt>>,
                                          PerturbExtras::SimpleCompression);

InstantiateGPUReferenceIterGrowableVector(float, PerturbExtras::MaxCompression);
InstantiateGPUReferenceIterGrowableVector(double, PerturbExtras::MaxCompression);
InstantiateGPUReferenceIterGrowableVector(CudaDblflt<MattDblflt>, PerturbExtras::MaxCompression);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<float>, PerturbExtras::MaxCompression);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<double>, PerturbExtras::MaxCompression);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<CudaDblflt<MattDblflt>>,
                                          PerturbExtras::MaxCompression);

InstantiateGPUReferenceIterGrowableVector(float, PerturbExtras::Bad);
InstantiateGPUReferenceIterGrowableVector(double, PerturbExtras::Bad);
InstantiateGPUReferenceIterGrowableVector(CudaDblflt<MattDblflt>, PerturbExtras::Bad);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<float>, PerturbExtras::Bad);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<double>, PerturbExtras::Bad);
InstantiateGPUReferenceIterGrowableVector(HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad);
