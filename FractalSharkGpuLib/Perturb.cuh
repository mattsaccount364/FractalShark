#pragma once
#include "CompressedOrbit.h"

////////////////////////////////////////////////////////////////////////////////////////
// Perturbation results
////////////////////////////////////////////////////////////////////////////////////////

template <typename IterType, typename Type, PerturbExtras PExtras>
class GPUPerturbSingleResults : public TemplateHelpers<IterType, Type, PExtras> {
public:
    template <typename IterType2, class Type2, PerturbExtras PExtras2> friend class PerturbationResults;

    using TemplateHelpers = TemplateHelpers<IterType, Type, PExtras>;
    using SubType = TemplateHelpers::SubType;

    template <class LocalSubType>
    using HDRFloatComplex = TemplateHelpers::template HDRFloatComplex<LocalSubType>;

    GPUPerturbSingleResults() = delete;

    template <typename Other>
    GPUPerturbSingleResults(IterType CompressedOrbitSize,
                            IterType UncompressedOrbitSize,
                            IterType PeriodMaybeZero,
                            Type OrbitXLow,
                            Type OrbitYLow,
                            const GPUReferenceIter<Other, PExtras> *in_iters,
                            cudaStream_t stream)
        : FullOrbit{}, OrbitSize(CompressedOrbitSize), UncompressedItersInOrbit(UncompressedOrbitSize),
          PeriodMaybeZero(PeriodMaybeZero), OrbitXLow(OrbitXLow), OrbitYLow(OrbitYLow), err(cudaSuccess),
          own(true), AllocHost(false), m_Stream(stream)
    {

        check_size<HDRFloat<float>, 8>();
        check_size<HDRFloat<double>, 16>();
        check_size<dblflt, double>();
        check_size<MattDblflt, double>();
        check_size<MattDblflt, dblflt>();
        check_size<CudaDblflt<MattDblflt>, double>();
        check_size<CudaDblflt<MattDblflt>, CudaDblflt<dblflt>>();
        check_size<HDRFloat<CudaDblflt<MattDblflt>>, HDRFloat<CudaDblflt<dblflt>>>();
        check_size<Type, Other>();

        check_size<GPUReferenceIter<float, PerturbExtras::Disable>, 8>();
        check_size<GPUReferenceIter<double, PerturbExtras::Disable>, 16>();
        check_size<GPUReferenceIter<HDRFloat<float>, PerturbExtras::Disable>, 16>();
        check_size<GPUReferenceIter<HDRFloat<double>, PerturbExtras::Disable>, 32>();
        check_size<GPUReferenceIter<HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable>, 24>();
        check_size<GPUReferenceIter<HDRFloat<CudaDblflt<dblflt>>, PerturbExtras::Disable>, 24>();
        check_size<GPUReferenceIter<dblflt, PerturbExtras::Disable>, 16>();

        GPUReferenceIter<Type, PExtras> *tempIters;
        AllocHost = false;
        err = cudaMallocAsync(&tempIters, OrbitSize * sizeof(GPUReferenceIter<Type, PExtras>), stream);
        if (err != cudaSuccess) {
            AllocHost = true;
            err = cudaMallocHost(&tempIters, OrbitSize * sizeof(GPUReferenceIter<Type, PExtras>));
            if (err != cudaSuccess) {
                OrbitSize = 0;
                return;
            }
        }

        FullOrbit = tempIters;

        // Cast to void -- it's logically const
        cudaMemcpyAsync((void *)FullOrbit,
                        in_iters,
                        OrbitSize * sizeof(GPUReferenceIter<Type, PExtras>),
                        cudaMemcpyDefault,
                        stream);

        // err = cudaMemAdvise(m_FullOrbit,
        //     size * sizeof(GPUReferenceIter<Type>),
        //     cudaMemAdviseSetReadMostly,
        //     0);
        // if (err != cudaSuccess) {
        //     size = 0;
        //     return;
        // }
    }

    GPUPerturbSingleResults(const GPUPerturbSingleResults &other)
        : FullOrbit{reinterpret_cast<const GPUReferenceIter<Type, PExtras> *>(other.FullOrbit)},
          OrbitSize{other.OrbitSize}, UncompressedItersInOrbit{other.UncompressedItersInOrbit},
          PeriodMaybeZero{other.PeriodMaybeZero}, OrbitXLow{other.OrbitXLow}, OrbitYLow{other.OrbitYLow},
          own{}, AllocHost{other.AllocHost}, m_Stream{other.m_Stream}
    {
    }

    // funny semantics, copy doesn't own the pointers.
    template <class Other>
    GPUPerturbSingleResults(const GPUPerturbSingleResults<IterType, Other, PExtras> &other)
    {
        FullOrbit = reinterpret_cast<const GPUReferenceIter<Type, PExtras> *>(other.FullOrbit);
        OrbitSize = other.OrbitSize;
        UncompressedItersInOrbit = other.UncompressedItersInOrbit;
        PeriodMaybeZero = other.PeriodMaybeZero;
        OrbitXLow = other.OrbitXLow;
        OrbitYLow = other.OrbitYLow;
        own = false;
        AllocHost = other.AllocHost;
        m_Stream = other.m_Stream;
    }

    uint32_t
    CheckValid() const
    {
        return err;
    }

    GPUPerturbSingleResults(GPUPerturbSingleResults &&other) = delete;
    GPUPerturbSingleResults &operator=(const GPUPerturbSingleResults &other) = delete;
    GPUPerturbSingleResults &operator=(GPUPerturbSingleResults &&other) = delete;

    ~GPUPerturbSingleResults()
    {
        if (own) {
            if (FullOrbit != nullptr) {
                if (!AllocHost) {
                    cudaFreeAsync((void *)FullOrbit, m_Stream);
                } else {
                    cudaFreeHost((void *)FullOrbit);
                }
            }
        }
    }

    // const GPUReferenceIter<T, PExtras>* GetFullOrbit() const {
    //     return m_FullOrbit;
    // }

    CUDA_CRAP
    IterType
    GetCountOrbitEntries() const
    {
        return UncompressedItersInOrbit;
    }

    CUDA_CRAP
    IterType
    GetPeriodMaybeZero() const
    {
        return PeriodMaybeZero;
    }

    CUDA_CRAP
    void
    GetIterRandom(IterType index, Type &x, Type &y) const
    {
        if constexpr (PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::Bad) {
            x = FullOrbit[index].x;
            y = FullOrbit[index].y;
        } else {
            FractalShark::CompressedOrbitCursor<IterType, Type> cursor;
            cursor.Seek(FullOrbit, OrbitSize, UncompressedItersInOrbit, index, OrbitXLow, OrbitYLow);
            x = cursor.zx;
            y = cursor.zy;
        }
    }

    struct SeqWorkspace : FractalShark::CompressedOrbitCursor<IterType, Type> {
        CUDA_CRAP
        SeqWorkspace(const GPUPerturbSingleResults &results, IterType start)
        {
            if constexpr (PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::Bad) {
                this->Index = start;
                this->zx = results.FullOrbit[start].x;
                this->zy = results.FullOrbit[start].y;
            } else {
                this->Seek(results.FullOrbit,
                           results.OrbitSize,
                           results.UncompressedItersInOrbit,
                           start,
                           results.OrbitXLow,
                           results.OrbitYLow);
            }
        }

        CUDA_CRAP
        SeqWorkspace() = default;
    };

    // Returns the value multiplied by two
    CUDA_CRAP
    void
    GetIterRandomX2(IterType index, Type &x, Type &y) const
    {
        GetIterRandom(index, x, y);
        x = x * Type{2};
        y = y * Type{2};
    }

    CUDA_CRAP
    void
    GetIterSeq(SeqWorkspace &workspace) const
    {
        if constexpr (PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::Bad) {
            ++workspace.Index;
            workspace.zx = FullOrbit[workspace.Index].x;
            workspace.zy = FullOrbit[workspace.Index].y;
        } else if constexpr (PExtras == PerturbExtras::SimpleCompression) {
            workspace.Advance(FullOrbit, OrbitSize, OrbitXLow, OrbitYLow);
        } else {
            // This is a bug, we should never get here
            workspace = {};
        }
    }

    CUDA_CRAP
    const GPUReferenceIter<Type, PExtras> *
    ScaledOnlyGetIter(IterType index) const
    {
        return &FullOrbit[index];
    }

private:
    const GPUReferenceIter<Type, PExtras> *__restrict__ FullOrbit;
    IterType OrbitSize;
    IterType UncompressedItersInOrbit;
    IterType PeriodMaybeZero;
    Type OrbitXLow;
    Type OrbitYLow;

    cudaError_t err;
    bool own;
    bool AllocHost;
    cudaStream_t m_Stream;
};
