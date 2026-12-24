#pragma once

#include "BLA.h"
#include <vector>

namespace FractalShark {

template <typename IterType, class T, PerturbExtras PExtras> class BLAS;

template <typename IterType, class T, class GPUBLA_TYPE, int32_t LM2> class GPU_BLAS {
public:
    GPU_BLAS(const std::vector<std::vector<GPUBLA_TYPE>> &B, cudaStream_t stream);
    ~GPU_BLAS();

    GPU_BLAS(const GPU_BLAS &other);

    uint32_t CheckValid() const;

    GPU_BLAS(GPU_BLAS &&other) = delete;
    GPU_BLAS &operator=(const GPU_BLAS &other) = delete;
    GPU_BLAS &operator=(GPU_BLAS &&other) = delete;

#ifdef __CUDA_ARCH__
    CUDA_CRAP const GPUBLA_TYPE *LookupBackwards(const GPUBLA_TYPE *__restrict__ *altB,
                                                 /*T* curBR2,*/
                                                 // const GPUBLA_TYPE * __restrict__ nullBla,
                                                 IterType m,
                                                 T z2) const;
#endif

    static constexpr size_t m_NumLevels = LM2 + 2;

    CUDA_CRAP GPUBLA_TYPE **
    GetB() const
    {
        return m_B;
    }

protected:
    GPUBLA_TYPE *m_BMem;
    GPUBLA_TYPE **m_B;

    static constexpr size_t BLA_STARTING_LEVEL = 3;
    static constexpr size_t m_FirstLevel = BLA_STARTING_LEVEL - 1;

    cudaError_t m_Err;

    cudaStream_t m_Stream;

    const bool m_Owned;
};

} // namespace FractalShark
