#pragma once

////////////////////////////////////////////////////////////////////////////////////////
// Bilinear approximation
////////////////////////////////////////////////////////////////////////////////////////

namespace FractalShark {

template <class T> BLA<T>::BLA() : r2(0), Ax(0), Ay(0), Bx(0), By(0), l(0) {}

template <class T>
CUDA_CRAP
BLA<T>::BLA(T r2, T RealA, T ImagA, T RealB, T ImagB, int l)
    : r2(r2), Ax(RealA), Ay(ImagA), Bx(RealB), By(ImagB), l(l)
{
    // HdrReduce(this->Ax);
    // HdrReduce(this->Ay);
    // HdrReduce(this->Bx);
    // HdrReduce(this->By);
    // HdrReduce(this->r2);
}

template <class T>
CUDA_CRAP void
BLA<T>::getValue(T &RealDeltaSubN,
                 T &ImagDeltaSubN,
                 const T &RealDeltaSub0,
                 const T &ImagDeltaSub0) const
{

    // T zxn = Ax * zx - Ay * zy + Bx * cx - By * cy;
    // T zyn = Ax * zy + Ay * zx + Bx * cy + By * cx;
    T NewRealValue = Ax * RealDeltaSubN - Ay * ImagDeltaSubN + Bx * RealDeltaSub0 - By * ImagDeltaSub0;
    T NewImagValue = Ax * ImagDeltaSubN + Ay * RealDeltaSubN + Bx * ImagDeltaSub0 + By * RealDeltaSub0;
    RealDeltaSubN = NewRealValue;
    // HdrReduce(RealDeltaSubN);

    ImagDeltaSubN = NewImagValue;
    // HdrReduce(ImagDeltaSubN);
}

template <class T>
CUDA_CRAP T
BLA<T>::hypotA() const
{
    auto ret = HdrSqrt<T>(Ax * Ax + Ay * Ay);
    HdrReduce(ret);
    return ret;
}

template <class T>
CUDA_CRAP T
BLA<T>::hypotB() const
{
    auto ret = HdrSqrt<T>(Bx * Bx + By * By);
    HdrReduce(ret);
    return ret;
}

template <class T>
CUDA_CRAP BLA<T>
BLA<T>::getGenericStep(T r2, T RealA, T ImagA, T RealB, T ImagB, int l)
{
    return BLA(r2, RealA, ImagA, RealB, ImagB, l);
}

// A = y.A * x.A
template <class T>
CUDA_CRAP void
BLA<T>::getNewA(const BLA &x, const BLA &y, T &RealValue, T &ImagValue)
{
    RealValue = y.Ax * x.Ax - y.Ay * x.Ay;
    HdrReduce(RealValue);

    ImagValue = y.Ax * x.Ay + y.Ay * x.Ax;
    HdrReduce(ImagValue);
}

// B = y.A * x.B + y.B
template <class T>
CUDA_CRAP void
BLA<T>::getNewB(const BLA &x, const BLA &y, T &RealValue, T &ImagValue)
{
    T xBx = x.Bx;
    T xBy = x.By;
    RealValue = y.Ax * xBx - y.Ay * xBy + y.Bx;
    HdrReduce(RealValue);

    ImagValue = y.Ax * xBy + y.Ay * xBx + y.By;
    HdrReduce(ImagValue);
}

template <class T>
CUDA_CRAP int
BLA<T>::getL() const
{
    return l;
}

template <class T>
CUDA_CRAP T
BLA<T>::getR2() const
{
    return r2;
}

template <class T>
CUDA_CRAP const T *
BLA<T>::getR2Addr() const
{
    return &r2;
}

template class BLA<float>;
template class BLA<double>;
template class BLA<HDRFloat<float>>;
template class BLA<HDRFloat<double>>;

#ifndef BLA_CUH_HOST_ONLY

////////////////////////////////////////////////////////////////////////////////////////
// Bilinear approximation.  GPU copy.
////////////////////////////////////////////////////////////////////////////////////////

template <typename IterType, class T>
GPU_BLAS<IterType, T>::GPU_BLAS(const std::vector<std::vector<BLA<T>>> &levels, cudaStream_t stream)
    : m_Stream(stream), m_Owned(true)
{
    if (levels.size() > GpuBlaMaxLevels) {
        m_Err = cudaErrorNotSupported;
        return;
    }
    // The final level has zero radius. If there are no usable levels below
    // it the kernel can still run the ordinary scalar perturbation loop.
    if (levels.size() <= BLAS<IterType, T>::m_FirstLevel + 1)
        return;

    m_LevelCount = static_cast<uint32_t>(levels.size());
    m_Err = cudaMallocAsync(&m_B, m_LevelCount * sizeof(BLA<T> *), stream);
    if (m_Err != cudaSuccess)
        return;

    size_t total = 0;
    for (const auto &level : levels)
        total += sizeof(BLA<T>) * level.size();
    m_Err = cudaMallocAsync(&m_BMem, total, stream);
    if (m_Err != cudaSuccess)
        return;

    // The pointer directory and all rows use the renderer stream so they
    // remain valid until the kernel has consumed the last level.
    std::vector<BLA<T> *> directory(m_LevelCount);
    size_t offset = 0;
    for (size_t i = 0; i < levels.size(); ++i) {
        const auto &level = levels[i];
        if (level.empty())
            continue;
        directory[i] = m_BMem + offset;
        offset += level.size();
        m_Err = cudaMemcpyAsync(
            directory[i], level.data(), sizeof(BLA<T>) * level.size(), cudaMemcpyDefault, stream);
        if (m_Err != cudaSuccess)
            return;
    }
    m_Err = cudaMemcpyAsync(
        m_B, directory.data(), m_LevelCount * sizeof(BLA<T> *), cudaMemcpyDefault, stream);
}

template <typename IterType, class T> GPU_BLAS<IterType, T>::~GPU_BLAS()
{
    if (m_Owned) {
        if (m_BMem != nullptr)
            cudaFreeAsync(m_BMem, m_Stream);
        if (m_B != nullptr)
            cudaFreeAsync(m_B, m_Stream);
    }
}

template <typename IterType, class T>
GPU_BLAS<IterType, T>::GPU_BLAS(const GPU_BLAS &other)
    : m_BMem(other.m_BMem), m_B(other.m_B), m_LevelCount(other.m_LevelCount), m_Err(other.m_Err),
      m_Stream(other.m_Stream), m_Owned(false)
{
}

#ifdef __CUDA_ARCH__
template <typename IterType, class T>
CUDA_CRAP const BLA<T> *
GPU_BLAS<IterType, T>::LookupBackwards(const BLA<T> *__restrict__ *levels,
                                       IterType cursor,
                                       T deltaSquared) const
{
    // The directory is capped at 32 levels, even for 64-bit iteration counters.
    // The first eligible cursor (1) is aligned at every level, with row index
    // zero. Handle it explicitly to avoid shifting a 32-bit value by 32.
    const auto k = static_cast<uint32_t>(cursor - 1);
    const int zeros = __clz(__brev(k));
    auto index = k == 0 ? 0u : k >> zeros;
    const int last = static_cast<int>(m_LevelCount) - 2;
    for (int level = zeros < last ? zeros : last; level >= BLAS<IterType, T>::m_FirstLevel; --level) {
        const auto *row = &levels[level][index];
        if (HdrCompareToBothPositiveReducedLT(deltaSquared, row->getR2()))
            return row;
        index <<= 1;
    }
    return nullptr;
}
#endif
#endif // BLA_CUH_HOST_ONLY

} // namespace FractalShark
