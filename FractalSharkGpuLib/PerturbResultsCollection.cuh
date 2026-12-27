#pragma once
#include <tuple>

// Each type has a distinct slot. Keep orbit and LA generations independent and release
// orbit storage first, while the renderer still owns the stream used by cudaFreeAsync.
namespace FractalShark {

struct PerturbResultsCollection::InternalResults {
    template <class I, class T>
    using OrbitSlots =
        std::tuple<std::unique_ptr<GPUPerturbSingleResults<I, T, PerturbExtras::Disable>>,
                   std::unique_ptr<GPUPerturbSingleResults<I, T, PerturbExtras::Bad>>,
                   std::unique_ptr<GPUPerturbSingleResults<I, T, PerturbExtras::SimpleCompression>>>;

    template <class I>
    using Orbits = std::tuple<OrbitSlots<I, float>,
                              OrbitSlots<I, double>,
                              OrbitSlots<I, CudaDblflt<MattDblflt>>,
                              OrbitSlots<I, HDRFloat<float>>,
                              OrbitSlots<I, HDRFloat<double>>,
                              OrbitSlots<I, HDRFloat<CudaDblflt<MattDblflt>>>>;

    template <class I>
    using References = std::tuple<
        std::unique_ptr<GPU_LAReference<I, float, float>>,
        std::unique_ptr<GPU_LAReference<I, double, double>>,
        std::unique_ptr<GPU_LAReference<I, HDRFloat<float>, float>>,
        std::unique_ptr<GPU_LAReference<I, HDRFloat<double>, double>>,
        std::unique_ptr<GPU_LAReference<I, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>>>,
        std::unique_ptr<GPU_LAReference<I, HDRFloat<CudaDblflt<MattDblflt>>, CudaDblflt<MattDblflt>>>>;
    std::tuple<Orbits<uint32_t>, Orbits<uint64_t>> m_Orbits;
    std::tuple<References<uint32_t>, References<uint64_t>> m_References;
    std::unique_ptr<OrbitStorage::Blocks::Upload> m_Blocks;
    size_t m_GenerationNumber{};
    size_t m_LaGenerationNumber{};

    template <class I, class T, PerturbExtras Extras>
    auto &
    Orbit()
    {
        auto &slots = std::get<OrbitSlots<I, T>>(std::get<Orbits<I>>(m_Orbits));
        return std::get<std::unique_ptr<GPUPerturbSingleResults<I, T, Extras>>>(slots);
    }

    template <class I, class T, class S>
    auto &
    Reference()
    {
        return std::get<std::unique_ptr<GPU_LAReference<I, T, S>>>(
            std::get<References<I>>(m_References));
    }
    void
    Reset()
    {
        m_GenerationNumber = m_LaGenerationNumber = 0;
        m_Blocks.reset();
        m_Orbits = decltype(m_Orbits){};
        m_References = decltype(m_References){};
    }
};

PerturbResultsCollection::PerturbResultsCollection()
    : m_Results1(std::make_unique<InternalResults>()), m_Results2(std::make_unique<InternalResults>())
{
}
PerturbResultsCollection::~PerturbResultsCollection() { DeleteAll(); }
void
PerturbResultsCollection::DeleteAll()
{
    m_Results1->Reset();
    m_Results2->Reset();
}

void
PerturbResultsCollection::SetOrbitBlocks(size_t generation,
                                         std::unique_ptr<OrbitStorage::Blocks::Upload> orbit)
{
    m_Results1->m_Blocks = std::move(orbit);
    m_Results1->m_GenerationNumber = generation;
}

const OrbitStorage::Blocks::Upload *
PerturbResultsCollection::GetBlocks() const
{
    return m_Results1->m_Blocks.get();
}

size_t
PerturbResultsCollection::GetHostGenerationNumber1() const
{
    return m_Results1->m_GenerationNumber;
}
template <class I, class T, PerturbExtras E>
GPUPerturbSingleResults<I, T, E> *
PerturbResultsCollection::GetPtr1()
{
    return m_Results1->Orbit<I, T, E>().get();
}
template <class I, class T, PerturbExtras E>
void
PerturbResultsCollection::SetPtr1(size_t generation,
                                  std::unique_ptr<GPUPerturbSingleResults<I, T, E>> value)
{
    if (generation != GetHostGenerationNumber1()) {
        m_Results1->Orbit<I, T, E>() = std::move(value);
        m_Results1->m_GenerationNumber = generation;
    }
}

size_t
PerturbResultsCollection::GetHostLaGenerationNumber1() const
{
    return m_Results1->m_LaGenerationNumber;
}
template <class I, class T, class E>
GPU_LAReference<I, T, E> *
PerturbResultsCollection::GetLaReference1()
{
    return m_Results1->Reference<I, T, E>().get();
}
template <class I, class T, class E>
void
PerturbResultsCollection::SetLaReference1(size_t generation,
                                          std::unique_ptr<GPU_LAReference<I, T, E>> value)
{
    if (generation != GetHostLaGenerationNumber1()) {
        m_Results1->Reference<I, T, E>() = std::move(value);
        m_Results1->m_LaGenerationNumber = generation;
    }
}

size_t
PerturbResultsCollection::GetHostGenerationNumber2() const
{
    return m_Results2->m_GenerationNumber;
}
template <class I, class T, PerturbExtras E>
GPUPerturbSingleResults<I, T, E> *
PerturbResultsCollection::GetPtr2()
{
    return m_Results2->Orbit<I, T, E>().get();
}
template <class I, class T, PerturbExtras E>
void
PerturbResultsCollection::SetPtr2(size_t generation,
                                  std::unique_ptr<GPUPerturbSingleResults<I, T, E>> value)
{
    if (generation != GetHostGenerationNumber2()) {
        m_Results2->Orbit<I, T, E>() = std::move(value);
        m_Results2->m_GenerationNumber = generation;
    }
}

size_t
PerturbResultsCollection::GetHostLaGenerationNumber2() const
{
    return m_Results2->m_LaGenerationNumber;
}
template <class I, class T, class E>
GPU_LAReference<I, T, E> *
PerturbResultsCollection::GetLaReference2()
{
    return m_Results2->Reference<I, T, E>().get();
}

} // namespace FractalShark
