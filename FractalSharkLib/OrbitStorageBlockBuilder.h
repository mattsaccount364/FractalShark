#pragma once

#include "OrbitStorageLosslessBlocks.h"
#include "Vectors.h"

#include <iosfwd>
#include <memory>
#include <string>

namespace FractalShark::OrbitStorage::Blocks {

// Single-writer while building, immutable after Seal. The decoded storage type
// matches the producer. Paired kernels use a binary64 source. Conversion happens only
// after all word corrections have been applied.
class Orbit {
public:
    Orbit(Options options,
          bool extended,
          bool single,
          const HighPrecision &cx,
          const HighPrecision &cy,
          AddPointOptions storage,
          const std::wstring &filename);
    ~Orbit();

    void Append(Sample sample);
    void Seal();
    Sample Read(Cursor &cursor, uint64_t index) const;
    const View &GetView() const;
    const Options &
    GetOptions() const
    {
        return m_View.Settings;
    }
    uint64_t
    Count() const
    {
        return m_View.Count;
    }
    uint64_t
    PhysicalCount() const
    {
        return m_View.PhysicalCount;
    }

    // Native caches are one .FullOrbit file. Imagina's waypoint stream never
    // contains these headers or blocks.
    void WriteMetadata(std::ostream &out) const;
    static std::unique_ptr<Orbit> Open(
        std::istream &in, bool extended, bool single, uint64_t count, const std::wstring &filename);
    // Read interchange streams into a single temporary mapping. The count
    // of bytes remaining in the checked file bounds all size calculations.
    static std::unique_ptr<Orbit> ReadPacked(
        std::istream &in, View metadata, uint64_t words, uint64_t bytes, const std::wstring &filename);
    std::unique_ptr<Orbit> Copy(AddPointOptions storage, const std::wstring &filename) const;

private:
    struct Scratch;
    Orbit(AddPointOptions storage, const std::wstring &filename);

    void Map(uint64_t logical, uint64_t physical);
    void Emit(uint64_t logical, Sample sample);
    void ResolvePending(uint32_t keep);
    void FlushBlock();
    template <class F> bool PackBlock();
    Sample ReadPhysical(Cursor &cursor, uint64_t physical) const;
    void JoinStreams();
    bool BindStreams(uint64_t words);
    bool Validate() const;

    View m_View{};
    GrowableVector<uint64_t> m_Words;
    GrowableVector<uint64_t> m_Offsets;
    GrowableVector<uint64_t> m_Spans;
    std::unique_ptr<Scratch> m_Scratch;
};

} // namespace FractalShark::OrbitStorage::Blocks
