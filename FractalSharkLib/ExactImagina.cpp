#include "stdafx.h"
#include "ExactImagina.h"

#include "Crc64Ecma.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <istream>
#include <limits>
#include <ostream>
#include <streambuf>
#include <vector>

namespace FractalShark::ExactImagina {
namespace {

// All fields, including the predictor streams, consist of little-endian
// 64-bit words. No C++ struct layouts, pointers or native cache headers.
static_assert(std::endian::native == std::endian::little && sizeof(mp_limb_t) == 8);
constexpr uint64_t BlockMagic = 0x544942524f534646ULL;  // "FFSORBIT"
constexpr uint64_t FooterMagic = 0x444e455846534646ULL; // "FFSFXEND"
constexpr uint64_t Version = 1;
constexpr uint64_t Extended = 1, Single = 2, WideCounters = 4, Paired = 8;
constexpr size_t ChunkBytes = 1 << 20;

// Hash bytes as they actually cross the stream boundary. This permits a
// single sequential pass over each large stream, including the Imagina
// preview, without seeking back to patch offsets in already hashed data.
class CheckedBuffer final : public std::streambuf {
public:
    explicit CheckedBuffer(std::streambuf *source) : m_Source(source) {}

    uint64_t
    Size() const
    {
        return m_Size;
    }
    uint64_t
    Checksum() const
    {
        return m_Checksum;
    }

private:
    std::streamsize
    Account(const char *data, std::streamsize bytes)
    {
        if (bytes > 0) {
            m_Size += static_cast<uint64_t>(bytes);
            m_Checksum = Crc64Ecma::Update(m_Checksum, data, static_cast<size_t>(bytes));
        }
        return bytes;
    }

    std::streamsize
    xsputn(const char *data, std::streamsize bytes) override
    {
        return Account(data, m_Source->sputn(data, bytes));
    }
    std::streamsize
    xsgetn(char *data, std::streamsize bytes) override
    {
        return Account(data, m_Source->sgetn(data, bytes));
    }
    int_type
    overflow(int_type ch) override
    {
        if (traits_type::eq_int_type(ch, traits_type::eof()))
            return traits_type::not_eof(ch);
        const char c = traits_type::to_char_type(ch);
        return xsputn(&c, 1) == 1 ? ch : traits_type::eof();
    }
    int
    sync() override
    {
        return m_Source->pubsync();
    }

    std::streambuf *m_Source;
    uint64_t m_Size{}, m_Checksum{};
};

void
Put(std::ostream &out, uint64_t word)
{
    out.write(reinterpret_cast<const char *>(&word), sizeof(word));
}

uint64_t
Get(std::istream &in)
{
    uint64_t word{};
    if (!in.read(reinterpret_cast<char *>(&word), sizeof(word)))
        throw FractalSharkSeriousException("Incomplete exact Imagina file");
    return word;
}

void
WriteWords(std::ostream &out, const uint64_t *words, uint64_t count)
{
    constexpr uint64_t chunk = ChunkBytes / sizeof(uint64_t);
    while (count) {
        const auto n = std::min(chunk, count);
        if (!out.write(reinterpret_cast<const char *>(words),
                       static_cast<std::streamsize>(n * sizeof(uint64_t))))
            throw FractalSharkSeriousException("Failed to write exact Imagina data");
        count -= n;
        words += n;
    }
}

// Unlike Imagina's location encoding, these records retain the precision
// of each individual number. The exponent is in base 2^64 and the signed
// limb count includes any low-order guard limb used by MPIR/GMP.
void
WriteCoordinate(std::ostream &out, const HighPrecision &coordinate)
{
    const auto *value = *coordinate.backendRaw();
    Put(out, coordinate.precisionInBits());
    Put(out, static_cast<uint64_t>(value->_mp_exp));
    Put(out, static_cast<uint64_t>(value->_mp_size));
    out.write(reinterpret_cast<const char *>(value->_mp_d),
              static_cast<std::streamsize>(std::abs(value->_mp_size)) * sizeof(mp_limb_t));
}

void
ReadCoordinate(std::istream &in, HighPrecision &coordinate)
{
    const auto precision = Get(in);
    const auto exponent = std::bit_cast<int64_t>(Get(in));
    const auto size = std::bit_cast<int64_t>(Get(in));
    constexpr int64_t maxExponent = static_cast<int64_t>(FractalLimits::MaxPrecisionBits);
    if (!precision || precision > FractalLimits::MaxPrecisionBits || precision % 64 ||
        exponent < -maxExponent || exponent > maxExponent)
        throw FractalSharkSeriousException("Invalid exact Imagina coordinate precision or exponent");
    coordinate.precisionInBits(precision);
    auto *value = coordinate.backend();
    const int64_t capacity = static_cast<int64_t>(value->_mp_prec) + 1;
    if (size < -capacity || size > capacity)
        throw FractalSharkSeriousException("Invalid exact Imagina coordinate size");
    const auto limbs = std::abs(size);
    if (!in.read(reinterpret_cast<char *>(value->_mp_d),
                 static_cast<std::streamsize>(limbs * sizeof(mp_limb_t))) ||
        (limbs && !value->_mp_d[limbs - 1]))
        throw FractalSharkSeriousException("Invalid exact Imagina coordinate data");
    value->_mp_exp = static_cast<decltype(value->_mp_exp)>(exponent);
    value->_mp_size = static_cast<decltype(value->_mp_size)>(size);
}

void
Validate(const Metadata &info, const OrbitStorage::Blocks::View &view)
{
    const uint64_t limit = info.WideCounters ? INT64_MAX - 1 : INT32_MAX - 1;
    constexpr int64_t maxDepth = static_cast<int64_t>(FractalLimits::MaxPrecisionBits);
    if (!info.Precision || info.Precision > FractalLimits::MaxPrecisionBits || !info.Limit ||
        info.Limit > limit || !info.ReferenceLimit || info.ReferenceLimit > limit || view.Count < 2 ||
        view.Count > info.ReferenceLimit + 1 || info.Period > view.Count ||
        (view.Single && info.Paired) || !(info.MinX < info.MaxX && info.MinY < info.MaxY) ||
        !std::isfinite(info.Radius.getMantissa()) || !(info.Radius.getMantissa() > 0) ||
        info.Radius.getExp() < -maxDepth || info.Radius.getExp() > maxDepth)
        throw FractalSharkSeriousException("Invalid exact Imagina reference limits, radius or viewport");
    if (!OrbitStorage::IsPacked(view.Settings.Method))
        throw FractalSharkSeriousException("Unsupported exact Imagina predictor");
}

// Keep the v1 extension independent of runtime enum ordering. Tag 1 was
// reserved for a development format and has never been a valid exact file.
uint64_t
EncodeMethod(OrbitStorage::Mode method)
{
    switch (method) {
        case OrbitStorage::Mode::LosslessFma:
            return 0;
        case OrbitStorage::Mode::LosslessFixedBitmap:
            return 2;
        case OrbitStorage::Mode::LosslessFmaBitmap:
            return 3;
        default:
            throw FractalSharkSeriousException("Unsupported exact Imagina predictor");
    }
}

OrbitStorage::Mode
DecodeMethod(uint64_t tag)
{
    switch (tag) {
        case 0:
            return OrbitStorage::Mode::LosslessFma;
        case 2:
            return OrbitStorage::Mode::LosslessFixedBitmap;
        case 3:
            return OrbitStorage::Mode::LosslessFmaBitmap;
        default:
            throw FractalSharkSeriousException("Unsupported exact Imagina predictor");
    }
}
} // namespace

void
Write(std::ostream &file,
      const Metadata &info,
      const OrbitStorage::Blocks::View &view,
      const std::function<void(std::ostream &)> &writePrefix)
{
    Validate(info, view);
    CheckedBuffer buffer(file.rdbuf());
    std::ostream out(&buffer);
    writePrefix(out);
    if (!out)
        throw FractalSharkSeriousException("Could not write the Imagina preview");
    const auto offset = buffer.Size();
    Put(out, BlockMagic);
    Put(out, Version);
    Put(out,
        (view.Extended ? Extended : 0) | (view.Single ? Single : 0) |
            (info.WideCounters ? WideCounters : 0) | (info.Paired ? Paired : 0));
    Put(out, info.Precision);
    Put(out, info.Limit);
    Put(out, info.ReferenceLimit);
    Put(out, info.Period);
    Put(out, OrbitStorage::Blocks::Bits(info.Radius.getMantissa()));
    Put(out, static_cast<uint64_t>(info.Radius.getExp()));
    Put(out, EncodeMethod(view.Settings.Method));
    Put(out, view.Settings.BlockSize);
    Put(out, view.Count);
    Put(out, view.PhysicalCount);
    Put(out, view.SpanCount);
    Put(out, view.WordCount());
    Put(out, OrbitStorage::Blocks::Bits(view.C.X));
    Put(out, OrbitStorage::Blocks::Bits(view.C.Y));
    Put(out, static_cast<uint64_t>(view.C.FixedX));
    Put(out, static_cast<uint64_t>(view.C.FixedY));
    for (const auto *coordinate : {&info.X, &info.Y, &info.MinX, &info.MinY, &info.MaxX, &info.MaxY})
        WriteCoordinate(out, *coordinate);
    WriteWords(out, view.Words, view.WordCount());
    WriteWords(out, view.Offsets, view.Blocks() + 1);
    WriteWords(out, view.Spans, view.SpanCount * 2);
    const auto bytes = buffer.Size() - offset;
    Put(out, FooterMagic);
    Put(out, offset);
    Put(out, bytes);
    Put(out, buffer.Checksum());
    if (!out)
        throw FractalSharkSeriousException("Could not complete the exact Imagina footer");
}

std::unique_ptr<Recovery>
TryRead(std::istream &file,
        const Imagina::IMFileHeader &header,
        OrbitStorage::Dictionary upload,
        const std::wstring &scratch)
{
    file.seekg(0, std::ios::end);
    const std::streamoff end = file.tellg();
    if (end < static_cast<std::streamoff>(FooterBytes))
        throw FractalSharkSeriousException("Incomplete Imagina header");
    const uint64_t footer = static_cast<uint64_t>(end) - FooterBytes;
    file.seekg(static_cast<std::streamoff>(footer));
    const auto magic = Get(file);
    if (header.Reserved != Marker && magic != FooterMagic) {
        file.seekg(sizeof(header));
        return nullptr;
    }
    const auto offset = Get(file);
    const auto length = Get(file);
    const auto checksum = Get(file);
    if (header.Reserved != Marker || magic != FooterMagic || header.Magic != Imagina::IMMagicNumber ||
        header.LocationOffset != sizeof(header) || header.ReferenceOffset <= header.LocationOffset ||
        header.ReferenceOffset >= offset || offset > footer || length != footer - offset)
        throw FractalSharkSeriousException("Damaged or incomplete exact Imagina header or footer");

    // Traverse the preview for integrity only. Never construct its decoded
    // reference, which can be much larger than the packed extension.
    file.seekg(0);
    CheckedBuffer buffer(file.rdbuf());
    std::istream in(&buffer);
    std::vector<char> discard(ChunkBytes);
    while (buffer.Size() < offset) {
        const auto n = std::min<uint64_t>(offset - buffer.Size(), discard.size());
        if (!in.read(discard.data(), static_cast<std::streamsize>(n)))
            throw FractalSharkSeriousException("Truncated Imagina preview");
    }
    if (Get(in) != BlockMagic || Get(in) != Version)
        throw FractalSharkSeriousException("Unsupported exact Imagina extension or version");
    auto result = std::make_unique<Recovery>();
    auto &info = result->Info;
    OrbitStorage::Blocks::View view{};
    const auto flags = Get(in);
    if (flags & ~(Extended | Single | WideCounters | Paired))
        throw FractalSharkSeriousException("Unsupported exact Imagina flags");
    view.Extended = (flags & Extended) != 0;
    view.Single = (flags & Single) != 0;
    info.WideCounters = (flags & WideCounters) != 0;
    info.Paired = (flags & Paired) != 0;
    info.Precision = Get(in);
    info.Limit = Get(in);
    info.ReferenceLimit = Get(in);
    info.Period = Get(in);
    info.Radius.setMantissa(OrbitStorage::Blocks::Number(Get(in)));
    info.Radius.setExp(std::bit_cast<int64_t>(Get(in)));
    const auto method = Get(in);
    const auto blockSize = Get(in);
    if (blockSize > UINT32_MAX)
        throw FractalSharkSeriousException("Unsupported exact Imagina packing");
    view.Settings = {DecodeMethod(method), upload, static_cast<uint32_t>(blockSize)};
    view.Count = Get(in);
    view.PhysicalCount = Get(in);
    view.SpanCount = Get(in);
    const auto words = Get(in);
    view.C.X = OrbitStorage::Blocks::Number(Get(in));
    view.C.Y = OrbitStorage::Blocks::Number(Get(in));
    view.C.FixedX = std::bit_cast<int64_t>(Get(in));
    view.C.FixedY = std::bit_cast<int64_t>(Get(in));
    for (auto *coordinate : {&info.X, &info.Y, &info.MinX, &info.MinY, &info.MaxX, &info.MaxY})
        ReadCoordinate(in, *coordinate);
    Validate(info, view);
    if (buffer.Size() > footer)
        throw FractalSharkSeriousException("Truncated exact Imagina metadata");
    result->Packed =
        OrbitStorage::Blocks::Orbit::ReadPacked(in, view, words, footer - buffer.Size(), scratch);
    if (buffer.Size() != footer || Get(in) != magic || Get(in) != offset || Get(in) != length ||
        buffer.Checksum() != checksum)
        throw FractalSharkSeriousException("Exact Imagina checksum mismatch");
    OrbitStorage::Blocks::Cursor cursor{};
    const auto zero = result->Packed->Read(cursor, 0);
    const auto expected =
        view.Extended ? OrbitStorage::Blocks::Sample::Capture(HDRFloat<double>{}, HDRFloat<double>{})
                      : OrbitStorage::Blocks::Sample{};
    if (!(zero == expected))
        throw FractalSharkSeriousException("Invalid initial sample in exact Imagina reference");
    return result;
}

} // namespace FractalShark::ExactImagina
