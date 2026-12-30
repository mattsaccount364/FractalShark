#include "stdafx.h"
#include "RefOrbit/RefOrbitBlockStore.h"

#include "RefOrbit/RefOrbitPublication.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <istream>
#include <ostream>

namespace FractalShark {
namespace {
constexpr uint32_t PrefixLength = 256;
// With |x|, |y| and |c| at most 2^511, even 2*x*y + c stays finite
// in binary64. The last few escaping samples can exceed radius two and
// should not force an entire otherwise predictable block to literals.
constexpr double MaxPredictiveMagnitude = 0x1p511;

// GrowableVector normally grows by 256 MiB. These are three independent
// streams, two of which can be tiny even on very large orbits.
void
Push(GrowableVector<uint64_t> &stream, uint64_t word)
{
    const auto capacity = stream.GetCapacity();
    if (capacity == stream.GetSize()) {
        constexpr size_t initial = 1024;
        constexpr size_t maxGrowth = 1024 * 1024;
        stream.MutableReserveKeepFileSize(capacity + std::clamp(capacity, initial, maxGrowth));
    }
    stream.PushBack(word);
}

AddPointOptions
ScratchStorage(AddPointOptions storage)
{
    return storage == AddPointOptions::DontSave ? storage : AddPointOptions::EnableWithoutSave;
}

// Round c directly onto the fixed predictor grid. Rounding a double c a
// second time would throw away the guard bits that make the bitmap useful.
int64_t
FixedCenter(const HighPrecision &coordinate)
{
    const auto *value = *coordinate.backendRaw();
    const auto leading = RefOrbitPublication::ReadLeadingBits(value);
    if (!leading.Window || leading.Exponent < -static_cast<int>(RefOrbitFixedFractionBits) ||
        leading.Exponent > 2)
        return 0;
    const int shift =
        64 - static_cast<int>(RefOrbitFixedFractionBits) - static_cast<int>(leading.Exponent);
    const auto units = (shift == 64 ? 0 : leading.Window >> shift) +
                       RefOrbitPublication::RoundUp(value, leading, shift);
    return static_cast<int64_t>(value->_mp_size < 0 ? uint64_t{0} - units : units);
}

template <class F>
F
SourceNumber(double value)
{
    if constexpr (std::is_same_v<F, float>)
        return RestoreRefOrbitFloat(value);
    else
        return value;
}

// Establish the normalization with the first nonzero component. Zeros
// have a separate convention and cannot select a block's mantissa range.
template <class F>
bool
Fold(F &value, int32_t exponent, bool extended, int &normalization)
{
    const auto bits = RefOrbitWordBits(value);
    if (extended) {
        if (!(bits & ~RefOrbitWordFormat<F>::SignBit))
            return exponent == GenericHdrBase<F>::MIN_BIG_EXPONENT();
        const int field = static_cast<int>((bits & ~RefOrbitWordFormat<F>::SignBit) >>
                                           RefOrbitWordFormat<F>::FractionWidth);
        const int shift = RefOrbitWordFormat<F>::Bias - field;
        if ((shift != 0 && shift != 1) || (normalization >= 0 && shift != normalization))
            return false;
        normalization = shift;
        // Leave the subnormal and special exponent fields to literal blocks.
        const auto folded = static_cast<int64_t>(exponent) + field;
        if (folded < 1 || folded > 2 * RefOrbitWordFormat<F>::Bias)
            return false;
        value = RefOrbitWordFormat<F>::Decode(
            (bits & (RefOrbitWordFormat<F>::SignBit | RefOrbitWordFormat<F>::FractionMask)) |
            (static_cast<typename RefOrbitWordFormat<F>::Word>(folded)
             << RefOrbitWordFormat<F>::FractionWidth));
    }
    constexpr F maxValue = std::is_same_v<F, float> ? F{0x1p63} : static_cast<F>(MaxPredictiveMagnitude);
    return (RefOrbitWordBits(value) & ~RefOrbitWordFormat<F>::SignBit) <= RefOrbitWordBits(maxValue);
}

template <class F>
bool
FoldSample(const RefOrbitSampleWords &source,
           bool extended,
           int &normalization,
           RefOrbitDecodedSample<F> &sample)
{
    sample.X = SourceNumber<F>(source.X);
    sample.Y = SourceNumber<F>(source.Y);
    return Fold(sample.X, source.Ex, extended, normalization) &&
           Fold(sample.Y, source.Ey, extended, normalization);
}

template <class F>
void
SetCenter(RefOrbitBlockView &view, const RefOrbitSampleWords &sample)
{
    int normalization = -1;
    RefOrbitDecodedSample<F> center;
    if (FoldSample(sample, view.Extended, normalization, center)) {
        view.C.X = center.X;
        view.C.Y = center.Y;
        if constexpr (std::is_same_v<F, float>) {
            view.C.SingleX = center.X;
            view.C.SingleY = center.Y;
        }
    }
}
} // namespace

struct RefOrbitBlockStore::Scratch {
    std::array<RefOrbitSampleWords, MaxRefOrbitBlockSize> Tail{};
    uint32_t Used{};

    // Delay a possible prefix match until it pays for a span. Pending values
    // are identical to Prefix[0..Pending), so they need no other storage.
    std::array<RefOrbitSampleWords, PrefixLength> Prefix{};
    std::array<uint32_t, PrefixLength> Border{};
    uint32_t Pending{};
    uint64_t Source{}, Limit{};
    RefOrbitSpanCursor SourcePosition{};
    RefOrbitHostBlockCursor SourceCursor{};
};

RefOrbitBlockStore::RefOrbitBlockStore(AddPointOptions storage, const std::wstring &filename)
    : m_Words(storage, filename.c_str()),
      m_Offsets(ScratchStorage(storage), (filename + L".offsets").c_str()),
      m_Spans(ScratchStorage(storage), (filename + L".spans").c_str())
{
}

RefOrbitBlockStore::RefOrbitBlockStore(RefOrbitStorageOptions options,
                                       bool extended,
                                       bool single,
                                       const HighPrecision &cx,
                                       const HighPrecision &cy,
                                       AddPointOptions storage,
                                       const std::wstring &filename)
    : RefOrbitBlockStore(storage, filename)
{
    if (!ValidRefOrbitBlockOptions(options))
        throw FractalSharkSeriousException("Invalid lossless reference settings");
    m_View.Settings = options;
    m_View.Extended = extended;
    m_View.Single = single;
    if (options.Method == RefOrbitStorageMode::LosslessFixedBitmap) {
        m_View.C.FixedX = FixedCenter(cx);
        m_View.C.FixedY = FixedCenter(cy);
    }
    m_Scratch = std::make_unique<Scratch>();
    Push(m_Offsets, 0);
    m_View.Offsets = m_Offsets.GetData();
}

RefOrbitBlockStore::~RefOrbitBlockStore() = default;

void
RefOrbitBlockStore::Map(uint64_t logical, uint64_t physical)
{
    if (m_Spans.GetSize() == 0) {
        if (logical == physical)
            return;
        Push(m_Spans, 0);
        Push(m_Spans, 0);
    }
    const auto last = m_Spans.GetSize() - 2;
    if (physical == m_Spans[last + 1] + (logical - m_Spans[last]))
        return;
    Push(m_Spans, logical);
    Push(m_Spans, physical);
    m_View.Spans = m_Spans.GetData();
    m_View.SpanCount = m_Spans.GetSize() / 2;
}

void
RefOrbitBlockStore::Emit(uint64_t logical, RefOrbitSampleWords sample)
{
    Map(logical, m_View.PhysicalCount++);
    auto &scratch = *m_Scratch;
    scratch.Tail[scratch.Used++] = sample;
    if (scratch.Used == m_View.Settings.BlockSize)
        FlushBlock();
}

void
RefOrbitBlockStore::ResolvePending(uint32_t keep)
{
    auto &scratch = *m_Scratch;
    const auto start = m_View.Count - scratch.Pending;
    for (uint32_t i = 0; i < scratch.Pending - keep; ++i)
        Emit(start + i, scratch.Prefix[i]);
    scratch.Pending = keep;
}

void
RefOrbitBlockStore::Append(RefOrbitSampleWords sample)
{
    if (!m_Scratch)
        throw FractalSharkSeriousException("Appending to a sealed lossless reference");
    auto &scratch = *m_Scratch;
    const auto index = m_View.Count;
    if (index <= PrefixLength) {
        if (index) {
            const auto i = index - 1;
            scratch.Prefix[i] = sample;
            if (i) {
                // Failure links retain an overlapping, later prefix candidate
                // when a shorter false match ends.
                auto border = scratch.Border[i - 1];
                while (border && !(sample == scratch.Prefix[border]))
                    border = scratch.Border[border - 1];
                scratch.Border[i] = border + (sample == scratch.Prefix[border]);
            } else {
                if (m_View.Single)
                    SetCenter<float>(m_View, sample);
                else
                    SetCenter<double>(m_View, sample);
            }
        }
        Emit(index, sample);
        ++m_View.Count;
        return;
    }

    // A later match may run through previously shared ranges. Resolve each
    // source to its physical index immediately. No recursion or hash matches
    // enter the published map, and no comparison depends on future samples.
    if (scratch.Source < scratch.Limit) {
        auto &position = scratch.SourcePosition;
        if (scratch.Source == PrefixLength + 1)
            position.Seek(m_View, scratch.Source);
        else
            position.Advance(m_View);
        if (sample == ReadPhysical(scratch.SourceCursor, position.Physical)) {
            Map(index, position.Physical);
            ++scratch.Source;
            ++m_View.Count;
            return;
        }
        scratch.Limit = 0;
    }

    while (scratch.Pending && !(sample == scratch.Prefix[scratch.Pending]))
        ResolvePending(scratch.Border[scratch.Pending - 1]);
    if (sample == scratch.Prefix[scratch.Pending]) {
        if (++scratch.Pending == PrefixLength) {
            const auto start = index + 1 - PrefixLength;
            Map(start, 1);
            scratch.Source = PrefixLength + 1;
            scratch.Limit = start;
            scratch.Pending = 0;
        }
    } else {
        Emit(index, sample);
    }
    ++m_View.Count;
}

template <class F>
bool
RefOrbitBlockStore::PackBlock()
{
    auto &scratch = *m_Scratch;
    const auto settings = m_View.Settings;
    const auto method = settings.Method;
    // Even the most expensive transition needs only 3 control bytes and
    // 2 literal words. The header occupies at most 4 words.
    std::array<uint64_t, 3 * MaxRefOrbitBlockSize + 4> buffer{};
    auto tail = buffer.size();
    auto *bytes = reinterpret_cast<uint8_t *>(buffer.data());
    constexpr auto pairWords = RefOrbitWordFormat<F>::PairWords;
    size_t next = (pairWords + RefOrbitMaskWords(method, settings.BlockSize)) * sizeof(uint64_t);
    int normalization = -1;
    RefOrbitDecodedSample<F> first;
    if (!FoldSample(scratch.Tail.front(), m_View.Extended, normalization, first))
        return false;
    RefOrbitWordFormat<F>::StorePair(buffer.data(), first.X, first.Y);
    RefOrbitBlockPredictor<F> state;
    state.Start(first.X, first.Y, method);
    for (uint32_t i = 1; i < scratch.Used; ++i) {
        RefOrbitDecodedSample<F> sample;
        if (!FoldSample(scratch.Tail[i], m_View.Extended, normalization, sample))
            return false;
        state.Predict(m_View.C, method);
        // Subtraction and both signed range checks wrap at the source width.
        const auto dx = RefOrbitWordBits(sample.X) - RefOrbitWordBits(state.X);
        const auto dy = RefOrbitWordBits(sample.Y) - RefOrbitWordBits(state.Y);
        if (RefOrbitHasCorrectionMask(method)) {
            if (!(dx | dy))
                continue;
            buffer[pairWords + (i - 1) / 64] |= uint64_t{1} << ((i - 1) % 64);
        }
        state.Correct(sample.X, sample.Y, method);
        // Adding the sign bias modulo 2^64 tests both bounds at once.
        const auto small = static_cast<uint8_t>((dx & 15) | (dy << 4));
        if (dx + 8 < 16 && dy + 8 < 16 && small != RefOrbitWideCorrection) {
            bytes[next++] = small;
            continue;
        }
        bytes[next++] = RefOrbitWideCorrection;
        const auto wide = static_cast<uint16_t>((dx & 255) | (dy << 8));
        if (dx + 128 < 256 && dy + 128 < 256 && wide != RefOrbitLiteralCorrection) {
            bytes[next++] = static_cast<uint8_t>(wide);
            bytes[next++] = static_cast<uint8_t>(wide >> 8);
        } else {
            bytes[next++] = static_cast<uint8_t>(RefOrbitLiteralCorrection);
            bytes[next++] = static_cast<uint8_t>(RefOrbitLiteralCorrection >> 8);
            tail -= pairWords;
            RefOrbitWordFormat<F>::StorePair(buffer.data() + tail, sample.X, sample.Y);
        }
    }

    const size_t head = (next + 7) / 8;
    if (head + (buffer.size() - tail) >= (pairWords + m_View.Extended) * scratch.Used)
        return false;
    if (normalization == 1)
        m_Offsets.Back() |= RefOrbitHalfBlock;
    for (size_t i = 0; i < head; ++i)
        Push(m_Words, buffer[i]);
    for (size_t i = tail; i < buffer.size(); ++i)
        Push(m_Words, buffer[i]);
    return true;
}

void
RefOrbitBlockStore::FlushBlock()
{
    auto &scratch = *m_Scratch;
    if (!scratch.Used)
        return;
    if (!(m_View.Single ? PackBlock<float>() : PackBlock<double>())) {
        m_Offsets.Back() |= RefOrbitLiteralBlock;
        for (uint32_t i = 0; i < scratch.Used; ++i) {
            const auto &sample = scratch.Tail[i];
            if (m_View.Single) {
                uint64_t pair;
                RefOrbitWordFormat<float>::StorePair(
                    &pair, RestoreRefOrbitFloat(sample.X), RestoreRefOrbitFloat(sample.Y));
                Push(m_Words, pair);
            } else {
                Push(m_Words, RefOrbitWordBits(sample.X));
                Push(m_Words, RefOrbitWordBits(sample.Y));
            }
            if (m_View.Extended)
                Push(m_Words,
                     static_cast<uint32_t>(sample.Ex) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(sample.Ey)) << 32));
        }
    }
    Push(m_Offsets, m_Words.GetSize());
    m_View.Words = m_Words.GetData();
    m_View.Offsets = m_Offsets.GetData();
    scratch.Used = 0;
}

RefOrbitSampleWords
RefOrbitBlockStore::ReadPhysical(RefOrbitHostBlockCursor &cursor, uint64_t physical) const
{
    const auto flushed = m_View.PhysicalCount - m_Scratch->Used;
    if (physical >= flushed)
        return m_Scratch->Tail[physical - flushed];
    auto view = m_View;
    // The physical dictionary only grows. A cursor parked on the old last
    // block must be able to continue into a subsequently flushed block.
    view.Count = UINT64_MAX;
    view.SpanCount = 0;
    return cursor.Read(view, physical);
}

RefOrbitSampleWords
RefOrbitBlockStore::Read(RefOrbitHostBlockCursor &cursor, uint64_t index) const
{
    if (!m_Scratch) {
        // While appending, ReadPhysical uses an open-ended physical
        // dictionary. After sealing, the same cursor must switch back to
        // logical addressing even if the caller asks for the same index.
        auto &where = m_View.Single ? cursor.Single.Where : cursor.Double.Where;
        if (where.End == UINT64_MAX)
            where = {};
        return cursor.Read(m_View, index);
    }
    if (index >= m_View.Count)
        return {};
    const uint64_t start = m_View.Count - m_Scratch->Pending;
    if (index >= start)
        return m_Scratch->Prefix[index - start];
    RefOrbitSpanCursor position;
    position.Seek(m_View, index);
    return ReadPhysical(cursor, position.Physical);
}

void
RefOrbitBlockStore::Seal()
{
    if (!m_Scratch)
        return;
    ResolvePending(0);
    FlushBlock();
    m_Scratch.reset();
    if (m_Words.GetAddPointOptions() == AddPointOptions::EnableWithSave)
        JoinStreams();
    else {
        m_Offsets.Trim();
        if (m_Spans.GetSize())
            m_Spans.Trim();
    }
    if (m_Words.GetSize())
        m_Words.Trim();
}

const RefOrbitBlockView &
RefOrbitBlockStore::GetView() const
{
    if (m_Scratch)
        throw FractalSharkSeriousException("Unsealed lossless reference");
    return m_View;
}

void
RefOrbitBlockStore::JoinStreams()
{
    const auto words = m_Words.GetSize();
    const auto offsets = m_Offsets.GetSize();
    for (size_t i = 0; i < offsets; ++i)
        Push(m_Words, m_Offsets[i]);
    for (size_t i = 0; i < m_Spans.GetSize(); ++i)
        Push(m_Words, m_Spans[i]);
    m_View.Words = m_Words.GetData();
    m_View.Offsets = m_View.Words + words;
    m_View.Spans = m_View.Offsets + offsets;
    m_Offsets = {};
    m_Spans = {};
}

std::unique_ptr<RefOrbitBlockStore>
RefOrbitBlockStore::Copy(AddPointOptions storage, const std::wstring &filename) const
{
    const auto &view = GetView();
    auto copy = std::unique_ptr<RefOrbitBlockStore>(new RefOrbitBlockStore(storage, filename));
    copy->m_View = view;
    copy->m_Words.MutableResize(view.Bytes() / sizeof(uint64_t));
    auto *words = copy->m_Words.GetData();
    auto *offsets = words + view.WordCount();
    auto *spans = offsets + view.Blocks() + 1;
    std::copy_n(view.Words, view.WordCount(), words);
    std::copy_n(view.Offsets, view.Blocks() + 1, offsets);
    if (view.SpanCount)
        std::copy_n(view.Spans, 2 * view.SpanCount, spans);
    copy->m_View.Words = words;
    copy->m_View.Offsets = offsets;
    copy->m_View.Spans = spans;
    copy->m_Words.Trim();
    return copy;
}

void
RefOrbitBlockStore::WriteMetadata(std::ostream &out) const
{
    const auto &view = GetView();
    out << std::dec << view.PhysicalCount << ' ' << view.WordCount() << ' ' << view.SpanCount << ' '
        << view.Settings.BlockSize << ' ' << static_cast<unsigned>(view.Settings.Method) << ' '
        << static_cast<unsigned>(view.Settings.Upload) << ' ' << RefOrbitWordBits(view.C.X) << ' '
        << RefOrbitWordBits(view.C.Y) << ' ' << view.C.FixedX << ' ' << view.C.FixedY << '\n';
}

std::unique_ptr<RefOrbitBlockStore>
RefOrbitBlockStore::Open(
    std::istream &in, bool extended, bool single, uint64_t count, const std::wstring &filename)
{
    auto orbit = std::unique_ptr<RefOrbitBlockStore>(
        new RefOrbitBlockStore(AddPointOptions::OpenExistingWithSave, filename));
    auto &view = orbit->m_View;
    uint64_t words{}, x{}, y{};
    unsigned method{}, upload{};
    if (!(in >> std::dec >> view.PhysicalCount >> words >> view.SpanCount >> view.Settings.BlockSize >>
          method >> upload >> x >> y >> view.C.FixedX >> view.C.FixedY) ||
        method > UINT8_MAX || !IsPackedRefOrbit(static_cast<RefOrbitStorageMode>(method)) ||
        upload > static_cast<unsigned>(RefOrbitDictionaryPolicy::Direct))
        return nullptr;
    view.Count = count;
    view.Extended = extended;
    view.Single = single;
    view.Settings.Method = static_cast<RefOrbitStorageMode>(method);
    view.Settings.Upload = static_cast<RefOrbitDictionaryPolicy>(upload);
    view.C.X = RefOrbitDoubleFromBits(x);
    view.C.Y = RefOrbitDoubleFromBits(y);
    return orbit->BindStreams(words) ? std::move(orbit) : nullptr;
}

std::unique_ptr<RefOrbitBlockStore>
RefOrbitBlockStore::ReadPacked(std::istream &in,
                               RefOrbitBlockView metadata,
                               uint64_t words,
                               uint64_t bytes,
                               const std::wstring &filename)
{
    const uint64_t size = bytes / sizeof(uint64_t);
    // Bound each summand by file length before adding. Block flags live in
    // the high bits of offsets, so a directory can never span those bits.
    if (bytes % sizeof(uint64_t) || !ValidRefOrbitBlockOptions(metadata.Settings) ||
        !metadata.PhysicalCount || metadata.PhysicalCount > metadata.Count ||
        metadata.PhysicalCount / 32 > size || words > size || words > RefOrbitBlockOffsetMask ||
        metadata.SpanCount > size / 2 || metadata.SpanCount > metadata.Count ||
        words + metadata.Blocks() + 1 + 2 * metadata.SpanCount != size)
        throw FractalSharkSeriousException("Invalid exact Imagina stream sizes");
    auto orbit = std::unique_ptr<RefOrbitBlockStore>(
        new RefOrbitBlockStore(AddPointOptions::EnableWithoutSave, filename));
    orbit->m_View = metadata;
    // Map the validated encoded length, independent of installed RAM.
    // The three streams share this mapping and are never resized.
    orbit->m_Words = {AddPointOptions::EnableWithoutSave, filename.c_str(), bytes};
    orbit->m_Words.MutableResize(size);
    auto *data = reinterpret_cast<char *>(orbit->m_Words.GetData());
    // Limit individual I/O requests even when the stream is tens of GiB.
    constexpr uint64_t chunkBytes = 1u << 20;
    for (uint64_t pos = 0; pos < bytes; pos += chunkBytes) {
        if (!in.read(data + pos, static_cast<std::streamsize>(std::min(chunkBytes, bytes - pos))))
            throw FractalSharkSeriousException("Truncated exact Imagina stream");
    }
    if (!orbit->BindStreams(words))
        throw FractalSharkSeriousException("Invalid exact Imagina block or span directory");
    return orbit;
}

bool
RefOrbitBlockStore::BindStreams(uint64_t words)
{
    auto &view = m_View;
    const auto size = m_Words.GetSize();
    const auto x = RefOrbitWordBits(view.C.X), y = RefOrbitWordBits(view.C.Y);
    if (!ValidRefOrbitBlockOptions(view.Settings) || !view.PhysicalCount ||
        view.PhysicalCount > view.Count ||
        (x & ~RefOrbitSignBit) > RefOrbitWordBits(MaxPredictiveMagnitude) ||
        (y & ~RefOrbitSignBit) > RefOrbitWordBits(MaxPredictiveMagnitude) || words > size ||
        view.SpanCount > size / 2 || view.PhysicalCount / 32 > size ||
        words + view.Blocks() + 1 + 2 * view.SpanCount > size)
        return false;
    if (view.Single) {
        if (std::abs(view.C.X) > 0x1p63 || std::abs(view.C.Y) > 0x1p63)
            return false;
        view.C.SingleX = static_cast<float>(view.C.X);
        view.C.SingleY = static_cast<float>(view.C.Y);
        if (RefOrbitWordBits(static_cast<double>(view.C.SingleX)) != x ||
            RefOrbitWordBits(static_cast<double>(view.C.SingleY)) != y)
            return false;
    }
    view.Words = m_Words.GetData();
    view.Offsets = view.Words + words;
    view.Spans = view.Offsets + view.Blocks() + 1;
    return view.WordCount() == words && Validate();
}

// Validate all indirections and both byte-stream ends before exposing an
// existing mapping to unchecked CPU and CUDA readers.
bool
RefOrbitBlockStore::Validate() const
{
    const auto &view = m_View;
    if ((!view.SpanCount && view.Count != view.PhysicalCount) ||
        (view.SpanCount && (view.Spans[0] || view.Spans[1])) ||
        (view.Offsets[0] & RefOrbitBlockOffsetMask))
        return false;
    for (uint64_t i = 0; i < view.SpanCount; ++i) {
        const auto start = view.Spans[2 * i], physical = view.Spans[2 * i + 1];
        const auto end = i + 1 == view.SpanCount ? view.Count : view.Spans[2 * i + 2];
        if (end <= start || physical >= view.PhysicalCount ||
            end - start > view.PhysicalCount - physical)
            return false;
    }
    const auto blockSize = view.Settings.BlockSize;
    const uint32_t pairWords = view.Single ? 1u : 2u;
    const uint32_t pairBytes = pairWords * 8;
    for (uint64_t i = 0; i < view.Blocks(); ++i) {
        const auto start = view.Offsets[i] & RefOrbitBlockOffsetMask;
        const auto end = view.Offsets[i + 1] & RefOrbitBlockOffsetMask;
        const auto count = std::min<uint64_t>(blockSize, view.PhysicalCount - i * blockSize);
        if (end <= start || end > view.WordCount())
            return false;
        if ((view.Offsets[i] & RefOrbitHalfBlock) &&
            (!view.Extended || (view.Offsets[i] & RefOrbitLiteralBlock)))
            return false;
        if (view.Offsets[i] & RefOrbitLiteralBlock) {
            if (end - start != count * (pairWords + view.Extended))
                return false;
            continue;
        }
        const bool masked = RefOrbitHasCorrectionMask(view.Settings.Method);
        const auto *block = view.Words + start;
        const auto *data = reinterpret_cast<const uint8_t *>(block);
        uint64_t limit = (end - start) * 8;
        uint64_t byte = pairBytes + (masked ? ((blockSize + 63) / 64) * 8 : 0);
        if (byte > limit)
            return false;
        if (masked) {
            for (uint32_t word = 0; word < (blockSize + 63) / 64; ++word) {
                const auto valid = count - 1 > 64 * word ? count - 1 - 64 * word : 0;
                if (valid < 64 && (block[pairWords + word] >> valid))
                    return false;
            }
        }
        for (uint64_t j = 1; j < count; ++j) {
            if (masked && !(block[pairWords + (j - 1) / 64] & (uint64_t{1} << ((j - 1) % 64))))
                continue;
            if (byte >= limit)
                return false;
            if (data[byte++] == RefOrbitWideCorrection) {
                if (limit - byte < 2)
                    return false;
                if (data[byte] == static_cast<uint8_t>(RefOrbitLiteralCorrection) &&
                    data[byte + 1] == (RefOrbitLiteralCorrection >> 8)) {
                    if (limit - byte < 2 + pairBytes)
                        return false;
                    limit -= pairBytes;
                }
                byte += 2;
            }
        }
        if ((byte + 7) / 8 != limit / 8)
            return false;
    }
    return true;
}
} // namespace FractalShark
