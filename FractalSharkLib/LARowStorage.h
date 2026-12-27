#pragma once

#include "Environment.h"
#include "Exceptions.h"
#include "LARowDirectory.h"
#include "Vectors.h"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <limits>
#include <memory>
#include <vector>

namespace FractalShark::LA {

// Only value fields belong to the key. Using a row's object representation
// would compare alignment padding. Constructing temporary HDR scalars can
// also renormalize paired mantissas and lose the low word.
struct PayloadKey {
    struct Complex {
        uint64_t X, Y;
        int32_t Exponent;
        bool operator==(const Complex &) const = default;
    };
    struct Scalar {
        uint64_t Value;
        int32_t Exponent;
        bool operator==(const Scalar &) const = default;
    };
    Complex Reference, Z, C;
    Scalar Limit, LimitC;
    uint64_t Length;
    bool operator==(const PayloadKey &) const = default;

    template <class F>
    static uint64_t
    Word(const F &value)
    {
        if constexpr (std::is_same_v<F, double>)
            return std::bit_cast<uint64_t>(value);
        else if constexpr (std::is_same_v<F, float>)
            return std::bit_cast<uint32_t>(value);
        else
            return std::bit_cast<uint32_t>(value.d.head) |
                   (uint64_t{std::bit_cast<uint32_t>(value.d.tail)} << 32);
    }
    template <class T>
    static Complex
    Components(const T &value)
    {
        return value.VisitStored([](const auto &real, const auto &imaginary, int32_t exponent) {
            return Complex{Word(real), Word(imaginary), exponent};
        });
    }
    template <class T>
    static Scalar
    Field(const T &value)
    {
        if constexpr (requires {
                          value.mantissa;
                          value.exp;
                      })
            return {Word(value.mantissa), value.exp};
        else
            return {Word(value), 0};
    }
    template <class Row>
    static PayloadKey
    Read(const Row &row)
    {
        return {Components(row.Ref),
                Components(row.ZCoeff),
                Components(row.CCoeff),
                Field(row.LAThreshold),
                Field(row.LAThresholdC),
                row.LAi.StepLength};
    }
    // A hash only selects candidates. Every hit is verified against all
    // fields above. Eviction can change size but never the decoded table.
    uint64_t
    Hash() const
    {
        uint64_t h = Length;
        const auto mix = [&](uint64_t v) {
            constexpr uint64_t multiplier = 0x9e3779b97f4a7c15ull;
            h = std::rotl(h ^ v, 27) * multiplier;
        };
        const auto complex = [&](Complex v) {
            mix(v.X);
            mix(v.Y);
            mix(static_cast<uint32_t>(v.Exponent));
        };
        complex(Reference);
        complex(Z);
        complex(C);
        mix(Limit.Value);
        mix(LimitC.Value);
        mix(static_cast<uint32_t>(Limit.Exponent) |
            (static_cast<uint64_t>(static_cast<uint32_t>(LimitC.Exponent)) << 32));
        return h ^ (h >> 32);
    }
};

// The single optional .LAs.index stream contains occurrence records followed
// by the page directory. Record offsets count 32-bit words. Each record is
// [physical ID, fallback low, optional fallback high] with no ABI padding.
template <class I> class RowIndex {
    using Directory = RowDirectory<I>;
    GrowableVector<uint32_t> m_Words;
    std::vector<uint32_t> m_BuildPages;
    size_t m_Records{};
    size_t m_Logical{};
    size_t m_IndexedPages{};

public:
    RowIndex() = default;
    RowIndex(const RowIndex &) = delete;
    RowIndex &operator=(const RowIndex &) = delete;
    RowIndex(RowIndex &&) = default;
    RowIndex &operator=(RowIndex &&) = default;

    size_t
    Logical() const
    {
        return m_Logical;
    }
    size_t
    IndexedPages() const
    {
        return m_IndexedPages;
    }
    size_t
    WordCount() const
    {
        return m_Words.GetSize();
    }
    size_t
    RecordWords() const
    {
        return m_Records;
    }

    Directory
    View() const
    {
        if (!m_BuildPages.empty())
            return {m_Words.GetData(), m_BuildPages.data()};
        if (!m_Records)
            return {};
        return {m_Words.GetData(), m_Words.GetData() + m_Records};
    }
    void
    AppendPage(uint64_t base, uint64_t offset)
    {
        m_BuildPages.push_back(static_cast<uint32_t>(base));
        m_BuildPages.push_back(static_cast<uint32_t>(base >> 32));
        m_BuildPages.push_back(static_cast<uint32_t>(offset));
        m_BuildPages.push_back(static_cast<uint32_t>(offset >> 32));
    }
    void
    Advance()
    {
        ++m_Logical;
    }
    void
    Undo()
    {
        --m_Logical;
    }

    void
    AddRecords(AddPointOptions options, const std::wstring &name, const std::vector<uint32_t> &records)
    {
        if (!m_Records)
            m_Words = GrowableVector<uint32_t>{options, (name + L".index").c_str()};
        ++m_IndexedPages;
        PushWords(records);
        m_Records = m_Words.GetSize();
    }

    void
    Seal()
    {
        if (m_Records) {
            PushWords(m_BuildPages);
            m_Words.Trim();
        }
        std::vector<uint32_t>{}.swap(m_BuildPages);
    }

    void
    Copy(const RowIndex &source, AddPointOptions options, const std::wstring &name)
    {
        *this = {};
        m_Logical = source.m_Logical;
        m_IndexedPages = source.m_IndexedPages;
        if (!source.m_Records)
            return;
        m_Words = GrowableVector<uint32_t>{options, (name + L".index").c_str()};
        m_Words.MutableResize(source.WordCount());
        std::copy_n(source.m_Words.GetData(), source.WordCount(), m_Words.GetData());
        m_Records = source.m_Records;
        m_Words.Trim();
    }

    // Check ranges before forming pointers into a mapped index. Each new
    // canonical ID is allocated in encounter order. This also rules out
    // references into a future page, cycles, and a corrupt partition base.
    bool
    Open(const std::wstring &name, size_t logical, size_t records, size_t physical)
    {
        *this = {};
        if (!logical || logical > (std::numeric_limits<I>::max)() || physical > logical)
            return false;
        m_Logical = logical;
        if (!records)
            return physical == logical;
        const auto pageCount = 1 + (logical - 1) / Directory::PageSize;
        if (records > (SIZE_MAX / sizeof(uint32_t)) - pageCount * Directory::PageWords)
            return false;
        std::error_code error;
        const auto filename = name + L".index";
        const size_t expected = records + pageCount * Directory::PageWords;
        if (std::filesystem::file_size(Platform::ToFsPath(filename), error) !=
                expected * sizeof(uint32_t) ||
            error)
            return false;
        m_Words = GrowableVector<uint32_t>{AddPointOptions::OpenExistingWithSave, filename.c_str()};
        if (m_Words.GetSize() != expected)
            return false;
        m_Records = records;
        const auto data = View();
        size_t consumed = 0, payloads = 0, partition = 0;
        for (size_t i = 0; i < logical; i += Directory::PageSize) {
            if (!(i % Directory::PartitionSize))
                partition = payloads;
            const auto *page = data.Pages + i / Directory::PageSize * Directory::PageWords;
            const auto base = Directory::Load(page);
            const auto offset = Directory::Load(page + 2);
            const auto count = std::min<size_t>(Directory::PageSize, logical - i);
            if (offset == Directory::Dense) {
                if (base != payloads)
                    return false;
                payloads += count;
            } else {
                if (base != partition || offset != consumed ||
                    count * Directory::RecordWords > records - consumed)
                    return false;
                ++m_IndexedPages;
                for (size_t j = 0; j < count; ++j) {
                    const auto slot = data.Locate(i + j);
                    if (slot.Physical > payloads || slot.Physical >= physical)
                        return false;
                    payloads += slot.Physical == payloads;
                }
                consumed += count * Directory::RecordWords;
            }
            if (payloads > physical)
                return false;
        }
        return consumed == records && payloads == physical;
    }

private:
    void
    PushWords(const std::vector<uint32_t> &words)
    {
        const auto start = m_Words.GetSize();
        const auto end = start + words.size();
        // Small tables shouldn't pay the usual 256 MiB growth increment.
        constexpr size_t growth = 1024 * 1024;
        if (end > m_Words.GetCapacity())
            m_Words.MutableReserveKeepFileSize(end + std::min<size_t>(end, growth));
        for (auto word : words)
            m_Words.PushBack(word);
    }
};

// Only one unresolved page is held per writer. Hash slots contain physical
// indices, never pointers into mutable mappings. Each worker has an independent
// index. The ordered merge interns its logical output again across workers.
template <class I, class Row> class RowWriter {
    using Directory = RowDirectory<I>;
    struct Candidate {
        uint64_t Hash{};
        size_t Physical{SIZE_MAX};
    };
    GrowableVector<Row> &m_Rows;
    RowIndex<I> &m_Index;
    std::vector<Row> m_Tail;
    std::vector<Candidate> m_Candidates;
    std::vector<Candidate> m_PageCandidates;
    std::vector<uint32_t> m_Records;
    std::vector<uint32_t> m_First;
    size_t m_Partition{};
    size_t m_SlotCount;

public:
    // The cap bounds accelerator memory, not the number of payloads.
    static constexpr size_t MainSlots = 1u << 20;
    static constexpr size_t WorkerSlots = 1u << 16;

    RowWriter(GrowableVector<Row> &rows, RowIndex<I> &index, size_t slots)
        : m_Rows(rows), m_Index(index), m_SlotCount(slots)
    {
        m_Tail.reserve(Directory::PageSize);
    }

    void
    Push(const Row &value)
    {
        // Keep the newest entry uncommitted until the next append so
        // initial period discovery can retract even a page-ending row.
        if (m_Tail.size() == Directory::PageSize)
            Flush();
        m_Tail.emplace_back() = value;
        m_Index.Advance();
    }
    void
    Pop()
    {
        if (m_Tail.empty())
            throw FractalSharkSeriousException("Cannot retract a sealed LA row");
        m_Tail.pop_back();
        m_Index.Undo();
    }

    Row
    Read(size_t logical) const
    {
        const auto committed = m_Index.Logical() - m_Tail.size();
        if (logical >= committed)
            return m_Tail[logical - committed];
        const auto location = m_Index.View().Locate(logical);
        Row result;
        result = m_Rows[location.Physical];
        result.LAi.NextStageLAIndex = location.Next(result.LAi.NextStageLAIndex);
        return result;
    }

    void
    Seal()
    {
        Flush();
        m_Index.Seal();
    }

private:
    void
    Flush()
    {
        if (m_Tail.empty())
            return;
        const auto count = m_Tail.size();
        const auto logical = m_Index.Logical() - count;
        const auto start = m_Rows.GetSize();
        // Reset IDs before the next partition. Even an entirely dense
        // partition consumes at most 2^32 physical rows.
        if (!(logical % Directory::PartitionSize)) {
            m_Partition = start;
            m_Candidates.assign(m_SlotCount, Candidate{});
        }

        m_Records.clear();
        m_First.clear();
        // An independent provisional map avoids dangling IDs when the
        // candidate representation loses to dense storage.
        m_PageCandidates.assign(2 * Directory::PageSize, Candidate{});
        for (size_t i = 0; i < count; ++i) {
            const auto &row = m_Tail[i];
            const auto key = PayloadKey::Read(row);
            const auto hash = key.Hash();
            const auto &prior = m_Candidates[hash & (m_Candidates.size() - 1)];
            auto &local = m_PageCandidates[hash & (m_PageCandidates.size() - 1)];
            size_t physical;
            if (prior.Hash == hash && prior.Physical != SIZE_MAX &&
                key == PayloadKey::Read(m_Rows[prior.Physical])) {
                physical = prior.Physical;
            } else if (local.Hash == hash && local.Physical != SIZE_MAX &&
                       key == PayloadKey::Read(m_Tail[m_First[local.Physical]])) {
                physical = start + local.Physical;
            } else {
                physical = start + m_First.size();
                local = {hash, m_First.size()};
                m_First.push_back(static_cast<uint32_t>(i));
            }
            m_Records.push_back(static_cast<uint32_t>(physical - m_Partition));
            const I link = row.LAi.NextStageLAIndex;
            m_Records.push_back(static_cast<uint32_t>(link));
            if constexpr (sizeof(I) == 8)
                m_Records.push_back(static_cast<uint32_t>(link >> 32));
        }

        const auto indexBytes = (m_Records.size() + Directory::PageWords) * sizeof(uint32_t);
        const bool indexed = m_First.size() * sizeof(Row) + indexBytes < count * sizeof(Row);
        const auto add = indexed ? m_First.size() : count;
        if (start + add > m_Rows.GetCapacity()) {
            // Modest growth for short worker tables, capped for long ones.
            constexpr auto maxGrowth = 16 * 1024 * 1024 / sizeof(Row);
            m_Rows.MutableReserveKeepFileSize(start + add + std::min<size_t>(start, maxGrowth));
        }
        for (size_t i = 0; i < add; ++i) {
            const auto &row = m_Tail[indexed ? m_First[i] : i];
            const auto hash = PayloadKey::Read(row).Hash();
            m_Candidates[hash & (m_Candidates.size() - 1)] = {hash, start + i};
            m_Rows.PushBack(row);
        }
        if (indexed) {
            m_Index.AppendPage(m_Partition, m_Index.RecordWords());
            m_Index.AddRecords(m_Rows.GetAddPointOptions(), m_Rows.GetFilename(), m_Records);
        } else {
            m_Index.AppendPage(start, Directory::Dense);
        }
        m_Tail.clear();
    }
};

} // namespace FractalShark::LA
