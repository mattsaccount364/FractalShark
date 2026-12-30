#pragma once

#include "Exceptions.h"
#include "Vectors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>

namespace FractalShark {

// Each tape owns a delete-on-close mapping even when persistent reference
// saving is off. Keep the logical cursor here so extending by a single row
// usually requires no vector or platform calls. GrowableVector owns the
// whole committed extent, including capacity reserved for future rows.
template <class Unit> class ReturnMapScratchBuffer {
public:
    Unit *
    Extend(size_t count)
    {
        if (!m_Data || count > m_Capacity - m_Used)
            Grow(count);
        auto *first = m_Data + m_Used;
        m_Used += count;
        return first;
    }

    Unit *
    Data() const
    {
        return m_Data;
    }
    size_t
    Size() const
    {
        return m_Used;
    }
    void
    Clear()
    {
        m_Used = 0;
    }

private:
    void
    Grow(size_t count)
    {
        const size_t limit = m_Buffer.GetGrowthLimitBytes() / sizeof(Unit);
        if (count > limit - m_Used)
            throw FractalSharkSeriousException("Return map scratch exceeds the mapping limit");

        // Avoid an orbit-sized allocation on short periods. At steady
        // state grow by at most eight MiB beyond the immediate request.
        constexpr size_t page = 64 * 1024 / sizeof(Unit);
        constexpr size_t step = 8 * 1024 * 1024 / sizeof(Unit);
        const auto extra = std::min(limit - m_Capacity, std::clamp(m_Capacity, page, step));
        const auto target = std::max(m_Used + count, m_Capacity + extra);
        m_Buffer.MutableResize(target, target);
        m_Data = m_Buffer.GetData();
        m_Capacity = target;
    }

    GrowableVector<Unit> m_Buffer{AddPointOptions::EnableWithoutSave, L""};
    Unit *m_Data{};
    size_t m_Used{}, m_Capacity{};
};

// A row containing HDR samples can have a nontrivial move constructor.
// Construct rows in place at their natural stride in the page-aligned byte
// mapping. The platform guarantees the view never moves. Only trivial
// destruction is required when overwriting a cleared row or unmapping.
template <class Row> class ReturnMapScratchRows {
    static_assert(std::is_same_v<uint8_t, unsigned char>);
    static_assert(std::is_trivially_destructible_v<Row>);
    static_assert(alignof(Row) <= alignof(std::max_align_t));

public:
    size_t
    Size() const
    {
        return m_Bytes.Size() / sizeof(Row);
    }
    size_t
    Bytes() const
    {
        return m_Bytes.Size();
    }
    void
    Clear()
    {
        m_Bytes.Clear();
    }

    void
    Append(const Row &row)
    {
        std::construct_at(reinterpret_cast<Row *>(m_Bytes.Extend(sizeof(Row))), row);
    }

    Row
    Get(size_t index) const
    {
        return *At(index);
    }
    void
    Set(size_t index, const Row &row)
    {
        *At(index) = row;
    }

private:
    Row *
    At(size_t index) const
    {
        if (index >= Size())
            throw FractalSharkSeriousException("Return map template index out of range");
        return std::launder(reinterpret_cast<Row *>(m_Bytes.Data() + index * sizeof(Row)));
    }

    ReturnMapScratchBuffer<uint8_t> m_Bytes;
};

} // namespace FractalShark
