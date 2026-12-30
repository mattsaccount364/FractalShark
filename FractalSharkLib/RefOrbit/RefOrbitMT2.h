#pragma once

#include "ScopedMpir.h"
#include "TaskWorkers.h"

#include <atomic>
#include <immintrin.h>

namespace FractalShark {

// MT2 splits the two components without replacing (x+y)(x-y) by a
// difference of rounded squares. Both participants use the ST MPIR
// operation order and destination widths, including the shift before xy.
class RefOrbitMT2Worker {
public:
    explicit RefOrbitMT2Worker(Platform::TaskWorkers &workers)
        : m_Batch(
              workers,
              1,
              [this](size_t) {
                  MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
                  for (;;) {
                      while (!m_Pending.load(std::memory_order_acquire)) {
                          if (m_Stop.load(std::memory_order_acquire))
                              return;
                          _mm_pause();
                      }
                      // nextY holds an independent copy of 2*x. The caller
                      // can overwrite x while we consume that copy and old y.
                      mpf_mul(m_NextY, m_NextY, m_Y);
                      mpf_add(m_NextY, m_NextY, m_Cy);
                      m_Pending.store(false, std::memory_order_release);
                  }
              },
              [this] { m_Stop.store(true, std::memory_order_release); })
    {
    }

    // The caller owns the buffers through Join. Each release/acquire
    // exchange transfers exclusive access to nextY and its precision.
    void
    Start(mpf_ptr nextY, mpf_srcptr x, mpf_srcptr y, mpf_srcptr cy)
    {
        mpf_mul_2exp(nextY, x, 1);
        m_NextY = nextY;
        m_Y = y;
        m_Cy = cy;
        m_Pending.store(true, std::memory_order_release);
    }

    void
    Join()
    {
        while (m_Pending.load(std::memory_order_acquire)) {
            if (m_Batch.Failed())
                m_Batch.Wait();
            _mm_pause();
        }
    }

    void
    Finish()
    {
        m_Batch.Wait();
    }

private:
    mpf_ptr m_NextY{};
    mpf_srcptr m_Y{}, m_Cy{};
    std::atomic<bool> m_Pending{};
    std::atomic<bool> m_Stop{};
    // The batch stops and joins the spinning worker before its inputs die.
    Platform::TaskWorkers::Batch m_Batch;
};

} // namespace FractalShark
