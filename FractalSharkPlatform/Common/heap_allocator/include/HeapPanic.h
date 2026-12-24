#pragma once

namespace FractalShark {

[[noreturn]] void HeapPanic(const char *msg);

} // namespace FractalShark

#define HEAP_ASSERT(expr, msg)                                                                          \
    do {                                                                                                \
        if (!(expr))                                                                                    \
            HeapPanic(msg);                                                                             \
    } while (0)
