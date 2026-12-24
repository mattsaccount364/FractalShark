#pragma once
#include "heap_allocator/include/HeapCpp.h"
#include <string>

namespace FractalShark::Tests {
// The native backing tests inspect the same live allocations as the portable checks.
std::wstring MakeVectorTestPath(const char *stem);
void CheckTemporaryBacking(const std::wstring &path);
void CheckHeapBacking(const HeapBackingDiagnostics &diag);
bool HeapTestIsAligned(const void *ptr, size_t alignment);
void HeapTestAssertHeapOwned(const void *ptr);
void HeapTestFillBytes(void *ptr, size_t size, unsigned char value);
void HeapTestAssertBytes(const void *ptr, size_t size, unsigned char value);
} // namespace FractalShark::Tests
