#include "KernelInvokeReferenceCache.h"

namespace HpShark::NTT {

ReferenceMappedCacheFile::ReferenceMappedCacheFile(
    std::unique_ptr<FractalShark::Platform::MappedFile> mappedFile)
    : m_MappedFile{std::move(mappedFile)}
{
}

ReferenceMappedCacheFile::~ReferenceMappedCacheFile() = default;

std::unique_ptr<ReferenceMappedCacheFile>
ReferenceMappedCacheFile::CreateWrite(const wchar_t *path, size_t bytes)
{
    auto mappedFile = FractalShark::Platform::MappedFile::CreateWrite(path, bytes);
    if (mappedFile == nullptr)
        return nullptr;
    return std::unique_ptr<ReferenceMappedCacheFile>(
        new ReferenceMappedCacheFile{std::move(mappedFile)});
}

std::unique_ptr<ReferenceMappedCacheFile>
ReferenceMappedCacheFile::OpenRead(const wchar_t *path)
{
    auto mappedFile = FractalShark::Platform::MappedFile::OpenRead(path);
    if (mappedFile == nullptr)
        return nullptr;
    return std::unique_ptr<ReferenceMappedCacheFile>(
        new ReferenceMappedCacheFile{std::move(mappedFile)});
}

uint8_t *
ReferenceMappedCacheFile::Data()
{
    return m_MappedFile->Data();
}

const uint8_t *
ReferenceMappedCacheFile::Data() const
{
    return m_MappedFile->Data();
}

size_t
ReferenceMappedCacheFile::Size() const
{
    return m_MappedFile->Size();
}

void
ReferenceMappedCacheFile::Flush()
{
    if (!m_MappedFile->Flush())
        throw FractalShark::FractalSharkSeriousException(
            "Unable to flush Reference prepared-table cache");
}

} // namespace HpShark::NTT
