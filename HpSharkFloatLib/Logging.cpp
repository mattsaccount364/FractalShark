#include "Logging.h"

#include "ConsoleLog.h"

#include <cuda_runtime_api.h>

namespace HpShark {

void
LogCudaError(uint32_t errorCode, const char *file, int line) noexcept
{
    LogCudaError({}, errorCode, file, line);
}

void
LogCudaError(std::string_view context, uint32_t errorCode, const char *file, int line) noexcept
{
    const char *errorMessage = cudaGetErrorString(static_cast<cudaError_t>(errorCode));

    // CUDA failures can reach this sink during stack unwinding. Use
    // the console's nonthrowing finalization for the formatted text.
    auto message = FractalShark::Log::LogLine(file, line);
    if (!context.empty()) {
        message << context << ": ";
    }
    message << "Error from CUDA: code " << errorCode << ". Message: \""
            << (errorMessage == nullptr ? "<unknown>" : errorMessage) << '"';
}

} // namespace HpShark
