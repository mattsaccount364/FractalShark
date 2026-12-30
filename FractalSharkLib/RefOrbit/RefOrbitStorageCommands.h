#pragma once

#include "CommandCatalog.h"
#include "RefOrbit/RefOrbitStorage.h"

namespace FractalShark {

// One mapping serves both native menus, the radio selection, and queued edits.
struct RefOrbitStorageCommand {
    RefOrbitStorageMode Method;
    FractalCommand Id;
};

inline constexpr std::array RefOrbitStorageCommands{
    RefOrbitStorageCommand{RefOrbitStorageMode::Uncompressed, FractalCommand::OrbitUncompressed},
    RefOrbitStorageCommand{RefOrbitStorageMode::LossyRC, FractalCommand::OrbitLossyRC},
    RefOrbitStorageCommand{RefOrbitStorageMode::LosslessFma, FractalCommand::OrbitLosslessFma},
    RefOrbitStorageCommand{RefOrbitStorageMode::LosslessFmaBitmap,
                           FractalCommand::OrbitLosslessFmaBitmap},
    RefOrbitStorageCommand{RefOrbitStorageMode::LosslessFixedBitmap,
                           FractalCommand::OrbitLosslessFixedBitmap}};

static_assert(RefOrbitStorageCommands.size() == RefOrbitStorageMethods.size());

constexpr std::optional<RefOrbitStorageMode>
RefOrbitStorageFromCommand(FractalCommand id) noexcept
{
    for (const auto &entry : RefOrbitStorageCommands)
        if (entry.Id == id)
            return entry.Method;
    return std::nullopt;
}
} // namespace FractalShark
