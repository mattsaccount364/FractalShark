#pragma once

#include "CommandCatalog.h"
#include "OrbitStorage.h"

namespace FractalShark::OrbitStorage {

// One mapping serves both native menus, the radio selection, and queued edits.
struct Command {
    Mode Method;
    FractalCommand Id;
};

inline constexpr std::array Commands{
    Command{Mode::Uncompressed, FractalCommand::OrbitUncompressed},
    Command{Mode::LossyRC, FractalCommand::OrbitLossyRC},
    Command{Mode::LosslessFma, FractalCommand::OrbitLosslessFma},
    Command{Mode::LosslessFmaBitmap, FractalCommand::OrbitLosslessFmaBitmap},
    Command{Mode::LosslessFixedBitmap, FractalCommand::OrbitLosslessFixedBitmap}};

static_assert(Commands.size() == Methods.size());

constexpr std::optional<Mode>
FromCommand(FractalCommand id) noexcept
{
    for (const auto &entry : Commands)
        if (entry.Id == id)
            return entry.Method;
    return std::nullopt;
}
} // namespace FractalShark::OrbitStorage
