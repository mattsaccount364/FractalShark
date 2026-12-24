#pragma once
#include <atomic>
#include <filesystem>
#include <stop_token>

namespace FractalShark::Platform::Detail {
// A single process-wide monitor handles both console signals and the keyboard shortcut.
extern std::atomic<bool> Interrupted;
extern std::atomic<bool> InterruptOwned;
void InterruptMovie(int signal);
void WatchMovieInterrupt(std::stop_token stop);
bool ReserveExclusive(const std::filesystem::path &path);
} // namespace FractalShark::Platform::Detail
