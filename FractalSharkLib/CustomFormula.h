#pragma once

#include "Exceptions.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace FractalShark {
class PointZoomBBConverter;
struct MattDblflt;
enum class RenderAlgorithmEnum : uint32_t;
namespace Formula {
enum class Precision { Auto, Float, DoubleFloat, Double };
inline constexpr Precision Choices[]{
    Precision::Auto, Precision::Float, Precision::DoubleFloat, Precision::Double};
const char *Name(Precision precision);
Precision FromAlgorithm(RenderAlgorithmEnum algorithm);
RenderAlgorithmEnum Algorithm(Precision precision);

inline constexpr int BlockWidth = 16;
inline constexpr int BlockHeight = 8;
struct JitOptions {
    bool AllowSharedSpills = true;
    unsigned RegisterLimit{}; // Benchmark only. Zero leaves allocation to the driver.
};
struct Selection {
    // On devices with competitive FP64 throughput, skip the longer pair sequence.
    static constexpr int PreferPairRatio = 32;
    bool FloatAvailable;
    bool PairAvailable;
    bool Perturbation;
    int SingleToDoubleRatio;
};
Precision SelectPrecision(const Selection &choices,
                          const PointZoomBBConverter &view,
                          size_t width,
                          size_t height,
                          size_t antialiasing);

// Limits bound work in the parser and the driver even for a file that did not
// come from our editor. Only the renderer can introduce a loop or a memory access.
inline constexpr size_t MaxSourceBytes = 16384;

enum class Section { Direct, Reference, Delta };
enum class Type { Real, ComplexNumber, Predicate };

struct Expression {
    // Names here are canonical operations, never verbatim PTX from the source.
    std::string Op;
    Type Result{Type::Real};
    std::vector<Expression> Args{};
    double Literal{};
    size_t Slot{};
    size_t Depth{1};
    // Retain the original decimal for the high-precision reference.
    std::string Decimal{};
};

struct Statement {
    // A predicate introduces a structured branch. All other statements
    // assign one slot, with the full RHS evaluated before either component changes.
    Expression Value;
    size_t Slot{};
    std::vector<Statement> Then{};
    std::vector<Statement> Else{};
};

struct Program {
    std::vector<Type> Slots{Type::ComplexNumber}; // Slot zero is z or dz.
    // Preserve the first unsupported operation for explicit 2x32 diagnostics.
    std::string PairError;
    bool NeedsWideRange{};
    Section Context{Section::Direct};
    bool Rebasable{true};
    std::vector<Statement> Init;
    std::vector<Statement> Step;
    Expression Continue;
    // An explicit comparison retains the formula language's inclusive step count.
    bool DefaultContinuation{};
};

struct Example {
    std::string_view Name;
    std::string_view Body;
    std::string_view Delta{};
};

std::span<const Example> Examples();
std::string ExampleText(size_t index);
std::string ReadFileText(const std::filesystem::path &path);
Program Parse(std::string_view source);
Program Parse(std::string_view source, Section context);

struct ReferenceProgram {
    std::string Source;
    Program Code;
};
// Only the expansion limit makes an otherwise eligible 2x32 variant
// optional in Auto. Other generator errors must reach the editor.
struct PtxExpansionLimit final : FractalSharkSeriousException {
    PtxExpansionLimit() : FractalSharkSeriousException("Formula expansion is too large") {}
};
template <typename T> std::string GeneratePtx(const Program &program, bool sharedSpills);
bool SupportsSharedSpills();

struct Sources {
    std::string Source;
    std::string Reference;
    std::string Delta;
    bool Perturbation{};
    bool operator==(const Sources &) const = default;
};

// Header and entry declarations are generated exclusively by the host.
// Edited bodies are trusted device code. Structural checks cannot sandbox it.
inline constexpr size_t MaxPtxBytes = 4 * 1024 * 1024;
inline constexpr const char *PtxWarning =
    "Trusted GPU code only. Incorrect PTX can corrupt memory or hang the GPU.";
struct PtxDraft {
    Sources Original;
    Precision Mode;
    std::string Prefix, Narrow, Middle, Wide;
    std::string Module() const;
    void Save(const std::filesystem::path &path) const;
    static PtxDraft Open(const std::filesystem::path &path);
};

struct Editor : Sources {
    Editor();
    void Load(std::string_view text);
    void SelectExample(size_t index);
    std::filesystem::path Path;
    Precision Requested{Precision::Auto};
    std::optional<PtxDraft> Ptx;
    bool Override{};
    bool Stale() const;
    void Generate(Precision precision);
    void OpenPtx(const std::filesystem::path &path);
    void UsePtx();
};

// Compile eligible variants before accepting the edit. Navigation and exports
// select an immutable library without recompiling or unloading in-flight work.
class Kernel {
public:
    Kernel(const Program &program, Precision requested, JitOptions options, const PtxDraft *manual);
    ~Kernel();
    Kernel(const Kernel &) = delete;
    Kernel &operator=(const Kernel &) = delete;
    std::unique_ptr<ReferenceProgram> Reference;
    const Precision Requested;
    const bool Rebasable;
    Precision Resolve(const PointZoomBBConverter &view,
                      size_t width,
                      size_t height,
                      size_t antialiasing) const;
    const void *Entry(Precision precision, bool wideCounter) const;
    std::string Details(Precision precision, bool wideCounter) const;

private:
    struct Library;
    const Library &Find(Precision precision) const;
    Selection m_Choices{};
    std::vector<std::unique_ptr<Library>> m_Libraries;
};

std::unique_ptr<Kernel> Compile(std::string_view source, Precision precision);
std::unique_ptr<Kernel> Compile(const Editor &editor);
std::unique_ptr<Kernel> Compile(const Editor &editor, JitOptions options);
std::string CheckPtx(Editor draft);
} // namespace Formula
} // namespace FractalShark
