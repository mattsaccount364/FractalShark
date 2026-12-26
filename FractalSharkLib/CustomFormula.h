#pragma once

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace FractalShark::Formula {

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
    Section Context{Section::Direct};
    bool Rebasable{true};
    std::vector<Statement> Init;
    std::vector<Statement> Step;
    Expression Continue;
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
template <typename T> std::string GeneratePtx(const Program &program);

// The application owns one loaded library for both iteration widths. The
// implementation hides CUDA handles from portable UI and test consumers.
class Kernel {
public:
    explicit Kernel(const std::string &ptx, bool useDouble);
    bool
    UsesDouble() const
    {
        return m_UsesDouble;
    }
    ~Kernel();
    Kernel(const Kernel &) = delete;
    Kernel &operator=(const Kernel &) = delete;
    std::unique_ptr<ReferenceProgram> Reference;
    bool Rebasable{};
    const void *Entry(bool wide) const;

private:
    bool m_UsesDouble;
    struct Library;
    std::unique_ptr<Library> m_Library;
};

std::unique_ptr<Kernel> Compile(std::string_view source, bool useDouble);

// The UI keeps the last accepted draft and its reload path independently of
// the worker-owned CUDA library.
struct Editor {
    Editor();
    void Load(std::string_view text);
    void SelectExample(size_t index);
    std::string Source;
    std::string Reference;
    std::string Delta;
    bool Perturbation{};
    std::filesystem::path Path;
    bool UseDouble{};
};

std::unique_ptr<Kernel> Compile(const Editor &editor);
} // namespace FractalShark::Formula
