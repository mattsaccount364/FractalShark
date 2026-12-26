#include "stdafx.h"
#include "CustomFormula.h"
#include "Exceptions.h"

#include <algorithm>
#include <fstream>

namespace FractalShark::Formula {
namespace {
constexpr std::string_view Footer = "\n// FractalShark PTX 1\n";
constexpr std::string_view Between = "}\n\n.visible .entry formula64";
constexpr std::string_view BeginBody = "\n{\n";

[[noreturn]] void
Invalid()
{
    throw FractalSharkSeriousException(
        "Expected a FractalShark PTX file with matching entry signatures and formula comments.");
}

// PTX vector operands and nested scopes also contain braces. Check only
// structural boundaries here. The CUDA compiler validates instructions.
size_t
EndBody(std::string_view text)
{
    size_t depth = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text.substr(i, 2) == "//") {
            i = text.find('\n', i);
            if (i == text.npos)
                break;
        } else if (text.substr(i, 2) == "/*") {
            i = text.find("*/", i + 2);
            if (i == text.npos)
                Invalid();
            ++i;
        } else if (text[i] == '"') {
            ++i;
            while (i < text.size() && text[i] != '"') {
                if (text[i] == '\\')
                    ++i;
                ++i;
            }
            if (i >= text.size())
                Invalid();
        } else if (text[i] == '{')
            ++depth;
        else if (text[i] == '}') {
            if (!depth)
                return i;
            --depth;
        }
    }
    Invalid();
}
std::string
Body(std::string_view text)
{
    std::string body(text);
    if (!body.ends_with('\n'))
        body += '\n';
    if (EndBody(body + "}") != body.size())
        Invalid();
    return body;
}

PtxDraft
MakeDraft(const Sources &source, Precision mode, bool spills)
{
    auto program = source.Perturbation ? Parse(source.Delta, Section::Delta) : Parse(source.Source);
    if (source.Perturbation) {
        const auto reference = Parse(source.Reference, Section::Reference);
        program.Rebasable &= reference.Rebasable;
    }
    std::string module;
    switch (mode) {
        case Precision::Float:
            module = GeneratePtx<float>(program, spills);
            break;
        case Precision::Double:
            module = GeneratePtx<double>(program, spills);
            break;
        case Precision::DoubleFloat:
            module = GeneratePtx<MattDblflt>(program, spills);
            break;
        default:
            throw FractalSharkSeriousException("Select a concrete PTX precision");
    }
    auto first = module.find(BeginBody) + BeginBody.size();
    auto middle = module.find(Between, first);
    auto second = module.find(BeginBody, middle) + BeginBody.size();
    return {source,
            mode,
            module.substr(0, first),
            module.substr(first, middle - first),
            module.substr(middle, second - middle),
            module.substr(second, module.size() - second - 2)};
}

// Keep the module first so JIT line numbers match both the preview and
// exported file. Prefix every line of each source, even an empty final line.
void
WriteSource(std::string &out, const std::string &source)
{
    if (source.size() > MaxSourceBytes || source.contains('\0'))
        Invalid();
    out += "//|";
    for (char ch : source) {
        out += ch;
        if (ch == '\n')
            out += "//|";
    }
    out += "\n//-\n";
}
std::string_view
Line(std::string_view &rest)
{
    auto end = rest.find('\n');
    if (end == rest.npos)
        Invalid();
    auto line = rest.substr(0, end);
    rest.remove_prefix(end + 1);
    return line;
}
std::string
ReadSource(std::string_view &rest)
{
    std::string source;
    bool first = true;
    for (;;) {
        auto line = Line(rest);
        if (!first && line == "//-")
            return source;
        if (!line.starts_with("//|"))
            Invalid();
        if (!first)
            source += '\n';
        first = false;
        source += line.substr(3);
        if (source.size() > MaxSourceBytes)
            Invalid();
    }
}
} // namespace

std::string
PtxDraft::Module() const
{
    auto text = Prefix + Body(Narrow) + Middle + Body(Wide) + "}\n";
    if (text.size() > MaxPtxBytes || text.contains('\0'))
        throw FractalSharkSeriousException("Expected PTX text up to 4 MiB");
    return text;
}
void
PtxDraft::Save(const std::filesystem::path &path) const
{
    auto text = Module();
    text += Footer;
    text += "// " + std::string(Name(Mode)) + (Original.Perturbation ? " perturbation\n" : " direct\n");
    WriteSource(text, Original.Source);
    WriteSource(text, Original.Reference);
    WriteSource(text, Original.Delta);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    file.close();
    if (!file)
        throw FractalSharkSeriousException("Cannot save PTX file");
}
PtxDraft
PtxDraft::Open(const std::filesystem::path &path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw FractalSharkSeriousException("Cannot open PTX file");
    // Allow CRLF and comment prefixes on three newline-heavy drafts.
    constexpr size_t maxFile = 2 * (MaxPtxBytes + 12 * MaxSourceBytes + 1024);
    std::string text(maxFile + 1, '\0');
    file.read(text.data(), text.size());
    text.resize(static_cast<size_t>(file.gcount()));
    if (file.bad() || text.size() > maxFile || text.contains('\0'))
        Invalid();
    std::erase(text, '\r');
    if (text.starts_with("\xef\xbb\xbf"))
        text.erase(0, 3);
    if (!text.ends_with('\n'))
        text += '\n';
    auto footer = text.rfind(Footer);
    if (footer == text.npos || footer > MaxPtxBytes)
        Invalid();
    auto comments = std::string_view(text).substr(footer + Footer.size());
    auto tag = Line(comments);
    Sources sources{ReadSource(comments),
                    ReadSource(comments),
                    ReadSource(comments),
                    tag.ends_with(" perturbation")};
    if (!comments.empty())
        Invalid();
    Precision mode = Precision::Auto;
    for (auto choice : Choices)
        if (tag ==
            "// " + std::string(Name(choice)) + (sources.Perturbation ? " perturbation" : " direct"))
            mode = choice;
    // Rebuild the trusted envelope rather than accepting parameter declarations
    // from disk. The host uses the exact same ABI to pack launch arguments.
    auto draft = MakeDraft(sources, mode, text.starts_with(".version 9.0\n"));
    auto rest = std::string_view(text).substr(0, footer);
    if (!rest.starts_with(draft.Prefix))
        Invalid();
    rest.remove_prefix(draft.Prefix.size());
    draft.Narrow = rest.substr(0, EndBody(rest));
    rest.remove_prefix(draft.Narrow.size());
    if (!rest.starts_with(draft.Middle))
        Invalid();
    rest.remove_prefix(draft.Middle.size());
    draft.Wide = rest.substr(0, EndBody(rest));
    rest.remove_prefix(draft.Wide.size());
    if (rest != "}\n")
        Invalid();
    return draft;
}
bool
Editor::Stale() const
{
    return Ptx && Ptx->Original != static_cast<const Sources &>(*this);
}
void
Editor::Generate(Precision precision)
{
    Ptx = MakeDraft(*this, precision, SupportsSharedSpills());
    Override = false;
}
void
Editor::OpenPtx(const std::filesystem::path &path)
{
    auto draft = PtxDraft::Open(path);
    static_cast<Sources &>(*this) = draft.Original;
    Path.clear();
    Requested = draft.Mode;
    Ptx = std::move(draft);
    Override = false;
}
void
Editor::UsePtx()
{
    if (!Ptx || Stale())
        throw FractalSharkSeriousException("PTX is stale. Regenerate it or use the formula.");
    Requested = Ptx->Mode;
    Override = true;
}
std::string
CheckPtx(Editor draft)
{
    draft.UsePtx();
    auto kernel = Compile(draft);
    return kernel->Details(draft.Requested, false) + kernel->Details(draft.Requested, true);
}
} // namespace FractalShark::Formula
