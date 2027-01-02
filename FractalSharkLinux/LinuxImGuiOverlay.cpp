// LinuxImGuiOverlay.cpp

// Read the portable FileFlags enum before Xlib defines the None macro.
#include "Environment.h"

#include "LinuxImGuiOverlay.h"

#include "Exceptions.h"
#include "LinuxClipboard.h"
#include "LinuxEmbeddedSplashImages.h"
#include "LinuxXlibBackend.h"
#include "MenuTree.h"
#include "PortableCommandHandlers.h"
#include "WPngImage/WPngImage.hh"

#include "backends/imgui_impl_opengl2.h"
#include "imgui.h"

#include <GL/gl.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <vector>

namespace FractalShark::Linux {
namespace {

constexpr size_t kFileDialogInputCapacity = 4096;

std::string
InputBufferValue(const std::string &buffer)
{
    return std::string(buffer.c_str());
}

void
AssignInputBuffer(std::string &buffer, const std::string &value)
{
    // ImGui edits std::string storage in place and needs stable spare capacity.  The logical value
    // remains the prefix before the first NUL, as recovered by InputBufferValue().
    buffer = value;
    if (buffer.size() + 1 < kFileDialogInputCapacity) {
        buffer.resize(kFileDialogInputCapacity, '\0');
    } else {
        buffer.push_back('\0');
    }
}

std::string
PathToString(const std::filesystem::path &path)
{
    return path.string();
}

std::string
PathNameToString(const std::filesystem::path &path)
{
    std::string name = PathToString(path.filename());
    if (name.empty()) {
        name = PathToString(path);
    }
    return name;
}

std::string
LowerAscii(std::string value)
{
    for (char &c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

std::span<const Node>
GetMenuNodes()
{
#include "MenuTreeDef.h"

    return {menu, sizeof(menu) / sizeof(menu[0])};
}

std::string
WideToUtf8(std::wstring_view in)
{
    std::string out;
    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
        uint32_t cp = static_cast<uint32_t>(in[i]);
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < in.size()) {
            uint32_t low = static_cast<uint32_t>(in[i + 1]);
            if (low >= 0xDC00 && low <= 0xDFFF) {
                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                ++i;
            }
        }
        if (cp < 0x80) {
            out.push_back(char(cp));
        } else if (cp < 0x800) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(char(0xF0 | (cp >> 18)));
            out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

std::string
StripMenuMnemonics(std::string label)
{
    std::string out;
    out.reserve(label.size());
    for (std::size_t i = 0; i < label.size(); ++i) {
        if (label[i] == '&' && i + 1 < label.size()) {
            if (label[i + 1] == '&') {
                out.push_back('&');
                ++i;
            }
            continue;
        }
        out.push_back(label[i]);
    }
    return out;
}

std::string
MenuLabel(const Node &node, const IMenuState &state)
{
    auto label = state.GetCommandLabel(node.id);
    if (label.empty())
        label.assign(node.text);
    if (node.kind == Kind::Popup && node.adornGroup != RadioGroup::None) {
        uint32_t adornId = state.GetPopupAdornmentCommandId(node.adornGroup);
        if (adornId == 0) {
            adornId = state.GetRadioSelection(node.adornGroup);
        }
        if (adornId != 0) {
            const auto selection = state.GetCommandLabel(adornId);
            if (!selection.empty()) {
                label += L" (";
                label += selection;
                label += L")";
            }
        }
    }
    return StripMenuMnemonics(WideToUtf8(label));
}

// Reserve a small gutter in the existing ImGui item. Drawing into the item
// after its background keeps the glyph visible on hover without changing input.
void
DrawMenuSymbol(const MenuSymbol &symbol, ImVec2 origin, int size, bool enabled)
{
    const auto rgb = symbol.Rgb;
    const auto color = IM_COL32(rgb >> 16, (rgb >> 8) & 255, rgb & 255, enabled ? 255 : 100);
    const float step = 2.f / static_cast<float>(size);
    auto *draw = ImGui::GetWindowDrawList();
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            if (symbol.Contains((x + .5f) * step - 1, (y + .5f) * step - 1))
                draw->AddRectFilled(
                    {origin.x + x, origin.y + y}, {origin.x + x + 1, origin.y + y + 1}, color);
        }
    }
}

bool
RenderContextMenuNodes(std::span<const Node> nodes, const IMenuState &state, FractalCommand &command)
{
    for (const Node &node : nodes) {
        ImGui::PushID(&node);

        bool selected = false;
        switch (node.kind) {
            case Kind::Separator:
                ImGui::Separator();
                break;

            case Kind::Popup: {
                const std::string label = MenuLabel(node, state);
                if (ImGui::BeginMenu(label.c_str(), state.IsEnabled(node.enableRule))) {
                    selected = RenderContextMenuNodes(node.kids, state, command);
                    ImGui::EndMenu();
                }
                break;
            }

            case Kind::Item: {
                auto label = MenuLabel(node, state);
                const auto *symbol = SymbolFor(node, state);
                const auto origin = ImGui::GetCursorScreenPos();
                const int size = static_cast<int>(ImGui::GetFontSize() * .85f);
                const bool radio = node.checkKind == CheckKind::Radio;
                // Allocate separate spaces for the action and the radio mark.
                // ImGui's built-in check remains reserved for independent toggles.
                const int slots = (symbol ? 1 : 0) + (radio ? 1 : 0);
                const float gap = ImGui::CalcTextSize(" ").x;
                if (slots)
                    label.insert(0, slots * (static_cast<size_t>(size / gap) + 2), ' ');
                const bool enabled = state.IsEnabled(node.enableRule) && state.CommandEnabled(node.id);
                const bool checked = IsMenuItemChecked(node, state);
                const bool clicked = ImGui::MenuItem(label.c_str(), nullptr, checked && !radio, enabled);
                if (slots && ImGui::IsItemVisible()) {
                    const auto center = (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y) * .5f;
                    if (symbol)
                        DrawMenuSymbol(*symbol, {origin.x, center - size * .5f}, size, enabled);
                    if (radio) {
                        const auto color =
                            ImGui::GetColorU32(enabled ? ImGuiCol_Text : ImGuiCol_TextDisabled);
                        const ImVec2 pos{origin.x + (symbol ? size + gap : 0.f) + size * .5f, center};
                        auto *draw = ImGui::GetWindowDrawList();
                        draw->AddCircle(pos, size * .39f, color);
                        if (checked)
                            draw->AddCircleFilled(pos, size * .24f, color);
                    }
                }
                if (clicked && node.id) {
                    command = CommandFromIdm(node.id);
                    ImGui::CloseCurrentPopup();
                    selected = true;
                }
                break;
            }
        }

        ImGui::PopID();
        if (selected) {
            return true;
        }
    }
    return false;
}

} // namespace

ImGuiOverlay::ImGuiOverlay(Display *display,
                           Window window,
                           LinuxClipboard *clipboard,
                           const IMenuState *menuState,
                           PortableCommandHandlers *commandHandlers)
    : display_(display), window_(window), clipboard_(clipboard), menuState_(menuState),
      commandHandlers_(commandHandlers)
{
    if (!display_ || !window_ || !menuState_ || !commandHandlers_) {
        throw FractalSharkSeriousException(
            "ImGuiOverlay requires a valid X display, window, menu state, and command handlers");
    }
    IMGUI_CHECKVERSION();
    ctx_ = ImGui::CreateContext();
    if (!ctx_) {
        throw FractalSharkSeriousException("ImGui::CreateContext failed");
    }
    ImGui::SetCurrentContext(ctx_);

    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;
}

ImGuiOverlay::~ImGuiOverlay()
{
    if (ctx_) {
        ImGui::SetCurrentContext(ctx_);
        if (oglBackendInited_) {
            if (m_AboutTexture)
                glDeleteTextures(1, &m_AboutTexture);
            ImGui_ImplOpenGL2_Shutdown();
            oglBackendInited_ = false;
        }
        if (xlibBackendInited_) {
            ImGui_ImplXlib_Shutdown();
            xlibBackendInited_ = false;
        }
        ImGui::DestroyContext(ctx_);
        ctx_ = nullptr;
    }
}

void
ImGuiOverlay::Init()
{
    if (!ctx_) {
        throw FractalSharkSeriousException("ImGui overlay has no context");
    }
    ImGui::SetCurrentContext(ctx_);

    if (!xlibBackendInited_) {
        ImGui_ImplXlib_Init(display_, window_);
        if (clipboard_) {
            ImGui_ImplXlib_SetClipboardHelper(clipboard_);
        }
        xlibBackendInited_ = true;
    }
    if (!oglBackendInited_) {
        if (!ImGui_ImplOpenGL2_Init()) {
            throw FractalSharkSeriousException("ImGui OpenGL backend initialization failed");
        }
        oglBackendInited_ = true;
    }
}

bool
ImGuiOverlay::ProcessEvent(const XEvent &ev)
{
    if (!ctx_ || !xlibBackendInited_) {
        throw FractalSharkSeriousException("ImGui overlay processed an event before initialization");
    }
    ImGui::SetCurrentContext(ctx_);
    const bool captured = ImGui_ImplXlib_ProcessEvent(ev);

    switch (ev.type) {
        case ButtonPress:
        case ButtonRelease:
        case MotionNotify:
        case KeyPress:
        case KeyRelease:
        case FocusIn:
        case FocusOut:
        case EnterNotify:
        case LeaveNotify:
            inputPending_ = true;
            break;
        default:
            break;
    }
    switch (ev.type) {
        case ButtonPress:
        case ButtonRelease:
        case MotionNotify:
        case KeyPress:
        case KeyRelease:
            return captured || contextMenuRequested_ || contextMenuOpen_;
        default:
            return captured;
    }
}

void
ImGuiOverlay::RequestInfoModal(const char *title, const char *body)
{
    infoModalRequested_ = true;
    infoModalTitle_ = title ? title : "";
    infoModalBody_ = body ? body : "";
    m_InfoModalCopyable = false;
    m_Details.reset();
}

void
ImGuiOverlay::RequestInfoModal(const char *title, RenderDetailsReport report)
{
    RequestInfoModal(title, "");
    m_Details = std::move(report);
}

void
ImGuiOverlay::RequestCopyableInfoModal(const char *title, const char *body)
{
    RequestInfoModal(title, body);
    m_InfoModalCopyable = true;
}

void
ImGuiOverlay::RequestContextMenu(int x, int y)
{
    contextMenuRequested_ = true;
    contextMenuApplyPosition_ = true;
    contextMenuX_ = x;
    contextMenuY_ = y;
}

void
ImGuiOverlay::RequestFileDialog(const char *title,
                                FileDialogMode mode,
                                const std::string &defaultName,
                                std::vector<FileDialogFilter> filters,
                                FileDialogCallback cb)
{
    fileDlgRequested_ = true;
    fileDlgMode_ = mode;
    fileDlgTitle_ = title ? title : (mode == FileDialogMode::Open ? "Open" : "Save");
    fileDlgFilters_ = std::move(filters);
    if (fileDlgFilters_.empty()) {
        fileDlgFilters_.push_back({"All (*.*)", ""});
    }
    fileDlgFilterIndex_ = 0;
    fileDlgSelected_ = -1;
    fileDlgMessage_.clear();
    fileDlgCallback_ = std::move(cb);

    std::filesystem::path defaultPath(defaultName);
    std::filesystem::path initialDir = std::filesystem::current_path();

    std::string filename = defaultName;
    if (defaultPath.has_parent_path()) {
        initialDir = defaultPath.parent_path();
        filename = PathNameToString(defaultPath);
    }

    AssignInputBuffer(fileDlgFilenameBuffer_, filename);
    if (!SetFileDialogDirectory(initialDir)) {
        throw FractalSharkSeriousException("Could not initialize the file-dialog directory");
    }
}

bool
ImGuiOverlay::SetFileDialogDirectory(const std::filesystem::path &path)
{
    std::error_code ec;
    std::filesystem::path dir = path.empty() ? std::filesystem::path(".") : path;
    if (dir.is_relative()) {
        dir = std::filesystem::absolute(dir, ec);
        if (ec) {
            fileDlgMessage_ = "Could not resolve directory.";
            return false;
        }
    }

    const auto canonical = std::filesystem::weakly_canonical(dir, ec);
    if (!ec && !canonical.empty()) {
        dir = canonical;
    } else {
        dir = dir.lexically_normal();
        ec.clear();
    }

    if (!std::filesystem::is_directory(dir, ec) || ec) {
        fileDlgMessage_ = "Selected path is not a directory.";
        return false;
    }

    fileDlgCurrentDir_ = dir;
    AssignInputBuffer(fileDlgDirBuffer_, PathToString(fileDlgCurrentDir_));
    fileDlgSelected_ = -1;
    RefreshFileDialogEntries();
    return true;
}

void
ImGuiOverlay::RefreshFileDialogEntries()
{
    fileDlgEntries_.clear();
    fileDlgSelected_ = -1;
    fileDlgMessage_.clear();

    const std::string wantedExtension =
        fileDlgFilterIndex_ >= 0 && fileDlgFilterIndex_ < static_cast<int>(fileDlgFilters_.size())
            ? LowerAscii(fileDlgFilters_[static_cast<size_t>(fileDlgFilterIndex_)].Extension)
            : std::string();

    std::error_code ec;
    std::filesystem::directory_iterator it(fileDlgCurrentDir_, ec);
    if (ec) {
        fileDlgMessage_ = "Could not read directory.";
        return;
    }

    for (std::filesystem::directory_iterator end; it != end; it.increment(ec)) {
        if (ec) {
            fileDlgMessage_ = "Could not read all directory entries.";
            break;
        }

        const std::filesystem::path entryPath = it->path();
        std::error_code typeEc;
        const bool isDirectory = it->is_directory(typeEc);
        if (typeEc) {
            continue;
        }
        const bool isRegularFile = it->is_regular_file(typeEc);
        if (typeEc || (!isDirectory && !isRegularFile)) {
            continue;
        }
        if (!isDirectory && !wantedExtension.empty() &&
            LowerAscii(PathToString(entryPath.extension())) != wantedExtension) {
            continue;
        }

        std::string name = PathNameToString(entryPath);
        if (!name.empty()) {
            fileDlgEntries_.push_back({LowerAscii(name), std::move(name), entryPath, isDirectory});
        }
    }

    std::sort(fileDlgEntries_.begin(),
              fileDlgEntries_.end(),
              [](const FileDialogEntry &a, const FileDialogEntry &b) {
                  if (a.IsDirectory != b.IsDirectory) {
                      return a.IsDirectory;
                  }
                  return a.SortKey < b.SortKey;
              });
}

std::optional<std::string>
ImGuiOverlay::ResolveFileDialogSelection()
{
    const std::string filename = InputBufferValue(fileDlgFilenameBuffer_);
    if (filename.empty()) {
        fileDlgMessage_ = "Choose a file.";
        return std::nullopt;
    }

    std::filesystem::path selected(filename);
    if (selected.is_relative()) {
        selected = fileDlgCurrentDir_ / selected;
    }
    selected = selected.lexically_normal();

    std::error_code ec;
    if (fileDlgMode_ == FileDialogMode::Open) {
        if (!std::filesystem::is_regular_file(selected, ec) || ec) {
            fileDlgMessage_ = "Selected path is not an existing file.";
            return std::nullopt;
        }
    } else {
        const auto parent = selected.parent_path();
        if (!parent.empty() && (!std::filesystem::is_directory(parent, ec) || ec)) {
            fileDlgMessage_ = "Destination directory does not exist.";
            return std::nullopt;
        }
    }

    return PathToString(selected);
}

void
ImGuiOverlay::RequestPickFromList(const char *title,
                                  std::vector<std::string> items,
                                  PickFromListCallback cb)
{
    pickDlgRequested_ = true;
    pickDlgTitle_ = title ? title : "Pick";
    pickDlgItems_ = std::move(items);
    pickDlgSelected_ = -1;
    pickDlgCallback_ = std::move(cb);
}

void
ImGuiOverlay::RequestEnterLocation(std::string real,
                                   std::string imag,
                                   std::string zoom,
                                   uint64_t numIterations,
                                   EnterLocationCallback cb)
{
    locDlgRequested_ = true;
    locDlgReal_ = std::move(real);
    locDlgImag_ = std::move(imag);
    locDlgZoom_ = std::move(zoom);
    locDlgIters_ = std::to_string(numIterations);
    locDlgMessage_.clear();
    locDlgCallback_ = std::move(cb);
}

void
ImGuiOverlay::RequestReferencePrecision(const ReferencePrecisionEdit &settings,
                                        ReferencePrecisionCallback callback)
{
    m_ReferencePrecisionGuard = settings.Guard;
    m_ReferencePrecisionFill = settings.FillBits;
    AssignInputBuffer(m_ReferencePrecisionText, std::to_string(settings.Bits));
    m_ReferencePrecisionError.clear();
    m_ReferencePrecisionCallback = std::move(callback);
    m_ReferencePrecisionRequested = true;
}

void
ImGuiOverlay::SetDragRect(bool active, int x0, int y0, int x1, int y1)
{
    dragRectActive_ = active;
    dragX0_ = x0;
    dragY0_ = y0;
    dragX1_ = x1;
    dragY1_ = y1;
}

void
ImGuiOverlay::RenderFrame()
{
    if (!ctx_ || !xlibBackendInited_ || !oglBackendInited_) {
        throw FractalSharkSeriousException("ImGui overlay rendered before initialization");
    }
    ImGui::SetCurrentContext(ctx_);

    ImGui_ImplOpenGL2_NewFrame();
    ImGui_ImplXlib_NewFrame();
    ImGui::NewFrame();

    RenderAbout();
    RenderInfoModal();
    RenderFileDialog();
    RenderFormula();
    RenderPickDialog();
    RenderEnterLocationDialog();
    RenderReferencePrecisionDialog();
    RenderContextMenu();
    RenderDragRect();

    ImGui::Render();
    ImGui_ImplOpenGL2_RenderDrawData(ImGui::GetDrawData());
    inputPending_ = false;
}

void
ImGuiOverlay::RequestAbout(AboutInfo info)
{
    m_About = std::move(info);
    m_CopyStatus.clear();
    m_RequestAbout = true;
}

namespace {
// Load once on the GUI thread with GL current. Restore the renderer's binding after the upload.
unsigned int
UploadAboutArt()
{
    for (const auto &image : GetEmbeddedSplashImages()) {
        if (image.Name != "FractalShark.png")
            continue;
        WPngImage art;
        if (art.loadImageFromRAM(image.Bytes.data(),
                                 image.Bytes.size(),
                                 WPngImage::kPixelFormat_RGBA8) != WPngImage::kIOStatus_Ok ||
            !art.getRawPixelData8())
            return 0;

        static_assert(sizeof(WPngImage::Pixel8) == 4);
        GLuint texture{};
        glGenTextures(1, &texture);
        if (!texture)
            return 0;
        GLint previous{};
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glPushClientAttrib(GL_CLIENT_PIXEL_STORE_BIT);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glTexImage2D(GL_TEXTURE_2D,
                     0,
                     GL_RGBA,
                     art.width(),
                     art.height(),
                     0,
                     GL_RGBA,
                     GL_UNSIGNED_BYTE,
                     art.getRawPixelData8());
        glPopClientAttrib();
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(previous));
        return texture;
    }
    return 0;
}
} // namespace

void
ImGuiOverlay::RenderAbout()
{
    if (!m_About)
        return;
    constexpr auto title = "About FractalShark";
    if (m_RequestAbout) {
        m_RequestAbout = false;
        if (!m_AboutTexture)
            m_AboutTexture = UploadAboutArt();
        ImGui::OpenPopup(title);
    }
    const auto *viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    // Bound the modal on small viewports. Omit the image when two columns no longer fit.
    const auto em = ImGui::GetFontSize();
    ImGui::SetNextWindowSizeConstraints(
        ImVec2(0, 0), ImVec2(viewport->WorkSize.x * 0.95f, viewport->WorkSize.y * 0.95f));
    ImGui::SetNextWindowSize(ImVec2(42 * em, 0), ImGuiCond_Always);
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        m_About.reset();
        return;
    }

    if (m_AboutTexture && ImGui::GetContentRegionAvail().x > 31 * em) {
        ImGui::Image(static_cast<ImTextureID>(m_AboutTexture), ImVec2(10 * em, 10 * em));
        ImGui::SameLine(0, em);
    }
    ImGui::BeginGroup();
    ImGui::SetWindowFontScale(1.4f);
    ImGui::TextColored(ImVec4(0.38f, 0.84f, 1, 1), "%s", m_About->Title.c_str());
    ImGui::SetWindowFontScale(1);
    ImGui::TextWrapped("%s", AboutInfo::Description);
    ImGui::TextWrapped("%s", AboutInfo::Credit);
    ImGui::Spacing();
    ImGui::TextWrapped("%s", AboutInfo::Acknowledgments);
    ImGui::Spacing();
    ImGui::TextLinkOpenURL("Project", AboutInfo::Project);
    ImGui::SameLine(0, em);
    ImGui::TextLinkOpenURL("Issues", AboutInfo::Issues);
    ImGui::EndGroup();

    ImGui::SeparatorText("System and build");
    ImGui::TextWrapped("%s", m_About->Diagnostics.c_str());
    ImGui::Separator();
    if (ImGui::Button("Copy Diagnostics")) {
        // X11 selection ownership may be lost to another application. Keep the dialog usable.
        try {
            m_CopyStatus = Platform::SetClipboardText(m_About->ClipboardText())
                               ? "Diagnostics copied"
                               : "Clipboard unavailable";
        } catch (const FractalSharkSeriousException &) {
            m_CopyStatus = "Clipboard unavailable";
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Close") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        ImGui::CloseCurrentPopup();
        m_About.reset();
    }
    if (!m_CopyStatus.empty())
        ImGui::TextUnformatted(m_CopyStatus.c_str());
    ImGui::EndPopup();
}

namespace {

// InputTextMultiline owns scrolling and selection for each pane independently.
// Keep its ID stable while resizing, but use a different ID for the compact
// layout so one pane's scroll position cannot hide the top of the full report.
void
RenderDetailsPanes(RenderDetailsReport &report)
{
    const auto &style = ImGui::GetStyle();
    const auto em = ImGui::GetFontSize();
    const auto available = ImGui::GetContentRegionAvail();
    const auto spacing = style.ItemSpacing.x;
    const auto lineHeight = ImGui::GetTextLineHeightWithSpacing();
    const bool split = !report.Rendering.empty() && available.x >= 60 * em;
    const auto width = split ? (available.x - spacing) * 0.5f : available.x;
    // Leave space for the buttons and a separate status line on narrow displays.
    const bool stackFooter = available.x < 39 * em && !report.CopyStatus.empty();
    const auto footer = ImGui::GetFrameHeightWithSpacing() + (stackFooter ? lineHeight : 0.0f);
    const auto height = std::max(em, available.y - footer - (split ? lineHeight : 0.0f));
    const auto pane = [&](const char *id, const char *label, std::string &text) {
        ImGui::BeginGroup();
        if (label)
            ImGui::TextColored(ImVec4(0.38f, 0.84f, 1, 1), "%s", label);
        ImGui::InputTextMultiline(
            id, text.data(), text.size() + 1, ImVec2(width, height), ImGuiInputTextFlags_ReadOnly);
        ImGui::EndGroup();
    };
    if (split) {
        pane("##rendering", "Rendering and timings", report.Rendering);
        ImGui::SameLine();
        pane("##reference", "Reference orbit", report.Reference);
    } else {
        pane("##details", nullptr, report.Body);
    }

    if (!report.Clipboard.empty()) {
        if (ImGui::Button("Copy All"))
            report.CopyAll();
        ImGui::SameLine();
    }
    if (ImGui::Button("Close") || ImGui::IsKeyPressed(ImGuiKey_Escape))
        ImGui::CloseCurrentPopup();
    if (!report.CopyStatus.empty()) {
        if (!stackFooter)
            ImGui::SameLine();
        ImGui::TextWrapped("%s", report.CopyStatus.c_str());
    }
}

} // namespace

void
ImGuiOverlay::RenderInfoModal()
{
    if (!infoModalRequested_ && !infoModalOpen_)
        return;
    // The stable ID lets the visible title change when a later request
    // supersedes the currently open message.
    const std::string title =
        (infoModalTitle_.empty() ? "Info" : infoModalTitle_) + "###FractalSharkInfoModal";
    const auto *viewport = ImGui::GetMainViewport();
    const auto center = viewport->GetWorkCenter();
    if (infoModalRequested_) {
        ImGui::OpenPopup(title.c_str());
        infoModalRequested_ = false;
        infoModalOpen_ = true;
        ImGui::SetNextWindowPos(center, ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        if (m_Details) {
            const float em = ImGui::GetFontSize();
            const bool compact = m_Details->Rendering.empty();
            ImGui::SetNextWindowSize(ImVec2(compact ? 44 * em : 86 * em, compact ? 17 * em : 48 * em));
        } else {
            ImGui::SetNextWindowSize(ImVec2(std::min(viewport->WorkSize.x * 0.8f, 800.0f), 0.0f));
        }
    }
    ImGuiWindowFlags flags = ImGuiWindowFlags_AlwaysAutoResize;
    if (m_Details) {
        const float em = ImGui::GetFontSize();
        const ImVec2 maximum(viewport->WorkSize.x * 0.96f, viewport->WorkSize.y * 0.96f);
        ImGui::SetNextWindowSizeConstraints(
            ImVec2(std::min(26 * em, maximum.x), std::min(13 * em, maximum.y)), maximum);
        flags = ImGuiWindowFlags_NoSavedSettings;
    }
    if (!ImGui::BeginPopupModal(title.c_str(), nullptr, flags)) {
        infoModalOpen_ = false;
        m_Details.reset();
        return;
    }
    if (m_Details) {
        RenderDetailsPanes(*m_Details);
    } else {
        if (m_InfoModalCopyable) {
            constexpr float copyableInfoVisibleLines = 14.0f;
            ImGui::TextUnformatted("Select text and press Ctrl+C to copy.");
            ImGui::InputTextMultiline(
                "##copyableInfo",
                infoModalBody_.data(),
                infoModalBody_.size() + 1,
                ImVec2(-1.0f, ImGui::GetTextLineHeightWithSpacing() * copyableInfoVisibleLines),
                ImGuiInputTextFlags_ReadOnly);
        } else {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(infoModalBody_.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::Separator();
        if (ImGui::Button("Close", ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape))
            ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
    if (!ImGui::IsPopupOpen(title.c_str())) {
        infoModalOpen_ = false;
        m_Details.reset();
    }
}

void
ImGuiOverlay::RenderFileDialog()
{
    if (fileDlgRequested_) {
        ImGui::OpenPopup("FractalSharkFileDialog");
        fileDlgRequested_ = false;
        fileDlgOpen_ = true;
    }

    if (fileDlgOpen_) {
        const ImGuiViewport *vp = ImGui::GetMainViewport();
        if (vp) {
            ImGui::SetNextWindowPos(
                ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
                ImGuiCond_Appearing,
                ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSize(ImVec2(std::min(vp->WorkSize.x * 0.85f, 900.0f),
                                            std::min(vp->WorkSize.y * 0.85f, 650.0f)),
                                     ImGuiCond_Appearing);
        }
        if (ImGui::BeginPopupModal("FractalSharkFileDialog", nullptr)) {
            ImGui::TextUnformatted(fileDlgTitle_.c_str());
            ImGui::Separator();

            const ImGuiStyle &style = ImGui::GetStyle();
            constexpr float kMinDirectoryInputWidth = 160.0f;
            const float goWidth =
                std::max(48.0f, ImGui::CalcTextSize("Go").x + style.FramePadding.x * 2.0f);
            const float refreshWidth =
                std::max(80.0f, ImGui::CalcTextSize("Refresh").x + style.FramePadding.x * 2.0f);
            const float itemSpacing = style.ItemSpacing.x;
            const float headerAvail = ImGui::GetContentRegionAvail().x;
            const bool allHeaderControlsFit =
                headerAvail >= kMinDirectoryInputWidth + goWidth + refreshWidth + itemSpacing * 2.0f;
            const bool goFitsWithInput = headerAvail >= kMinDirectoryInputWidth + goWidth + itemSpacing;
            const bool buttonsFitTogether = headerAvail >= goWidth + refreshWidth + itemSpacing;
            const float directoryInputWidth =
                allHeaderControlsFit
                    ? std::max(kMinDirectoryInputWidth,
                               headerAvail - goWidth - refreshWidth - itemSpacing * 2.0f)
                : goFitsWithInput
                    ? std::max(kMinDirectoryInputWidth, headerAvail - goWidth - itemSpacing)
                    : headerAvail;

            ImGui::SetNextItemWidth(directoryInputWidth);
            const bool dirEnter = ImGui::InputText("##directory",
                                                   fileDlgDirBuffer_.data(),
                                                   fileDlgDirBuffer_.size(),
                                                   ImGuiInputTextFlags_EnterReturnsTrue);
            if (goFitsWithInput) {
                ImGui::SameLine(0.0f, itemSpacing);
            }
            const bool goDir = ImGui::Button("Go", ImVec2(goWidth, 0));
            if (allHeaderControlsFit || (!goFitsWithInput && buttonsFitTogether)) {
                ImGui::SameLine(0.0f, itemSpacing);
            }
            const bool refresh = ImGui::Button("Refresh", ImVec2(refreshWidth, 0));
            if (dirEnter || goDir) {
                (void)SetFileDialogDirectory(std::filesystem::path(InputBufferValue(fileDlgDirBuffer_)));
            } else if (refresh) {
                RefreshFileDialogEntries();
            }

            const auto parent = fileDlgCurrentDir_.parent_path();
            if (ImGui::Button("Up", ImVec2(80, 0)) && !parent.empty() && parent != fileDlgCurrentDir_) {
                (void)SetFileDialogDirectory(parent);
            }
            if (!fileDlgFilters_.empty()) {
                std::vector<const char *> labels;
                labels.reserve(fileDlgFilters_.size());
                for (const auto &filter : fileDlgFilters_) {
                    labels.push_back(filter.Label.c_str());
                }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(220.0f);
                if (ImGui::Combo("##filter", &fileDlgFilterIndex_, labels.data(), int(labels.size()))) {
                    RefreshFileDialogEntries();
                }
            }

            std::optional<std::filesystem::path> enterDirectory;
            std::optional<std::string> acceptedPath;
            ImGui::BeginChild("##files", ImVec2(0, -ImGui::GetFrameHeightWithSpacing() * 3.0f), true);
            for (size_t i = 0; i < fileDlgEntries_.size(); ++i) {
                const auto &entry = fileDlgEntries_[i];
                std::string label = entry.IsDirectory ? "[dir] " + entry.Name : entry.Name;
                label += "##file";
                label += std::to_string(i);
                const bool selected = fileDlgSelected_ == static_cast<int>(i);
                if (ImGui::Selectable(label.c_str(), selected, ImGuiSelectableFlags_AllowDoubleClick)) {
                    fileDlgSelected_ = static_cast<int>(i);
                    if (entry.IsDirectory) {
                        if (ImGui::IsMouseDoubleClicked(0)) {
                            enterDirectory = entry.Path;
                            break;
                        }
                    } else {
                        AssignInputBuffer(fileDlgFilenameBuffer_, entry.Name);
                        if (fileDlgMode_ == FileDialogMode::Open && ImGui::IsMouseDoubleClicked(0)) {
                            acceptedPath = ResolveFileDialogSelection();
                            break;
                        }
                    }
                }
            }
            ImGui::EndChild();

            if (enterDirectory.has_value()) {
                (void)SetFileDialogDirectory(*enterDirectory);
            }

            ImGui::SetNextItemWidth(-1.0f);
            const bool filenameEnter = ImGui::InputText("##filename",
                                                        fileDlgFilenameBuffer_.data(),
                                                        fileDlgFilenameBuffer_.size(),
                                                        ImGuiInputTextFlags_EnterReturnsTrue);
            if (!fileDlgMessage_.empty()) {
                ImGui::TextWrapped("%s", fileDlgMessage_.c_str());
            }
            ImGui::Separator();
            const char *okLabel = fileDlgMode_ == FileDialogMode::Open ? "Open" : "Save";
            if (!acceptedPath.has_value() && (filenameEnter || ImGui::Button(okLabel, ImVec2(120, 0)))) {
                acceptedPath = ResolveFileDialogSelection();
            }
            ImGui::SameLine();
            const bool cancel =
                ImGui::Button("Cancel", ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape);

            if (acceptedPath.has_value()) {
                ImGui::CloseCurrentPopup();
                fileDlgOpen_ = false;
                if (fileDlgCallback_) {
                    auto cb = std::move(fileDlgCallback_);
                    fileDlgCallback_ = nullptr;
                    cb(std::move(*acceptedPath));
                }
            } else if (cancel) {
                ImGui::CloseCurrentPopup();
                fileDlgOpen_ = false;
                fileDlgCallback_ = nullptr;
            }
            ImGui::EndPopup();
        } else {
            fileDlgOpen_ = false;
            fileDlgCallback_ = nullptr;
        }
    }
}

void
ImGuiOverlay::RenderPickDialog()
{
    if (pickDlgRequested_) {
        ImGui::OpenPopup("FractalSharkPickDialog");
        pickDlgRequested_ = false;
        pickDlgOpen_ = true;
    }

    if (pickDlgOpen_) {
        const ImGuiViewport *vp = ImGui::GetMainViewport();
        if (vp) {
            ImGui::SetNextWindowPos(
                ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
                ImGuiCond_Appearing,
                ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSize(
                ImVec2(std::min(vp->WorkSize.x * 0.7f, 700.0f), std::min(vp->WorkSize.y * 0.7f, 500.0f)),
                ImGuiCond_Appearing);
        }
        if (ImGui::BeginPopupModal("FractalSharkPickDialog", nullptr)) {
            ImGui::TextUnformatted(pickDlgTitle_.c_str());
            ImGui::Separator();
            if (pickDlgItems_.empty()) {
                ImGui::TextUnformatted("(no entries)");
            } else {
                ImGui::BeginChild(
                    "##items", ImVec2(0, -ImGui::GetFrameHeightWithSpacing() - 4.0f), true);
                for (size_t i = 0; i < pickDlgItems_.size(); ++i) {
                    const bool isSel = (pickDlgSelected_ == int(i));
                    if (ImGui::Selectable(
                            pickDlgItems_[i].c_str(), isSel, ImGuiSelectableFlags_AllowDoubleClick)) {
                        pickDlgSelected_ = int(i);
                        if (ImGui::IsMouseDoubleClicked(0)) {
                            ImGui::CloseCurrentPopup();
                            pickDlgOpen_ = false;
                            if (pickDlgCallback_) {
                                // Clear stored ownership before invoking client code: callbacks may
                                // immediately request another overlay dialog reentrantly.
                                auto cb = std::move(pickDlgCallback_);
                                pickDlgCallback_ = nullptr;
                                cb(size_t(i));
                            }
                            ImGui::EndChild();
                            ImGui::EndPopup();
                            goto pickDone;
                        }
                    }
                }
                ImGui::EndChild();
            }
            ImGui::Separator();
            const bool okEnabled = pickDlgSelected_ >= 0;
            if (!okEnabled)
                ImGui::BeginDisabled();
            const bool ok = ImGui::Button("OK", ImVec2(120, 0));
            if (!okEnabled)
                ImGui::EndDisabled();
            ImGui::SameLine();
            const bool cancel =
                ImGui::Button("Cancel", ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape);
            if (ok && okEnabled) {
                ImGui::CloseCurrentPopup();
                pickDlgOpen_ = false;
                if (pickDlgCallback_) {
                    auto cb = std::move(pickDlgCallback_);
                    pickDlgCallback_ = nullptr;
                    cb(size_t(pickDlgSelected_));
                }
            } else if (cancel) {
                ImGui::CloseCurrentPopup();
                pickDlgOpen_ = false;
                pickDlgCallback_ = nullptr;
            }
            ImGui::EndPopup();
        } else {
            pickDlgOpen_ = false;
            pickDlgCallback_ = nullptr;
        }
    }
pickDone:
}

void
ImGuiOverlay::RequestFormula(Formula::Editor draft, std::function<void(Formula::Editor)> apply)
{
    m_OpenPtx = false;
    m_FormulaDraft = std::move(draft);
    m_ApplyFormula = std::move(apply);
    m_FormulaError.clear();
    m_OpenFormula = true;
}

namespace {
// Run each action synchronously, including actions invoked by the file picker.
// Report a recoverable error in the originating editor and let ImGui finish
// its frame with the draft still available for correction.
void
RunEditorAction(std::string &diagnostic, auto &&action)
{
    try {
        action();
    } catch (const std::exception &error) {
        diagnostic = error.what();
    }
}
} // namespace

void
ImGuiOverlay::RenderPtx()
{
    auto &draft = m_PtxDraft;
    auto refresh = [&]() {
        m_PtxPage = 0;
        m_PtxPreview.clear();
        if (!draft.Ptx)
            return;
        auto &ptx = *draft.Ptx;
        m_PtxPrecision = ptx.Mode;
        m_PtxPreview = ptx.Prefix + ptx.Narrow + ptx.Middle + ptx.Wide + "}\n";
        m_PtxMessage = std::string(Formula::Name(ptx.Mode)) +
                       (draft.Perturbation ? " perturbation" : " direct") +
                       ". Select a body to edit. Apply PTX pins this precision.";
    };
    // The subwindow is a transaction. A failed load or compile retains the
    // draft, and closing without applying leaves the installed library alone.
    ImGui::SetNextWindowSize(ImVec2(880, 650), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Advanced - Edit PTX", &m_OpenPtx)) {
        ImGui::End();
        return;
    }
    ImGui::TextWrapped("%s", Formula::PtxWarning);
    if (draft.Stale())
        ImGui::TextUnformatted("Stale PTX. Save the old draft or regenerate from the formula.");
    ImGui::SetNextItemWidth(92);
    if (ImGui::BeginCombo("##ptxPrecision", Formula::Name(m_PtxPrecision))) {
        for (auto choice : Formula::Choices)
            if (choice != Formula::Precision::Auto &&
                ImGui::Selectable(Formula::Name(choice), choice == m_PtxPrecision))
                m_PtxPrecision = choice;
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    bool generate = ImGui::Button("Regenerate");
    ImGui::SameLine();
    if (ImGui::Button("Open PTX..."))
        RequestFileDialog("Open PTX",
                          FileDialogMode::Open,
                          "",
                          {{"FractalShark PTX", ".ptx"}},
                          [this](std::string path) {
                              RunEditorAction(m_PtxMessage, [&] {
                                  m_PtxDraft.OpenPtx(path);
                                  m_PtxPage = 0;
                                  m_PtxPreview.clear();
                                  m_PtxOverwrite.clear();
                              });
                          });
    ImGui::SameLine();
    ImGui::BeginDisabled(!draft.Ptx);
    if (ImGui::Button("Save PTX..."))
        RequestFileDialog("Save PTX",
                          FileDialogMode::Save,
                          "formula.ptx",
                          {{"FractalShark PTX", ".ptx"}},
                          [this](std::string path) {
                              RunEditorAction(m_PtxMessage, [&] {
                                  if (!std::filesystem::path(path).has_extension())
                                      path += ".ptx";
                                  if (std::filesystem::exists(path))
                                      m_PtxOverwrite = path;
                                  else {
                                      m_PtxDraft.Ptx->Save(path);
                                      m_PtxMessage = "PTX saved.";
                                  }
                              });
                          });
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!draft.Ptx || draft.Stale() || draft.Ptx->Mode != m_PtxPrecision);
    const bool compile = ImGui::Button("Compile");
    ImGui::EndDisabled();
    if (!m_PtxOverwrite.empty()) {
        ImGui::TextWrapped("Replace %s?", m_PtxOverwrite.c_str());
        if (ImGui::Button("Replace file")) {
            RunEditorAction(m_PtxMessage, [&] {
                draft.Ptx->Save(m_PtxOverwrite);
                m_PtxMessage = "PTX saved.";
            });
            m_PtxOverwrite.clear();
        }
        ImGui::SameLine();
        if (ImGui::Button("Keep file"))
            m_PtxOverwrite.clear();
    }
    RunEditorAction(m_PtxMessage, [&] {
        if (generate) {
            draft.Generate(m_PtxPrecision);
            refresh();
        } else if (draft.Ptx && m_PtxPreview.empty() && !m_PtxPage)
            refresh();
        if (compile)
            m_PtxMessage = Formula::CheckPtx(draft);
    });
    if (draft.Ptx) {
        ImGui::SetNextItemWidth(250);
        if (ImGui::Combo(
                "##counter",
                &m_PtxPage,
                "Full module (read only)\0formula32 - 32-bit counter\0formula64 - 64-bit counter\0") &&
            m_PtxPage == 0)
            refresh();
        ImGui::SameLine();
        ImGui::Text("Module precision: %s", Formula::Name(draft.Ptx->Mode));
        if (draft.Ptx->Mode != m_PtxPrecision)
            ImGui::TextUnformatted("Regenerate to change the module precision.");
        auto &body = m_PtxPage == 0   ? m_PtxPreview
                     : m_PtxPage == 1 ? draft.Ptx->Narrow
                                      : draft.Ptx->Wide;
        // Use ImGui's resize callback so large modules only grow on edits.
        auto resize = [](ImGuiInputTextCallbackData *data) -> int {
            auto &buffer = *static_cast<std::string *>(data->UserData);
            buffer.resize(static_cast<size_t>(data->BufTextLen));
            data->Buf = buffer.data();
            return 0;
        };
        ImGui::PushID(m_PtxPage);
        if (ImGui::InputTextMultiline(
                "##ptx",
                body.data(),
                body.capacity() + 1,
                ImVec2(
                    -1,
                    std::max(100.f,
                             ImGui::GetContentRegionAvail().y - 7 * ImGui::GetFrameHeightWithSpacing())),
                m_PtxPage ? ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_AllowTabInput
                          : ImGuiInputTextFlags_ReadOnly,
                resize,
                &body)) {
            draft.Override = false;
            m_PtxMessage.clear();
        }
        ImGui::PopID();
    }
    ImGui::BeginChild("##diagnostics", ImVec2(-1, 4 * ImGui::GetFrameHeightWithSpacing()));
    ImGui::TextWrapped("%s", m_PtxMessage.c_str());
    ImGui::EndChild();
    ImGui::BeginDisabled(!draft.Ptx || draft.Stale() || draft.Ptx->Mode != m_PtxPrecision);
    if (ImGui::Button("Apply PTX")) {
        RunEditorAction(m_PtxMessage, [&] {
            draft.UsePtx();
            m_ApplyFormula(draft);
            m_OpenPtx = false;
            m_OpenFormula = false;
        });
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Back to Formula")) {
        m_FormulaDraft = draft;
        m_OpenPtx = false;
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel"))
        m_OpenPtx = false;
    ImGui::End();
}

void
ImGuiOverlay::RenderFormula()
{
    if (!m_OpenFormula)
        return;
    if (m_OpenPtx) {
        RenderPtx();
        return;
    }
    auto &draft = m_FormulaDraft;
    const auto load = [this](const std::filesystem::path &path) {
        RunEditorAction(m_FormulaError, [&] {
            m_FormulaDraft.Load(Formula::ReadFileText(path));
            m_FormulaDraft.Path = path;
            m_FormulaError.clear();
        });
    };
    ImGui::SetNextWindowSize(ImVec2(680, 510), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Custom Formula", &m_OpenFormula)) {
        ImGui::SetNextItemWidth(155);
        if (ImGui::BeginCombo("##examples", "Examples...")) {
            size_t index = 0;
            for (const auto &example : Formula::Examples()) {
                if (ImGui::Selectable(example.Name.data())) {
                    draft.SelectExample(index);
                    m_FormulaError.clear();
                }
                ++index;
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Button("Load..."))
            RequestFileDialog("Load Formula",
                              FileDialogMode::Open,
                              "",
                              {{"Formula (*.txt)", ".txt"}, {"All files", ""}},
                              load);
        ImGui::SameLine();
        ImGui::BeginDisabled(draft.Path.empty());
        if (ImGui::Button("Reload"))
            load(draft.Path);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::SetNextItemWidth(92);
        if (ImGui::BeginCombo("Precision", Formula::Name(draft.Requested))) {
            for (auto choice : Formula::Choices)
                if (ImGui::Selectable(Formula::Name(choice), choice == draft.Requested))
                    draft.Requested = choice;
            ImGui::EndCombo();
        }
        // ImGui owns the editing buffer while focused. Strip spare capacity
        // before parsing so the formula always has the same length as on disk.
        ImGui::Checkbox("Perturbation", &draft.Perturbation);
        ImGui::SameLine();
        if (ImGui::Button("Advanced: Edit PTX...")) {
            m_PtxDraft = draft;
            m_PtxPreview.clear();
            m_PtxPage = 0;
            m_PtxMessage.clear();
            m_PtxOverwrite.clear();
            m_PtxPrecision = draft.Requested == Formula::Precision::Auto ? Formula::Precision::Float
                                                                         : draft.Requested;
            m_OpenPtx = true;
            if (!draft.Ptx) {
                RunEditorAction(m_PtxMessage, [&] { m_PtxDraft.Generate(m_PtxPrecision); });
            }
        }
        if (draft.Ptx) {
            ImGui::SameLine();
            ImGui::TextUnformatted(draft.Stale()    ? "Stale PTX draft"
                                   : draft.Override ? "Edited PTX active"
                                                    : "PTX draft available");
        }
        auto edit = [](const char *label, std::string &text, float height) {
            text.resize(Formula::MaxSourceBytes + 1, '\0');
            ImGui::InputTextMultiline(label, text.data(), text.size(), ImVec2(-1, height));
            text.resize(std::char_traits<char>::length(text.c_str()));
        };
        const float footer = 3 * ImGui::GetFrameHeightWithSpacing();
        if (draft.Perturbation) {
            const float height = std::max(
                70.0f,
                (ImGui::GetContentRegionAvail().y - footer - 2 * ImGui::GetFrameHeightWithSpacing()) *
                    0.5f);
            ImGui::TextUnformatted("Reference (MPIR)");
            edit("##reference", draft.Reference, height);
            ImGui::TextUnformatted("Delta (GPU)");
            edit("##delta", draft.Delta, height);
        } else
            edit("##formula", draft.Source, -footer);
        if (ImGui::Button("Apply Formula")) {
            RunEditorAction(m_FormulaError, [&] {
                draft.Override = false;
                m_ApplyFormula(draft);
                m_OpenFormula = false;
            });
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            m_OpenFormula = false;
        ImGui::TextWrapped("%s", m_FormulaError.c_str());
    }
    ImGui::End();
}

void
ImGuiOverlay::RenderEnterLocationDialog()
{
    if (locDlgRequested_) {
        ImGui::OpenPopup("FractalSharkLocationDialog");
        locDlgRequested_ = false;
        locDlgOpen_ = true;
    }

    if (locDlgOpen_) {
        const ImGuiViewport *vp = ImGui::GetMainViewport();
        if (vp) {
            ImGui::SetNextWindowPos(
                ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
                ImGuiCond_Appearing,
                ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSize(ImVec2(std::min(vp->WorkSize.x * 0.8f, 900.0f), 0.0f),
                                     ImGuiCond_Appearing);
        }
        if (ImGui::BeginPopupModal(
                "FractalSharkLocationDialog", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted("Enter location:");
            ImGui::Separator();
            auto editField = [](const char *label, std::string &s) {
                if (s.size() < 4096)
                    s.resize(4096, '\0');
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::InputText(label, s.data(), s.size());
            };
            editField("Real (X)##real", locDlgReal_);
            editField("Imag (Y)##imag", locDlgImag_);
            editField("Zoom##zoom", locDlgZoom_);
            editField("Iterations##iters", locDlgIters_);
            if (!locDlgMessage_.empty()) {
                ImGui::TextWrapped("%s", locDlgMessage_.c_str());
            }
            ImGui::Separator();
            const bool ok = ImGui::Button("OK", ImVec2(120, 0));
            ImGui::SameLine();
            const bool cancel =
                ImGui::Button("Cancel", ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape);
            if (ok) {
                std::string r(locDlgReal_.c_str());
                std::string i(locDlgImag_.c_str());
                std::string z(locDlgZoom_.c_str());
                std::string it(locDlgIters_.c_str());
                if (!r.empty() && !i.empty() && !z.empty() && locDlgCallback_) {
                    uint64_t iters = 0;
                    const auto [end, error] = std::from_chars(it.data(), it.data() + it.size(), iters);
                    if (error != std::errc{} || end != it.data() + it.size()) {
                        locDlgMessage_ = "Iterations must be a non-negative integer.";
                    } else {
                        ImGui::CloseCurrentPopup();
                        locDlgOpen_ = false;
                        locDlgMessage_.clear();
                        auto cb = std::move(locDlgCallback_);
                        locDlgCallback_ = nullptr;
                        cb(std::move(r), std::move(i), std::move(z), iters);
                    }
                } else {
                    locDlgMessage_ = "Real, imaginary, and zoom values are required.";
                }
            } else if (cancel) {
                ImGui::CloseCurrentPopup();
                locDlgOpen_ = false;
                locDlgCallback_ = nullptr;
            }
            ImGui::EndPopup();
        } else {
            locDlgOpen_ = false;
            locDlgCallback_ = nullptr;
        }
    }
}

void
ImGuiOverlay::RenderReferencePrecisionDialog()
{
    const char *title =
        m_ReferencePrecisionGuard ? "Hierarchical Guard Bits" : "Override Reference Orbit Precision";
    if (m_ReferencePrecisionRequested) {
        ImGui::OpenPopup(title);
        m_ReferencePrecisionRequested = false;
        m_ReferencePrecisionOpen = true;
    }
    if (!m_ReferencePrecisionOpen) {
        return;
    }
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        m_ReferencePrecisionOpen = false;
        m_ReferencePrecisionCallback = nullptr;
        return;
    }
    ImGui::TextUnformatted(m_ReferencePrecisionGuard ? "Extra arithmetic bits (0 = Off)"
                                                     : "Reference orbit precision in bits (0 = Auto)");
    if (ImGui::IsWindowAppearing()) {
        ImGui::SetKeyboardFocusHere();
    }
    const bool enter =
        ImGui::InputText("##referencePrecision",
                         m_ReferencePrecisionText.data(),
                         m_ReferencePrecisionText.size(),
                         ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    if (ImGui::Button(m_ReferencePrecisionGuard ? "Fill from Auto" : "Use Current Precision")) {
        AssignInputBuffer(m_ReferencePrecisionText, std::to_string(m_ReferencePrecisionFill));
        m_ReferencePrecisionError.clear();
    }
    if (!m_ReferencePrecisionError.empty()) {
        ImGui::TextWrapped("%s", m_ReferencePrecisionError.c_str());
    }
    const bool ok = ImGui::Button("OK") || enter;
    ImGui::SameLine();
    const bool cancel = ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape);
    std::optional<uint64_t> bits;
    if (ok && !cancel) {
        bits =
            PortableCommandHandlers::ParseReferencePrecisionOverride(m_ReferencePrecisionText.c_str());
        if (!bits) {
            m_ReferencePrecisionError = PortableCommandHandlers::ReferencePrecisionOverrideError();
        }
    }
    if (bits || cancel) {
        ImGui::CloseCurrentPopup();
        m_ReferencePrecisionOpen = false;
        auto callback = std::move(m_ReferencePrecisionCallback);
        if (bits && callback) {
            callback(*bits);
        }
    }
    ImGui::EndPopup();
}

void
ImGuiOverlay::RenderContextMenu()
{
    FractalCommand contextCommand = FractalCommand::None;
    if (contextMenuRequested_) {
        ImGui::OpenPopup("FractalSharkContextMenu");
        contextMenuRequested_ = false;
        contextMenuOpen_ = true;
    }

    if (contextMenuOpen_) {
        if (contextMenuApplyPosition_) {
            ImGui::SetNextWindowPos(ImVec2(float(contextMenuX_), float(contextMenuY_)),
                                    ImGuiCond_Always);
            contextMenuApplyPosition_ = false;
        }
        if (ImGui::BeginPopup("FractalSharkContextMenu")) {
            (void)RenderContextMenuNodes(GetMenuNodes(), *menuState_, contextCommand);
            ImGui::EndPopup();
        } else {
            contextMenuOpen_ = false;
        }
    }

    if (contextCommand != FractalCommand::None) {
        contextMenuOpen_ = false;
        if (!commandHandlers_) {
            throw FractalSharkSeriousException("Context-menu command handlers are not initialized");
        }
        commandHandlers_->ExecuteCommand(contextCommand);
    }
}

void
ImGuiOverlay::RenderDragRect()
{
    if (dragRectActive_) {
        ImDrawList *fg = ImGui::GetForegroundDrawList();
        if (fg) {
            ImVec2 p0(float(std::min(dragX0_, dragX1_)), float(std::min(dragY0_, dragY1_)));
            ImVec2 p1(float(std::max(dragX0_, dragX1_)), float(std::max(dragY0_, dragY1_)));
            fg->AddRect(p0, p1, IM_COL32(255, 255, 255, 255), 0.0f, 0, 3.0f);
            fg->AddRect(p0, p1, IM_COL32(0, 0, 0, 255), 0.0f, 0, 1.0f);
        }
    }
}

bool
ImGuiOverlay::WantsTick() const
{
    if (!ctx_) {
        throw FractalSharkSeriousException("ImGui overlay has no context");
    }
    // The X event loop otherwise sleeps until render-pool work arrives.  Keep presentation ticking
    // while an overlay can animate, consume input, or transition a queued request into an open popup.
    return m_About.has_value() || m_OpenFormula || inputPending_ || dragRectActive_ ||
           contextMenuRequested_ || infoModalRequested_ || infoModalOpen_ || fileDlgRequested_ ||
           fileDlgOpen_ || pickDlgRequested_ || pickDlgOpen_ || locDlgRequested_ || locDlgOpen_ ||
           m_ReferencePrecisionRequested || m_ReferencePrecisionOpen;
}

} // namespace FractalShark::Linux
