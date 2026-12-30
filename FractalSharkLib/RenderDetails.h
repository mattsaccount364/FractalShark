#pragma once

#include <string>

namespace FractalShark {

// One immutable frame supplies every representation. Body is the compact
// single-column report, Clipboard adds the full-precision location. A live
// progress message has no separate rendering and reference sections.
struct RenderDetailsReport {
    std::string Body;
    std::string Clipboard;
    std::string Rendering;
    std::string Reference;
    std::string CopyStatus;

    // Retry the same snapshot even if another frame has since been displayed.
    void CopyAll();
};

} // namespace FractalShark
