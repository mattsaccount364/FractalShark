// OpenGLContext.h
#pragma once

namespace FractalShark {

namespace Platform {
class NativeOpenGLContext;
}

} // namespace FractalShark
#include "PlatformTypes.h"

#include <cstddef>
#include <memory>
#include <string_view>

// GL types needed in the header (avoids including GL/gl.h which needs windows.h on Win32)
namespace FractalShark {

using GLint = int;

struct OpenGlContext {
    void *m_NativeWindow{};
    std::unique_ptr<FractalShark::Platform::NativeOpenGLContext> m_NativeContext;
    bool m_Valid{};
    bool m_IsSoftwareRenderer{};
    GLint m_MaxTextureSize{};
    FractalShark::Platform::ScreenRect m_CachedRect{};

public:
    OpenGlContext(void *nativeWindow);
    ~OpenGlContext();

    bool MakeCurrent() noexcept;
    void SwapBuffers();

    void glResetView();
    void glResetViewDim(size_t width, size_t height);
    bool IsValid() const;
    static bool IsKnownSoftwareRendererName(std::string_view rendererName);
    bool IsSoftwareRenderer() const;
    GLint GetMaxTextureSize() const;
    void DrawGlBox(bool swapBuffers = true);
};

} // namespace FractalShark
