#include "Exceptions.h"
#include <algorithm>

namespace FractalShark {

FractalSharkSeriousException::FractalSharkSeriousException(const char *msg)
{
    if (msg == nullptr) {
        m_msg[0] = '\0';
    } else {
        const auto length = std::min(std::strlen(msg), static_cast<size_t>(MsgBufSize - 1));
        std::memcpy(m_msg, msg, length);
        m_msg[length] = '\0';
    }
}

FractalSharkSeriousException::FractalSharkSeriousException(const std::string &msg)
    : FractalSharkSeriousException(msg.c_str())
{
}

} // namespace FractalShark
