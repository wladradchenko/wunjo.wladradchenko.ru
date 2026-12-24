// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QSGRendererInterface>

namespace Wunjo {
// The editor's video monitor and the offscreen scene worker share a default.
inline constexpr QSGRendererInterface::GraphicsApi graphicsApi =
#if defined(Q_OS_WIN)
    QSGRendererInterface::Direct3D11;
#elif defined(Q_OS_MACOS)
    QSGRendererInterface::Metal;
#else
    QSGRendererInterface::OpenGL;
#endif
}
