// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
class QWindow;

namespace EditorDialogs {
void notifications(QWindow *owner);
void about(QWindow *owner, bool kde);
void contextHelp(QWindow *owner);
}
