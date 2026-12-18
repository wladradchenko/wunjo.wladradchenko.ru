// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "scopes/colorscopes/videoscopegraph.h"

class QuickPanel;
class QUndoGroup;
class QAction;

namespace WorkspacePanels {
struct Scope {
    QuickPanel *panel;
    VideoScopeGraph *graph;
};

QuickPanel *screenGrab(QObject *parent, QAction &record, QAction &configure);
QuickPanel *undoHistory(QObject *parent, QUndoGroup &group, QAction &clear);
Scope videoScope(QObject *parent, VideoScopeGraph::Kind kind);
}
