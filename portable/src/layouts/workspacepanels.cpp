// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "workspacepanels.h"
#include "core.h"
#include "undohistorymodel.h"
#include "widgets/quickpanel.h"
#include "wunjosettings.h"
#include <QAction>
#include <QQuickItem>
#include <KLocalizedString>

using namespace Qt::StringLiterals;

QuickPanel *WorkspacePanels::screenGrab(QObject *parent, QAction &record, QAction &configure)
{
    auto *panel = new QuickPanel(Core::sharedQmlEngine(), parent);
    panel->setInitialProperties({{u"record"_s, QVariant::fromValue(&record)}, {u"configure"_s, QVariant::fromValue(&configure)},
                                 {u"fullScreen"_s, WunjoSettings::grab_capture_type() == 0}});
    panel->loadFromModule(u"online.wunjo.make"_s, u"ScreenGrabPanel"_s);
    if (auto *root = panel->rootObject()) {
        QObject::connect(WunjoSettings::self(), &WunjoSettings::grab_capture_typeChanged, root, [root] {
            root->setProperty("fullScreen", WunjoSettings::grab_capture_type() == 0);
        });
    }
    return panel;
}

QuickPanel *WorkspacePanels::undoHistory(QObject *parent, QUndoGroup &group, QAction &clear)
{
    auto *panel = new QuickPanel(Core::sharedQmlEngine(), parent);
    auto *history = new UndoHistoryModel(group, clear, i18n("Clean"), panel);
    panel->setInitialProperties({{u"history"_s, QVariant::fromValue(history)}, {u"savedLabel"_s, i18nc("@label Saved state in the undo history", "Saved")}});
    panel->loadFromModule(u"online.wunjo.make"_s, u"UndoHistory"_s);
    return panel;
}

WorkspacePanels::Scope WorkspacePanels::videoScope(QObject *parent, VideoScopeGraph::Kind kind)
{
    auto *panel = new QuickPanel(Core::sharedQmlEngine(), parent);
    auto *graph = new VideoScopeGraph(kind);
    graph->setParent(panel);
    QObject::connect(pCore.get(), &Core::updatePalette, graph, &VideoScopeGraph::invalidate);
    panel->setInitialProperties({{u"graph"_s, QVariant::fromValue(graph)}});
    panel->loadFromModule(u"online.wunjo.make"_s, u"VideoScopePanel"_s);
    return {panel, graph};
}
