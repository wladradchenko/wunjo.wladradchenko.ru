// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "widgets/quickmenu.h"
#include "editortoolbar.h"
#include "audiomixer/mixercontrols.h"
#include "core.h"
#include "project/dialogs/clipduration.h"
#include "wunjosettings.h"
#include "widgets/rendertask.h"

#include <KSelectAction>
#include <QAction>
#include "widgets/menumodel.h"
#include "widgets/kdemenus.h"
#include <QQuickItem>
#include <QQuickWindow>

using namespace Qt::StringLiterals;

EditorToolBar::EditorToolBar(QObject *parent, bool monitor)
    : QuickPanel(Core::sharedQmlEngine(), parent)
{
    setInitialProperties({{u"entries"_s, QVariantList{}}, {u"backend"_s, QVariant::fromValue(this)}, {u"monitor"_s, monitor},
                          {u"meter"_s, QVariant::fromValue(monitor ? new MixerControls(this) : nullptr)}});
    loadFromModule(u"online.wunjo.make"_s, u"EditorToolBar"_s);
    connect(rootObject(), SIGNAL(menuRequested(int,QPointF)), this, SLOT(openMenu(int,QPointF)));
    if (monitor) {
        refreshFormat();
        connect(pCore.get(), &Core::updateProjectTimecode, this, &EditorToolBar::refreshFormat);
        connect(rootObject(), SIGNAL(seek(int)), this, SIGNAL(seekRequested(int)));
    }
}

EditorToolBar::~EditorToolBar()
{
    // The meter and timecode belong to this controller and must outlive their bindings.
    unload();
}

void EditorToolBar::setOption(const char *key, const QVariant &value)
{
    if (rootObject()) {
        rootObject()->setProperty(key, value);
    }
}

void EditorToolBar::refreshFormat()
{
    auto *format = new ClipDuration(pCore->timecode(), WunjoSettings::frametimecode());
    format->setParent(this);
    setOption("timecode", QVariant::fromValue(format));
    delete m_timecode;
    m_timecode = format;
    Q_EMIT displayChanged(displayText());
}

void EditorToolBar::setFrame(int frame)
{
    m_frame = qMax(0, frame);
    setOption("frame", m_frame);
    Q_EMIT displayChanged(displayText());
}

void EditorToolBar::setOffset(int offset)
{
    m_offset = offset;
    setOption("offset", offset);
    Q_EMIT displayChanged(displayText());
}

void EditorToolBar::setMaximum(int maximum)
{
    setOption("maximum", maximum > 0 ? maximum : INT_MAX);
}

QString EditorToolBar::displayText() const
{
    return m_timecode->formatFrame(m_frame, m_offset);
}

void EditorToolBar::focusTimecode()
{
    focusPanel();
    QMetaObject::invokeMethod(rootObject(), "focusTimecode");
}

QString EditorToolBar::iconName(QAction *action) const
{
    return action ? action->icon().name() : QString();
}

void EditorToolBar::addControl(const QString &kind, QAction *action, MenuModel *menu, const QString &symbol)
{
    QVariantMap entry{{u"kind"_s, kind}, {u"action"_s, QVariant::fromValue(action)}, {u"symbol"_s, symbol}};
    if (action) {
        if (auto *task = action->findChild<RenderTask *>(Qt::FindDirectChildrenOnly)) {
            entry.insert(u"task"_s, QVariant::fromValue(task));
        }
    }
    m_entries.append(entry);
    m_menus.append(menu);
}

void EditorToolBar::addCommand(QAction *action, MenuModel *menu)
{
    if (action) {
        auto *branch = menu ? menu : KdeMenus::forAction(action);
        addControl(menu ? u"split"_s : branch ? u"menu"_s : u"action"_s, action, branch);
    }
}

void EditorToolBar::publish()
{
    setOption("entries", m_entries);
}

void EditorToolBar::openMenu(int index, QPointF anchor)
{
    if (auto menu = m_menus.value(index)) {
        auto *host = rootObject();
        const QPointF position = host->mapToGlobal(anchor);
        // A docked video surface is a native child window. Qt popups need a
        // top-level transient parent, including when the dock is detached.
        if (m_timecode && host->window() && !host->window()->isTopLevel()) {
            if (auto *workspace = host->property("workspace").value<QQuickItem *>()) {
                host = workspace;
            }
        }
        auto *popup = QuickMenu::popup(menu, host, position);
        if (m_timecode && popup) {
            setOption("menuOpen", true);
            connect(popup, &QObject::destroyed, this, [this]() { setOption("menuOpen", false); });
        }
    }
}

void EditorToolBar::setCommands(const QList<QAction *> &actions, int size)
{
    m_commands.clear();
    for (auto *action : actions) {
        m_commands << action;
    }
    setOption("iconSize", size);
    rebuildTimeline();
}

void EditorToolBar::rebuildTimeline()
{
    m_entries.clear();
    m_menus.clear();
    for (const auto &entry : std::as_const(m_commands)) {
        auto *action = entry.data();
        if (!action) {
            addControl(u"spacer"_s);
            continue;
        }
        if (action->isSeparator()) {
            addControl(u"separator"_s);
        } else if (auto *choice = qobject_cast<KSelectAction *>(action)) {
            if (action->objectName() == u"timeline_timecode") {
                addControl(u"clock"_s, choice, KdeMenus::forAction(choice));
            } else {
                connect(choice, &KSelectAction::indexTriggered, this, &EditorToolBar::rebuildTimeline, Qt::UniqueConnection);
                addControl(u"mode"_s, choice->currentAction() ? choice->currentAction() : choice, KdeMenus::forAction(choice));
            }
        } else if (auto *menu = KdeMenus::forAction(action)) {
            addControl(u"menu"_s, action, menu);
        } else if (action->icon().isNull()) {
            addControl(u"text"_s, action);
        } else {
            addCommand(action);
        }
    }
    publish();
}
