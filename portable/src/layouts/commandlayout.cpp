// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "commandlayout.h"
#include "commandfile.h"
#include "editorcommands.h"
#include "monitor/editortoolbar.h"
#include "widgets/kdemenus.h"
#include "widgets/menumodel.h"

#include <KActionCollection>
#include <KIconLoader>
#include <KLocalizedString>
#include <KConfigGroup>
#include <KSharedConfig>
#include <KXMLGUIFactory>
#include <QAction>
#include <QQuickItem>

using namespace Qt::StringLiterals;

namespace {
const auto mainBar = u"mainToolBar"_s;
const auto timelineBar = u"timelineToolBar"_s;

KConfigGroup toolbarGroup(const QString &name)
{
    return KSharedConfig::openConfig()->group("MainWindow").group(u"Toolbar "_s + name);
}

QDomElement toolbarNode(const QDomDocument &doc, const QString &name)
{
    for (auto node = doc.documentElement().firstChildElement(u"ToolBar"_s); !node.isNull(); node = node.nextSiblingElement(u"ToolBar"_s)) {
        if (node.attribute(u"name"_s) == name) {
            return node;
        }
    }
    return {};
}

QStringList toolbarItems(const QDomElement &bar)
{
    QStringList result;
    for (auto item = bar.firstChildElement(); !item.isNull(); item = item.nextSiblingElement()) {
        if (item.tagName() == u"Action") {
            result << item.attribute(u"name"_s);
        } else if (item.tagName() == u"Separator" || item.tagName() == u"Spacer") {
            result << item.tagName();
        }
    }
    return result;
}

QString menuTitle(const QDomElement &node)
{
    const auto label = node.firstChildElement(u"text"_s);
    if (label.isNull()) {
        return {};
    }
    const auto domain = label.attribute(u"translationDomain"_s, u"wunjo"_s).toUtf8();
    const auto text = label.text().toUtf8();
    return label.hasAttribute(u"context"_s) ? i18ndc(domain.constData(), label.attribute(u"context"_s).toUtf8().constData(), text.constData())
                                            : i18nd(domain.constData(), text.constData());
}
}

CommandLayout::CommandLayout(EditorCommands &commands, QObject *parent)
    : QObject(parent)
    , m_commands(commands)
    , m_root(new MenuModel(this))
    , m_separator(new QAction(this))
{
    m_separator->setSeparator(true);
    m_commands.loadLayout();
    const auto doc = m_commands.domDocument();
    populate(m_root, doc.documentElement().firstChildElement(u"MenuBar"_s));
    for (auto node = doc.documentElement().firstChildElement(u"Menu"_s); !node.isNull(); node = node.nextSiblingElement(u"Menu"_s)) {
        auto *group = new MenuModel(this);
        m_menus.insert(node.attribute(u"name"_s), group);
        populate(group, node);
    }
    for (const auto &name : {timelineBar, mainBar}) {
        auto items = toolbarItems(toolbarNode(doc, name));
        // Older user layouts stored an empty main toolbar, even after editing shortcuts.
        if (name == mainBar && items.isEmpty()) {
            items = toolbar(mainBar, true);
        }
        m_toolbars.insert(name, items);
    }
}

void CommandLayout::populate(MenuModel *group, const QDomElement &element)
{
    for (auto item = element.firstChildElement(); !item.isNull(); item = item.nextSiblingElement()) {
        const auto name = item.attribute(u"name"_s);
        const auto tag = item.tagName();
        if (tag == u"Menu") {
            auto *branch = group->addMenu(menuTitle(item));
            branch->menuAction()->setObjectName(name);
            m_menus.insert(name, branch);
            populate(branch, item);
        } else if (tag == u"Action") {
            if (auto *action = m_commands.action(name)) {
                KdeMenus::forAction(action);
                // XMLGUI merges standard actions and application actions.
                // A repeated command takes the position of its last occurrence.
                group->insertAction(nullptr, action);
            }
        } else if (tag == u"Separator") {
            group->addSeparator();
        } else if (tag == u"ActionList") {
            // Keep a stable insertion point when an extension replaces a list.
            auto *anchor = group->addSeparator();
            anchor->setVisible(false);
            m_lists.insert(name, {group, anchor, {}});
        } else if (tag == u"Merge" && name == u"StandardToolBarMenuHandler") {
            auto *toggle = group->addAction(i18n("Show Toolbar"));
            toggle->setObjectName(mainBar);
            toggle->setCheckable(true);
            toggle->setChecked(!toolbarGroup(mainBar).readEntry("Hidden", true));
            connect(toggle, &QAction::toggled, this, &CommandLayout::showMainBar);
        }
    }
}

MenuModel *CommandLayout::menu(const QString &name) const
{
    return m_menus.value(name);
}

QList<QAction *> CommandLayout::headings() const
{
    return m_root->actions();
}

void CommandLayout::setList(const QString &name, const QList<QAction *> &actions)
{
    auto it = m_lists.find(name);
    if (it == m_lists.end()) {
        return;
    }
    for (const auto &item : std::as_const(it->items)) {
        if (item) {
            it->parent->removeAction(item);
        }
    }
    it->items.clear();
    for (auto *action : actions) {
        KdeMenus::forAction(action);
        it->parent->insertAction(it->anchor, action);
        it->items.append(action);
    }
}

void CommandLayout::bindTimeline(EditorToolBar *bar)
{
    m_views.insert(timelineBar, bar);
    updateBar(timelineBar);
}

void CommandLayout::bindMain(EditorToolBar *bar)
{
    m_views.insert(mainBar, bar);
    updateBar(mainBar);
    bar->rootObject()->parentItem()->setVisible(!toolbarGroup(mainBar).readEntry("Hidden", true));
}

void CommandLayout::showMainBar(bool show)
{
    toolbarGroup(mainBar).writeEntry("Hidden", !show);
    m_views.value(mainBar)->rootObject()->parentItem()->setVisible(show);
}

int CommandLayout::defaultIconSize() const
{
    return KIconLoader::global()->currentSize(KIconLoader::Toolbar);
}

int CommandLayout::iconSize() const
{
    return toolbarGroup(timelineBar).readEntry("IconSize", defaultIconSize());
}

void CommandLayout::setIconSize(int size)
{
    toolbarGroup(timelineBar).writeEntry("IconSize", size);
    updateBar(timelineBar);
}

QStringList CommandLayout::toolbar(const QString &name, bool defaults) const
{
    return defaults ? toolbarItems(toolbarNode(CommandFile::read(u":/kxmlgui5/wunjo/ui.rc"_s), name)) : m_toolbars.value(name);
}

void CommandLayout::updateBar(const QString &name)
{
    auto *view = m_views.value(name);
    if (!view) {
        return;
    }
    QList<QAction *> actions;
    const auto items = toolbar(name);
    for (const auto &id : items) {
        if (id == u"Separator") {
            actions << m_separator;
        } else if (id == u"Spacer") {
            actions << nullptr;
        } else if (auto *action = m_commands.action(id)) {
            actions << action;
        }
    }
    view->setCommands(actions, name == timelineBar ? iconSize() : defaultIconSize());
}

bool CommandLayout::saveToolbars(const QHash<QString, QStringList> &bars, const QVariantMap &overrides)
{
    auto doc = CommandFile::local(m_commands);
    for (auto it = bars.cbegin(); it != bars.cend(); ++it) {
        auto bar = toolbarNode(doc, it.key());
        if (bar.isNull()) {
            return false;
        }
        for (auto item = bar.firstChildElement(); !item.isNull();) {
            const auto next = item.nextSiblingElement();
            if (item.tagName() == u"Action" || item.tagName() == u"Separator" || item.tagName() == u"Spacer") {
                bar.removeChild(item);
            }
            item = next;
        }
        for (const auto &id : it.value()) {
            const bool special = id == u"Separator" || id == u"Spacer";
            auto entry = doc.createElement(special ? id : u"Action"_s);
            if (!special) {
                entry.setAttribute(u"name"_s, id);
            }
            bar.appendChild(entry);
        }
    }
    if (!overrides.isEmpty()) {
        auto group = CommandFile::properties(doc, u"Default"_s);
        for (auto it = overrides.cbegin(); it != overrides.cend(); ++it) {
            auto entry = KXMLGUIFactory::findActionByName(group, it.key(), true);
            const auto fields = it.value().toMap();
            for (const auto &key : {u"icon"_s, u"iconText"_s}) {
                if (fields.contains(key)) {
                    entry.setAttribute(key, fields.value(key).toString());
                }
            }
        }
    }
    if (!CommandFile::write(doc, m_commands.localXMLFile())) {
        return false;
    }
    for (auto it = overrides.cbegin(); it != overrides.cend(); ++it) {
        if (auto *action = m_commands.action(it.key())) {
            const auto fields = it.value().toMap();
            if (fields.contains(u"icon"_s)) {
                action->setIcon(QIcon::fromTheme(fields.value(u"icon"_s).toString()));
            }
            if (fields.contains(u"iconText"_s)) {
                action->setIconText(fields.value(u"iconText"_s).toString());
            }
        }
    }
    for (auto it = bars.cbegin(); it != bars.cend(); ++it) {
        m_toolbars.insert(it.key(), it.value());
        updateBar(it.key());
    }
    return true;
}
