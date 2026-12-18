// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "commandsettings.h"
#include "commandfile.h"
#include "commandlayout.h"
#include "editorcommands.h"
#include "bin/mediabrowser.h"
#include "core.h"
#include "keysequencehandler.h"
#include "project/dialogs/filepicker.h"

#include <KActionCategory>
#include <KActionCollection>
#include <KLocalizedString>
#include "dialogs/localresources.h"
#include <KConfigGroup>
#include <KSharedConfig>
#include <QAction>
#include <QDesktopServices>
#include <QDir>
#include <QPdfWriter>
#include <QQuickView>
#include <QScreen>
#include <QSaveFile>
#include <QSortFilterProxyModel>
#include <QStandardItemModel>
#include <QStandardPaths>
#include <QTextDocument>
#include <algorithm>

using namespace Qt::StringLiterals;

namespace {
enum ShortcutRole { CommandRole = Qt::UserRole + 1, SearchRole };

void setCommand(QStandardItem *item, const QVariantMap &command)
{
    item->setData(command, CommandRole);
    const QStringList fields{item->text(), command.value(u"id"_s).toString(), command.value(u"primary"_s).toString(),
                             command.value(u"alternate"_s).toString()};
    item->setData(fields.join(u'\n'), SearchRole);
}

QStandardItem *appendGroup(QStandardItem *parent, const QString &label)
{
    auto *group = new QStandardItem(label);
    group->setData(label, SearchRole);
    parent->appendRow(group);
    return group;
}

QString userFolder()
{
    return QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + u"/shortcuts/"_s;
}

QString label(QAction *action)
{
    return KLocalizedString::removeAcceleratorMarker(action->text()).trimmed();
}

QString encode(const QList<QKeySequence> &keys)
{
    return keys.isEmpty() ? u"none"_s : QKeySequence::listToString(keys);
}

bool writeScheme(const QString &path, const CommandFile::Keys &keys)
{
    QDomDocument doc;
    auto root = doc.createElement(u"gui"_s);
    root.setAttribute(u"name"_s, u"wunjo"_s);
    root.setAttribute(u"version"_s, 1);
    doc.appendChild(root);
    auto group = CommandFile::properties(doc, u"Default"_s);
    auto names = keys.keys();
    names.sort();
    for (const auto &name : std::as_const(names)) {
        auto entry = doc.createElement(u"Action"_s);
        entry.setAttribute(u"name"_s, name);
        entry.setAttribute(u"shortcut"_s, encode(keys.value(name)));
        group.appendChild(entry);
    }
    return CommandFile::write(doc, path);
}

bool overlaps(const QKeySequence &a, const QKeySequence &b)
{
    return !a.isEmpty() && !b.isEmpty() && (a.matches(b) != QKeySequence::NoMatch || b.matches(a) != QKeySequence::NoMatch);
}
}

CommandSettings::CommandSettings(CommandLayout *layout)
    : QObject(layout)
    , m_layout(layout)
    , m_shortcutTree(new QSortFilterProxyModel(this))
    , m_keys(layout->commands().shortcuts())
    , m_scheme(KSharedConfig::openConfig()->group("Shortcut Schemes").readEntry("Current Scheme", u"Default"_s))
{
}

void CommandSettings::open(QWindow *parent, bool shortcuts)
{
    auto *view = new QQuickView(Core::sharedQmlEngine(), nullptr);
    view->setTransientParent(parent);
    view->setTitle(shortcuts ? i18n("Configure Keyboard Shortcuts") : i18n("Configure Toolbars"));
    view->setModality(Qt::ApplicationModal);
    view->setMinimumSize({620, 420});
    view->resize(QSize(838, 576).boundedTo(view->screen()->availableSize() * 0.94));
    view->setResizeMode(QQuickView::SizeRootObjectToView);
    m_parent = view;
    view->setInitialProperties({{u"backend"_s, QVariant::fromValue(this)}, {u"shortcuts"_s, shortcuts}});
    view->loadFromModule(u"online.wunjo.make"_s, u"CommandSettings"_s);
    connect(view, &QObject::destroyed, this, &QObject::deleteLater);
    connect(this, &QObject::destroyed, view, &QObject::deleteLater);
    if (!view->rootObject()) {
        qWarning() << view->errors();
        view->deleteLater();
        return;
    }
    connect(view, &QWindow::visibleChanged, view, [view](bool visible) {
        if (!visible) {
            view->deleteLater();
        }
    });
    view->show();
}

QVariantList CommandSettings::commands() const
{
    const auto *collection = m_layout->commands().actionCollection();
    QHash<QAction *, QString> categories;
    const auto groups = collection->findChildren<KActionCategory *>();
    for (auto *group : groups) {
        const auto actions = group->actions();
        for (auto *action : actions) {
            categories.insert(action, group->text());
        }
    }
    QVariantList rows;
    const auto actions = collection->actions();
    for (auto *action : actions) {
        const auto id = action->objectName();
        const auto text = label(action);
        if (id.isEmpty() || text.isEmpty() || action->isSeparator()) {
            continue;
        }
        const auto keys = m_keys.value(id);
        const auto defaults = KActionCollection::defaultShortcuts(action);
        rows << QVariantMap{{u"id"_s, id}, {u"label"_s, text}, {u"category"_s, categories.value(action)},
                           {u"icon"_s, action->icon().name()}, {u"iconText"_s, action->iconText()},
                           {u"configurable"_s, KActionCollection::isShortcutsConfigurable(action)},
                           {u"primary"_s, keys.value(0).toString(QKeySequence::NativeText)}, {u"alternate"_s, keys.value(1).toString(QKeySequence::NativeText)},
                           {u"defaults"_s, QKeySequence::listToString(defaults, QKeySequence::NativeText)}};
    }
    return rows;
}

QAbstractItemModel *CommandSettings::shortcutTree()
{
    if (m_shortcutTree->sourceModel()) {
        return m_shortcutTree;
    }

    auto *tree = new QStandardItemModel(m_shortcutTree);
    auto roles = tree->roleNames();
    roles.insert(CommandRole, "command");
    tree->setItemRoleNames(roles);

    auto *general = appendGroup(tree->invisibleRootItem(), i18nc("general keyboard shortcuts", "General"));
    QHash<QString, QStandardItem *> groups;
    QHash<QString, QStandardItem *> items;
    const auto rows = commands();
    for (const auto &row : rows) {
        const auto command = row.toMap();
        if (!command.value(u"configurable"_s).toBool()) {
            continue;
        }
        const auto category = command.value(u"category"_s).toString();
        auto *parent = general;
        if (!category.isEmpty()) {
            auto &group = groups[category];
            if (!group) {
                group = appendGroup(general, category);
            }
            parent = group;
        }
        auto *item = new QStandardItem(command.value(u"label"_s).toString());
        setCommand(item, command);
        parent->appendRow(item);
        items.insert(command.value(u"id"_s).toString(), item);
    }
    tree->sort(0);
    m_shortcutTree->setFilterRole(SearchRole);
    m_shortcutTree->setFilterCaseSensitivity(Qt::CaseInsensitive);
    m_shortcutTree->setRecursiveFilteringEnabled(true);
    m_shortcutTree->setAutoAcceptChildRows(true);
    m_shortcutTree->setSourceModel(tree);

    // Changing a binding must not reset the view or discard expanded branches.
    connect(this, &CommandSettings::changed, tree, [this, items] {
        for (auto it = items.cbegin(); it != items.cend(); ++it) {
            const auto keys = m_keys.value(it.key());
            auto *item = it.value();
            auto command = item->data(CommandRole).toMap();
            const auto primary = keys.value(0).toString(QKeySequence::NativeText);
            const auto alternate = keys.value(1).toString(QKeySequence::NativeText);
            if (command.value(u"primary"_s) != primary || command.value(u"alternate"_s) != alternate) {
                command.insert(u"primary"_s, primary);
                command.insert(u"alternate"_s, alternate);
                setCommand(item, command);
            }
        }
    });
    return m_shortcutTree;
}

void CommandSettings::filterShortcuts(const QString &query)
{
    m_shortcutTree->setFilterFixedString(query.trimmed());
}

QStringList CommandSettings::toolbar(const QString &id, bool defaults) const
{
    return m_layout->toolbar(id, defaults);
}

bool CommandSettings::saveBars(const QStringList &timeline, const QStringList &main, const QVariantMap &overrides)
{
    if (!m_layout->saveToolbars({{u"timelineToolBar"_s, timeline}, {u"mainToolBar"_s, main}}, overrides)) {
        Q_EMIT failed(i18n("Cannot save the toolbar configuration. Check the permissions for ui.rc."));
        return false;
    }
    return true;
}

QStringList CommandSettings::icons() const
{
    const auto path = QStandardPaths::locate(QStandardPaths::GenericDataLocation, u"icons/wunjo/actions/16"_s, QStandardPaths::LocateDirectory);
    QStringList names;
    if (!path.isEmpty()) {
        const auto files = QDir(path).entryInfoList({u"*.svg"_s}, QDir::Files, QDir::Name);
        for (const auto &file : files) {
            names << file.completeBaseName();
        }
    }
    return names;
}

QString CommandSettings::capture(int key, int modifiers) const
{
    if (key == Qt::Key_unknown || (key >= Qt::Key_Shift && key <= Qt::Key_ScrollLock) || key == Qt::Key_AltGr) {
        return {};
    }
    auto mods = Qt::KeyboardModifiers::fromInt(modifiers) & ~Qt::KeypadModifier;
    if (!WunjoKeySequence::isShiftAsModifierAllowed(key)) {
        mods &= ~Qt::ShiftModifier;
    }
    return QKeySequence(QKeyCombination(mods, Qt::Key(key))).toString(QKeySequence::NativeText);
}

QString CommandSettings::conflict(const QString &id, int slot, const QString &sequence) const
{
    const auto key = QKeySequence::fromString(sequence, QKeySequence::NativeText);
    for (auto it = m_keys.cbegin(); it != m_keys.cend(); ++it) {
        for (int i = 0; i < it.value().size(); ++i) {
            if ((id != it.key() || i != slot) && overlaps(key, it.value().at(i))) {
                if (auto *action = m_layout->commands().action(it.key())) {
                    return label(action);
                }
            }
        }
    }
    return {};
}

void CommandSettings::assign(const QString &id, int slot, const QString &sequence)
{
    const auto key = QKeySequence::fromString(sequence, QKeySequence::NativeText);
    auto *action = m_layout->commands().action(id);
    if (!action || !KActionCollection::isShortcutsConfigurable(action) || slot < 0 || slot > 1) {
        return;
    }
    if (!key.isEmpty()) {
        for (auto it = m_keys.cbegin(); it != m_keys.cend(); ++it) {
            auto *other = m_layout->commands().action(it.key());
            if (other && !KActionCollection::isShortcutsConfigurable(other)
                && std::any_of(it.value().cbegin(), it.value().cend(), [&](const auto &old) { return overlaps(key, old); })) {
                Q_EMIT failed(i18n("The shortcut for %1 cannot be changed.", label(other)));
                return;
            }
        }
        // Keep the other column in place when replacing an existing binding.
        for (auto &candidate : m_keys) {
            for (auto &existing : candidate) {
                if (overlaps(key, existing)) {
                    existing = {};
                }
            }
            while (!candidate.isEmpty() && candidate.last().isEmpty()) {
                candidate.removeLast();
            }
        }
    }
    auto &keys = m_keys[id];
    while (keys.size() <= slot) {
        keys.append(QKeySequence());
    }
    keys[slot] = key;
    while (!keys.isEmpty() && keys.last().isEmpty()) {
        keys.removeLast();
    }
    Q_EMIT changed();
}

void CommandSettings::reset(const QString &id)
{
    const auto actions = m_layout->commands().actionCollection()->actions();
    for (auto *action : actions) {
        if ((id.isEmpty() || action->objectName() == id) && KActionCollection::isShortcutsConfigurable(action)) {
            m_keys[action->objectName()] = KActionCollection::defaultShortcuts(action);
        }
    }
    Q_EMIT changed();
}

bool CommandSettings::saveKeys()
{
    auto &registry = m_layout->commands();
    auto doc = CommandFile::local(registry);
    if (doc.documentElement().isNull()) {
        Q_EMIT failed(i18n("Cannot read ui.rc. Your existing settings have been kept."));
        return false;
    }
    auto group = CommandFile::properties(doc, m_scheme);
    QHash<QString, QDomElement> entries;
    for (auto item = group.firstChildElement(u"Action"_s); !item.isNull(); item = item.nextSiblingElement(u"Action"_s)) {
        entries.insert(item.attribute(u"name"_s), item);
    }
    CommandFile::Keys base;
    if (m_scheme != u"Default") {
        CommandFile::readKeys(CommandFile::schemePath(m_scheme), base);
    }
    const auto actions = registry.actionCollection()->actions();
    for (auto *action : actions) {
        const auto id = action->objectName();
        if (!m_keys.contains(id) || !KActionCollection::isShortcutsConfigurable(action)) {
            continue;
        }
        auto item = entries.value(id);
        if (m_keys.value(id) == base.value(id, KActionCollection::defaultShortcuts(action))) {
            if (!item.isNull()) {
                item.removeAttribute(u"shortcut"_s);
                if (item.attributes().size() == 1) {
                    group.removeChild(item);
                }
            }
            continue;
        }
        if (item.isNull()) {
            item = doc.createElement(u"Action"_s);
            item.setAttribute(u"name"_s, id);
            group.appendChild(item);
        }
        item.setAttribute(u"shortcut"_s, encode(m_keys.value(id)));
    }
    if (!CommandFile::write(doc, registry.localXMLFile())) {
        Q_EMIT failed(i18n("Cannot save shortcuts. Check the permissions for ui.rc."));
        return false;
    }
    auto config = KSharedConfig::openConfig()->group("Shortcut Schemes");
    config.writeEntry("Current Scheme", m_scheme);
    config.sync();
    for (auto *action : actions) {
        if (m_keys.contains(action->objectName()) && KActionCollection::isShortcutsConfigurable(action)) {
            action->setShortcuts(m_keys.value(action->objectName()));
        }
    }
    if (pCore && pCore->mediaBrowser()) {
        pCore->mediaBrowser()->detectShortcutConflicts();
    }
    return true;
}

QStringList CommandSettings::schemes() const
{
    QStringList names;
    const auto folders = QStandardPaths::standardLocations(QStandardPaths::AppDataLocation);
    for (const auto &folder : folders) {
        names << QDir(folder + u"/shortcuts"_s).entryList(QDir::Files | QDir::Readable);
    }
    names.removeDuplicates();
    names.removeAll(u"Default"_s);
    names.sort(Qt::CaseInsensitive);
    names.prepend(u"Default"_s);
    return names;
}

bool CommandSettings::loadScheme(const QString &name)
{
    CommandFile::Keys keys;
    if (name != u"Default" && !CommandFile::readKeys(CommandFile::schemePath(name), keys)) {
        Q_EMIT failed(i18n("Cannot read the shortcut scheme %1.", name));
        return false;
    }
    auto doc = CommandFile::local(m_layout->commands());
    const auto group = CommandFile::properties(doc, name);
    for (auto entry = group.firstChildElement(u"Action"_s); !entry.isNull(); entry = entry.nextSiblingElement(u"Action"_s)) {
        if (entry.hasAttribute(u"shortcut"_s)) {
            const auto text = entry.attribute(u"shortcut"_s);
            keys.insert(entry.attribute(u"name"_s), text == u"none" ? QList<QKeySequence>{} : QKeySequence::listFromString(text));
        }
    }
    const auto actions = m_layout->commands().actionCollection()->actions();
    for (auto *action : actions) {
        if (KActionCollection::isShortcutsConfigurable(action)) {
            const auto id = action->objectName();
            m_keys[id] = keys.value(id, KActionCollection::defaultShortcuts(action));
        }
    }
    m_scheme = name;
    Q_EMIT changed();
    return true;
}

bool CommandSettings::saveScheme(const QString &name)
{
    const auto file = name.trimmed();
    if (file.isEmpty() || file.startsWith(u'.') || file.contains(u'/') || file.contains(u'\\') || schemes().contains(file, Qt::CaseInsensitive)) {
        Q_EMIT failed(i18n("Choose a unique scheme name without path separators."));
        return false;
    }
    if (!writeScheme(userFolder() + file, m_keys)) {
        Q_EMIT failed(i18n("Cannot save the shortcut scheme."));
        return false;
    }
    m_scheme = file;
    Q_EMIT schemesChanged();
    Q_EMIT changed();
    return true;
}

bool CommandSettings::writableScheme(const QString &name) const
{
    return CommandFile::schemePath(name) == userFolder() + name && name != u"Default";
}

bool CommandSettings::deleteScheme(const QString &name)
{
    if (!writableScheme(name) || !QFile::remove(userFolder() + name)) {
        Q_EMIT failed(i18n("Cannot delete the shortcut scheme."));
        return false;
    }
    Q_EMIT schemesChanged();
    return loadScheme(u"Default"_s);
}

bool CommandSettings::importScheme()
{
    const auto path = FilePicker::open(i18n("Import Shortcuts"), userFolder(), i18n("All Files (*)"));
    if (path.isEmpty()) {
        return false;
    }
    CommandFile::Keys keys;
    if (!CommandFile::readKeys(path, keys)) {
        Q_EMIT failed(i18n("The file does not contain a valid shortcut scheme."));
        return false;
    }
    for (auto it = keys.cbegin(); it != keys.cend(); ++it) {
        if (auto *action = m_layout->commands().action(it.key()); action && KActionCollection::isShortcutsConfigurable(action)) {
            m_keys[it.key()] = it.value();
        }
    }
    Q_EMIT changed();
    return true;
}

bool CommandSettings::exportScheme()
{
    const auto path = FilePicker::save(i18n("Export Shortcuts"), m_scheme + u".shortcuts"_s, i18n("Keyboard Shortcuts (*.shortcuts)"),
                                       {u"shortcuts"_s}, m_parent);
    if (path.isEmpty()) {
        return false;
    }
    if (!writeScheme(path, m_keys)) {
        Q_EMIT failed(i18n("Cannot export shortcuts to %1.", path));
        return false;
    }
    return true;
}

void CommandSettings::manageSchemes()
{
    LocalResources::open(ResourceKind::Shortcuts, this, [this] { Q_EMIT schemesChanged(); }, m_scheme);
}

void CommandSettings::printKeys()
{
    const auto path = FilePicker::save(i18n("Print Shortcuts"), u"Shortcuts.pdf"_s, i18n("PDF Documents (*.pdf)"), {u"pdf"_s}, m_parent);
    if (path.isEmpty()) {
        return;
    }
    QString html = u"<h2>"_s + i18n("Keyboard Shortcuts").toHtmlEscaped() + u"</h2><table cellpadding='4'>"_s;
    const auto rows = commands();
    for (const auto &row : rows) {
        const auto entry = row.toMap();
        const auto keys = m_keys.value(entry.value(u"id"_s).toString());
        if (std::any_of(keys.cbegin(), keys.cend(), [](const auto &key) { return !key.isEmpty(); })) {
            html += u"<tr><td>%1</td><td>%2</td></tr>"_s.arg(entry.value(u"label"_s).toString().toHtmlEscaped(),
                                                              QKeySequence::listToString(keys, QKeySequence::NativeText).toHtmlEscaped());
        }
    }
    QTextDocument document;
    document.setHtml(html + u"</table>"_s);
    QSaveFile file(path);
    if (file.open(QIODevice::WriteOnly)) {
        {
            QPdfWriter writer(&file);
            document.print(&writer);
        }
        if (file.size() > 0 && file.commit()) {
            QDesktopServices::openUrl(QUrl::fromLocalFile(path));
            return;
        }
    }
    Q_EMIT failed(i18n("Cannot save the PDF to %1.", path));
}
