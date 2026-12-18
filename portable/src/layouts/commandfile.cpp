// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "commandfile.h"
#include "editorcommands.h"

#include <KActionCollection>
#include <KConfigGroup>
#include <KSharedConfig>
#include <QAction>
#include <QDir>
#include <QSaveFile>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

namespace {
QList<QKeySequence> decode(const QString &text)
{
    if (text.isEmpty() || text == u"none") {
        return {};
    }
    return QKeySequence::listFromString(text);
}

void readProperties(const QDomElement &properties, CommandFile::Keys &keys)
{
    for (auto item = properties.firstChildElement(u"Action"_s); !item.isNull(); item = item.nextSiblingElement(u"Action"_s)) {
        if (item.hasAttribute(u"shortcut"_s)) {
            keys.insert(item.attribute(u"name"_s), decode(item.attribute(u"shortcut"_s)));
        }
    }
}
}

QDomDocument CommandFile::read(const QString &path)
{
    QFile file(path);
    QDomDocument doc;
    if (!file.open(QIODevice::ReadOnly) || !doc.setContent(&file)) {
        return {};
    }
    return doc;
}

QDomDocument CommandFile::local(const EditorCommands &commands)
{
    const auto path = commands.localXMLFile();
    return read(QFile::exists(path) ? path : u":/kxmlgui5/wunjo/ui.rc"_s);
}

bool CommandFile::write(const QDomDocument &doc, const QString &path)
{
    if (doc.documentElement().isNull() || path.isEmpty() || !QDir().mkpath(QFileInfo(path).absolutePath())) {
        return false;
    }
    QSaveFile file(path);
    const auto bytes = doc.toByteArray(2);
    return file.open(QIODevice::WriteOnly) && file.write(bytes) == bytes.size() && file.commit();
}

QString CommandFile::schemePath(const QString &name)
{
    if (name.isEmpty() || name == u"Default" || QFileInfo(name).fileName() != name || name.contains(u'\\') || name == u".." || name == u".") {
        return {};
    }
    return QStandardPaths::locate(QStandardPaths::AppDataLocation, u"shortcuts/"_s + name);
}

bool CommandFile::readKeys(const QString &path, Keys &keys)
{
    if (!QFileInfo(path).isFile()) {
        return false;
    }
    const auto doc = read(path);
    if (!doc.documentElement().isNull()) {
        const auto properties = doc.documentElement().firstChildElement(u"ActionProperties"_s);
        if (properties.isNull()) {
            return false;
        }
        readProperties(properties, keys);
        return true;
    }
    // Older downloads and the KDE export dialog also use the INI format.
    KConfig config(path, KConfig::SimpleConfig);
    const auto group = config.group("Shortcuts");
    if (!group.exists()) {
        return false;
    }
    const auto values = group.entryMap();
    for (auto it = values.cbegin(); it != values.cend(); ++it) {
        keys.insert(it.key(), decode(it.value()));
    }
    return true;
}

void CommandFile::apply(EditorCommands &commands)
{
    const auto scheme = KSharedConfig::openConfig()->group("Shortcut Schemes").readEntry("Current Scheme", u"Default"_s);
    Keys keys;
    if (scheme != u"Default") {
        readKeys(schemePath(scheme), keys);
    }
    auto properties = local(commands).documentElement().firstChildElement(u"ActionProperties"_s);
    for (; !properties.isNull(); properties = properties.nextSiblingElement(u"ActionProperties"_s)) {
        const auto source = properties.attribute(u"scheme"_s, u"Default"_s);
        if (source == scheme) {
            readProperties(properties, keys);
        }
        if (source != u"Default" && source != scheme) {
            continue;
        }
        for (auto entry = properties.firstChildElement(u"Action"_s); !entry.isNull(); entry = entry.nextSiblingElement(u"Action"_s)) {
            if (auto *action = commands.action(entry.attribute(u"name"_s))) {
                if (entry.hasAttribute(u"icon"_s)) {
                    action->setIcon(QIcon::fromTheme(entry.attribute(u"icon"_s)));
                }
                if (entry.hasAttribute(u"iconText"_s)) {
                    action->setIconText(entry.attribute(u"iconText"_s));
                }
            }
        }
    }
    for (auto it = keys.cbegin(); it != keys.cend(); ++it) {
        if (auto *action = commands.action(it.key()); action && KActionCollection::isShortcutsConfigurable(action)) {
            action->setShortcuts(it.value());
        }
    }
}

QDomElement CommandFile::properties(QDomDocument &doc, const QString &scheme)
{
    auto root = doc.documentElement();
    auto group = root.firstChildElement(u"ActionProperties"_s);
    for (; !group.isNull(); group = group.nextSiblingElement(u"ActionProperties"_s)) {
        if (group.attribute(u"scheme"_s, u"Default"_s) == scheme) {
            return group;
        }
    }
    group = doc.createElement(u"ActionProperties"_s);
    if (scheme != u"Default") {
        group.setAttribute(u"scheme"_s, scheme);
    }
    root.appendChild(group);
    return group;
}
