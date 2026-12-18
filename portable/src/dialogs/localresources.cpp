// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "localresources.h"
#include "core.h"
#include "effects/effectsrepository.hpp"
#include "dialogs/userprompt.h"
#include "project/dialogs/filepicker.h"
#include "project/dialogs/projectdialog.h"
#include <KConfigGroup>
#include <KLocalizedString>
#include <KSharedConfig>
#include <QDir>
#include <QDomDocument>
#include <QGuiApplication>
#include <QImageReader>
#include <QStandardPaths>
#include <QTemporaryFile>
#include <QWindow>

using namespace Qt::StringLiterals;

namespace {
struct Library {
    QString title;
    QString folder;
    QString patterns;
    QStandardPaths::StandardLocation location = QStandardPaths::AppLocalDataLocation;
};

Library library(ResourceKind kind)
{
    switch (kind) {
    case ResourceKind::Effects:
        return {i18n("Manage Effect Templates"), u"effect-templates"_s, u"*.xml"_s, QStandardPaths::AppDataLocation};
    case ResourceKind::Wipes:
        return {i18n("Manage Wipes"), u"lumas/HD"_s, u"*.png *.pgm"_s};
    case ResourceKind::Luts:
        return {i18n("Manage LUTs"), u"luts"_s, u"*.cube *.3dl *.dat *.m3d"_s};
    case ResourceKind::Titles:
        return {i18n("Manage Title Templates"), u"titles"_s, u"*.kdenlivetitle"_s};
    case ResourceKind::RenderPresets:
        return {i18n("Manage Render Presets"), u"export"_s, u"*.xml"_s};
    case ResourceKind::Shortcuts:
        return {i18n("Manage Keyboard Schemes"), u"shortcuts"_s, u"*"_s, QStandardPaths::AppDataLocation};
    }
    Q_UNREACHABLE();
}

QString folderFor(ResourceKind kind)
{
    const auto info = library(kind);
    const auto base = QStandardPaths::writableLocation(info.location);
    return base.isEmpty() ? QString() : QDir(base).filePath(info.folder);
}

// Both shortcut editors can load XML. KDE also exports INI files.
QByteArray shortcutXml(const QString &path)
{
    const KConfig config(path, KConfig::SimpleConfig);
    const auto entries = config.group("Shortcuts").entryMap();
    if (entries.isEmpty()) {
        return {};
    }
    QDomDocument doc;
    auto root = doc.createElement(u"gui"_s);
    root.setAttribute(u"name"_s, u"wunjo"_s);
    root.setAttribute(u"version"_s, 1);
    doc.appendChild(root);
    auto list = doc.createElement(u"ActionProperties"_s);
    root.appendChild(list);
    for (auto it = entries.cbegin(); it != entries.cend(); ++it) {
        auto action = doc.createElement(u"Action"_s);
        action.setAttribute(u"name"_s, it.key());
        action.setAttribute(u"shortcut"_s, it.value() == u"none" ? QString() : it.value());
        list.appendChild(action);
    }
    return doc.toByteArray();
}

bool validTemplate(const QDomDocument &doc, const QString &name)
{
    const auto root = doc.documentElement();
    const auto effects = doc.elementsByTagName(u"effect"_s);
    const bool group = root.tagName() == u"effectgroup";
    if ((!group && root.tagName() != u"effect") || effects.isEmpty()) {
        return false;
    }
    const auto &repo = EffectsRepository::get();
    const auto single = effects.at(0).toElement();
    const auto id = effects.size() > 1 ? root.attribute(u"id"_s, QFileInfo(name).baseName()) : single.attribute(u"id"_s);
    if (id.isEmpty() || repo->exists(id)) {
        return false;
    }
    for (int i = 0; i < effects.size(); ++i) {
        const auto effect = effects.at(i).toElement();
        const auto tag = effect.attribute(u"tag"_s);
        const auto dependency = effects.size() > 1 ? effect.attribute(u"id"_s, tag) : tag;
        if (dependency.isEmpty() || !repo->exists(dependency)) {
            return false;
        }
    }
    return true;
}

bool validXml(ResourceKind kind, const QString &name, const QByteArray &content)
{
    QDomDocument doc;
    if (!doc.setContent(content)) {
        return false;
    }
    const auto root = doc.documentElement();
    switch (kind) {
    case ResourceKind::Shortcuts:
        return root.tagName() == u"gui" && !root.firstChildElement(u"ActionProperties"_s).firstChildElement(u"Action"_s).isNull();
    case ResourceKind::RenderPresets:
        return root.tagName() == u"profiles" && !root.elementsByTagName(u"profile"_s).at(0).toElement().attribute(u"name"_s).isEmpty();
    case ResourceKind::Titles:
        return root.tagName() == u"kdenlivetitle";
    case ResourceKind::Effects:
        return validTemplate(doc, name);
    default:
        return false;
    }
}

bool validResource(ResourceKind kind, const QString &name, QTemporaryFile &file)
{
    if (!file.seek(0) || file.size() == 0) {
        return false;
    }
    if (kind == ResourceKind::Wipes) {
        return !QImageReader(&file, QFileInfo(name).suffix().toLatin1()).read().isNull();
    }
    if (kind == ResourceKind::Luts) {
        const auto header = file.peek(65536);
        return !header.contains('\0') && (!name.endsWith(u".cube") || header.contains("LUT_3D_SIZE"));
    }
    if (kind == ResourceKind::Shortcuts && !file.peek(512).trimmed().startsWith('<')) {
        const auto xml = shortcutXml(file.fileName());
        return !xml.isEmpty() && file.resize(0) && file.seek(0) && file.write(xml) == xml.size();
    }
    return validXml(kind, name, file.readAll());
}
}

LocalResources::LocalResources(ResourceKind kind, const QString &activeScheme)
    : m_kind(kind)
    , m_folder(folderFor(kind))
    , m_patterns(library(kind).patterns.split(u' '))
    , m_activeScheme(activeScheme)
{
}

void LocalResources::open(ResourceKind kind, QObject *context, std::function<void()> reload, const QString &activeScheme)
{
    auto session = std::make_unique<LocalResources>(kind, activeScheme);
    connect(session.get(), &LocalResources::changed, context, std::move(reload));
    ProjectDialog::open(Core::sharedQmlEngine(), QGuiApplication::focusWindow(), context, u"LocalResourcesWindow"_s, std::move(session), {}, Qt::ApplicationModal);
}

QAction *LocalResources::action(ResourceKind kind, QObject *context, std::function<void()> reload)
{
    auto *action = new QAction(library(kind).title + u"…"_s, context);
    connect(action, &QAction::triggered, context, [kind, context, reload = std::move(reload)] { open(kind, context, reload); });
    return action;
}

QString LocalResources::title() const
{
    return library(m_kind).title;
}

QString LocalResources::formats() const
{
    return m_kind == ResourceKind::Shortcuts ? i18n("XML or INI shortcut schemes") : library(m_kind).patterns;
}

bool LocalResources::accepts(const QString &name) const
{
    if (name.isEmpty() || name.startsWith(u'.') || name.contains(u'/') || name.contains(u'\\')) {
        return false;
    }
    const auto lower = name.toLower();
    if (m_kind == ResourceKind::RenderPresets && (lower == u"profiles.xml" || lower == u"customprofiles.xml")) {
        return false;
    }
    if (m_kind == ResourceKind::Shortcuts) {
        return lower != u"default";
    }
    return QDir::match(m_patterns, name);
}

bool LocalResources::isActive(const QString &name) const
{
    return m_kind == ResourceKind::Shortcuts &&
           (name == m_activeScheme || name == KSharedConfig::openConfig()->group("Shortcut Schemes").readEntry("Current Scheme", u"Default"_s));
}

QStringList LocalResources::files() const
{
    if (m_folder.isEmpty()) {
        return {};
    }
    auto names = QDir(m_folder).entryList(QDir::Files | QDir::NoSymLinks, QDir::Name | QDir::IgnoreCase);
    names.removeIf([this](const QString &name) { return !accepts(name); });
    return names;
}

QString LocalResources::importFile(const QString &path)
{
    const QFileInfo source(path);
    QString name = source.fileName();
    if (m_kind == ResourceKind::Shortcuts && name.endsWith(u".shortcuts", Qt::CaseInsensitive)) {
        name = source.completeBaseName();
    } else if (m_kind != ResourceKind::Shortcuts && !source.suffix().isEmpty()) {
        name = source.completeBaseName() + u'.' + source.suffix().toLower();
    }
    if (!source.isFile() || !accepts(name)) {
        return i18n("Unsupported file or reserved name.");
    }
    const auto info = library(m_kind);
    if (!QStandardPaths::locate(info.location, info.folder + u'/' + name).isEmpty()) {
        return i18n("A file with this name is already installed.");
    }
    const QDir folder(m_folder);
    QFile input(path);
    if (m_folder.isEmpty() || !folder.mkpath(u"."_s) || !input.open(QIODevice::ReadOnly)) {
        return i18n("Cannot read the file or access the library folder.");
    }
    // Stage on the same filesystem. QFile::rename refuses to replace an existing destination.
    QTemporaryFile staged(folder.filePath(u".import-XXXXXX"_s));
    if (!staged.open()) {
        return staged.errorString();
    }
    while (!input.atEnd()) {
        const auto chunk = input.read(128 * 1024);
        if (chunk.isEmpty() || staged.write(chunk) != chunk.size()) {
            return i18n("Could not copy the file.");
        }
    }
    if (!validResource(m_kind, name, staged)) {
        if (m_kind == ResourceKind::Effects) {
            return i18n("Check the template format, unique effect ID and required effects.");
        }
        return i18n("The file does not contain a supported resource.");
    }
    if (!staged.flush() || !staged.rename(folder.filePath(name))) {
        return staged.errorString();
    }
    staged.setAutoRemove(false);
    return {};
}

void LocalResources::browse()
{
    const auto paths = FilePicker::openMany(title(), {}, i18n("Supported Files (%1)", library(m_kind).patterns));
    QStringList errors;
    for (const auto &path : paths) {
        const auto error = importFile(path);
        if (!error.isEmpty()) {
            errors << QFileInfo(path).fileName() + u" — "_s + error;
        }
    }
    if (paths.size() > errors.size()) {
        Q_EMIT changed();
    }
    if (!errors.isEmpty()) {
        Prompt::errorList(QGuiApplication::focusWindow(), i18n("Some files could not be imported."), errors, title());
    }
}

void LocalResources::remove(const QString &name)
{
    if (isActive(name) || !files().contains(name)) {
        return;
    }
    auto *owner = QGuiApplication::focusWindow();
    if (Prompt::confirmList(owner, i18n("Projects using this file may need it again."), {name}, title(), i18n("Move to Trash")) != Prompt::Primary) {
        return;
    }
    if (!QFile::moveToTrash(QDir(m_folder).filePath(name))) {
        Prompt::error(owner, i18n("Could not move the file to the trash."), title());
        return;
    }
    Q_EMIT changed();
}
