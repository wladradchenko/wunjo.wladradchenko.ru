// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
#include "projectsettings.h"
#include "core.h"
#include "dialogs/camcorderprofiles.h"
#include "dialogs/settings/encodingprofilesettings.h"
#include "dialogs/settings/projectdefaultssettings.h"
#include "dialogs/settings/proxysettings.h"
#include "doc/wunjodoc.h"
#include "guidecategories.h"
#include "mainwindow.h"
#include "projectcache.h"
#include "projectfiles.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QEventLoop>
#include <QQuickView>
#include <QScreen>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

ProjectSettings::ProjectSettings(WunjoDoc *doc, int video, int audio, int channels, QObject *parent)
    : QObject(parent)
    , m_doc(doc)
    , m_encoding(new EncodingProfileSettings(this))
    , m_project(new ProjectDefaultsSettings(m_encoding, this))
    , m_proxy(new ProxySettings(m_encoding, this))
    , m_categories(new GuideCategories(doc, true, this))
    , m_files(doc ? new ProjectFiles(doc, this) : nullptr)
    , m_cache(doc ? new ProjectCache(doc, this) : nullptr)
    , m_videoThumbs(WunjoSettings::videothumbnails())
    , m_audioThumbs(WunjoSettings::audiothumbnails())
{
    m_project->loadProject(doc, video, audio, channels);
    m_proxy->loadProject(doc);
    loadMetadata();
    connect(m_project, &ProjectDefaultsSettings::profilesChanged, this, &ProjectSettings::refreshProfiles);
    connect(m_proxy, &ProxySettings::changed, this, &ProjectSettings::cameraChanged);
    if (m_cache) {
        connect(m_cache, &ProjectCache::disableProxies, this, [this] {
            m_proxy->setValue(u"enableproxy"_s, false);
            Q_EMIT disableProxies();
        });
        connect(m_cache, &ProjectCache::disablePreview, this, &ProjectSettings::disablePreview);
    }
}

bool ProjectSettings::exec(int tab)
{
    QQuickView view(Core::sharedQmlEngine(), nullptr);
    view.setTitle(i18n("Project Settings"));
    view.setTransientParent(pCore->window()->editorWindow());
    view.setModality(Qt::ApplicationModal);
    view.setMinimumSize(QSize(660, 470));
    view.setResizeMode(QQuickView::SizeRootObjectToView);
    view.resize(QSize(860, 710).boundedTo(view.screen()->availableSize() * 0.95));
    view.setInitialProperties({
        {u"controller"_s, QVariant::fromValue(this)}, {u"project"_s, QVariant::fromValue(m_project)},
        {u"proxy"_s, QVariant::fromValue(m_proxy)}, {u"encoding"_s, QVariant::fromValue(m_encoding)},
        {u"markers"_s, QVariant::fromValue(m_categories)}, {u"files"_s, QVariant::fromValue(m_files)},
        {u"cache"_s, QVariant::fromValue(m_cache)}, {u"initialTab"_s, qBound(0, tab, newProject() ? 3 : 5)},
        {u"cacheFolder"_s, QStandardPaths::writableLocation(QStandardPaths::CacheLocation)}});
    view.loadFromModule(u"online.wunjo.make"_s, u"ProjectSettingsWindow"_s);
    if (!view.rootObject()) {
        qWarning() << view.errors();
        return false;
    }
    connect(m_proxy, &ProxySettings::camcorderEditorRequested, &view, [this, &view] {
        if (CamcorderProfiles::edit(&view)) {
            m_proxy->reloadCamcorderProfiles();
        }
    });
    QEventLoop loop;
    bool accepted = false;
    connect(this, &ProjectSettings::accepted, &loop, [&] {
        accepted = true;
        view.close();
    });
    connect(&view, &QWindow::visibleChanged, &loop, [&](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    if (m_doc) {
        connect(m_doc, &QObject::destroyed, &view, &QWindow::close);
    }
    view.show();
    if (view.isVisible()) {
        loop.exec();
    }
    return accepted;
}

void ProjectSettings::loadMetadata()
{
    if (m_doc) {
        m_metadata = m_doc->metadata();
    }
    auto remaining = m_metadata;
    const auto add = [this, &remaining](const QString &key, const QString &label) {
        m_fields.append(QVariantMap{{u"key"_s, key}, {u"label"_s, label}, {u"value"_s, remaining.take(key)}});
    };
    add(u"meta.attr.title.markup"_s, i18n("Title"));
    if (!remaining.contains(u"meta.attr.author.markup"_s) && remaining.contains(u"meta.attr.artist.markup"_s)) {
        add(u"meta.attr.artist.markup"_s, i18n("Artist"));
    } else {
        add(u"meta.attr.author.markup"_s, i18n("Author"));
    }
    add(u"meta.attr.copyright.markup"_s, i18n("Copyright"));
    if (!remaining.contains(u"meta.attr.year.markup"_s) && remaining.contains(u"meta.attr.date.markup"_s)) {
        add(u"meta.attr.date.markup"_s, i18n("Date"));
    } else {
        add(u"meta.attr.year.markup"_s, i18n("Year"));
    }
    const auto keys = remaining.keys();
    for (const auto &key : keys) {
        add(key, key.startsWith(u"meta.attr.") ? key.section(u'.', 2, -2) : key);
    }
}

void ProjectSettings::setMetadata(const QString &key, const QString &value)
{
    if (value.trimmed().isEmpty()) {
        m_metadata.remove(key);
    } else {
        m_metadata.insert(key, value);
    }
}

QString ProjectSettings::validationError() const
{
    if (!m_project->validProfile()) {
        return i18n("Please select a video profile");
    }
    if (m_project->values().value(u"folderMode"_s).toInt() == 2 && storageFolder().trimmed().isEmpty()) {
        return i18n("Choose project folder");
    }
    return {};
}

QStringList ProjectSettings::warnings() const
{
    QStringList messages;
    if (m_doc && pCore->hasTimelinePreview() &&
        (previewParams() != m_doc->getDocumentProperty(u"previewparameters"_s) || previewExtension() != m_doc->getDocumentProperty(u"previewextension"_s))) {
        messages << i18n("You changed the timeline preview profile. This will remove all existing timeline previews for this project.\n Are you sure you want to proceed?");
    }
    if (m_doc && selectedProfile() != pCore->getCurrentProfilePath()) {
        const auto target = m_project->selectedProfile();
        const auto name = target.value(u"name"_s).toString();
        if (!qFuzzyCompare(pCore->getCurrentFps(), target.value(u"fps"_s).toDouble())) {
            messages << i18n("Change the profile to %1? Wunjo will back up the current project and reopen it at the new frame rate. "
                             "Check the timing of transitions afterwards. This change cannot be undone.", name);
        } else {
            messages << i18n("Change the profile to %1? Check the framing and transitions afterwards. This change cannot be undone.", name);
        }
    }
    return messages;
}

void ProjectSettings::compareProxies()
{
    pCore->testProxies();
}

QStringList ProjectSettings::cameraFields() const { return CamcorderProfiles::fields(externalProxyParams()); }
QStringList ProjectSettings::guidesCategories() const { return m_categories->entries(); }
QMap<int, int> ProjectSettings::remapGuidesCategories() const { return m_categories->remapping(); }
QString ProjectSettings::selectedProfile() const { return m_project->values().value(u"profile"_s).toString(); }
QString ProjectSettings::selectedPreview() const { return m_project->values().value(u"preview"_s).toString(); }
QString ProjectSettings::previewParams() const { return selectedPreview().section(u';', 0, 0); }
QString ProjectSettings::previewExtension() const { return selectedPreview().section(u';', 1, 1); }
bool ProjectSettings::docFolderAsStorageFolder() const { return m_project->values().value(u"folderMode"_s).toInt() == 1; }

QString ProjectSettings::storageFolder() const
{
    const auto values = m_project->values();
    return values.value(u"folderMode"_s).toInt() == 2 ? values.value(u"folder"_s).toString() : QString();
}

std::pair<int, int> ProjectSettings::tracks() const
{
    const auto values = m_project->values();
    return {values.value(u"videoTracks"_s).toInt(), values.value(u"audioTracks"_s).toInt()};
}

int ProjectSettings::audioChannels() const { return (m_project->values().value(u"channels"_s).toInt() + 1) * 2; }
bool ProjectSettings::useProxy() const { return m_proxy->values().value(u"enableproxy"_s).toBool(); }
bool ProjectSettings::useExternalProxy() const { return m_proxy->values().value(u"externalproxy"_s).toBool(); }
bool ProjectSettings::generateProxy() const { return m_proxy->values().value(u"generateproxy"_s).toBool(); }
bool ProjectSettings::generateImageProxy() const { return m_proxy->values().value(u"generateimageproxy"_s).toBool(); }
int ProjectSettings::proxyMinSize() const { return m_proxy->values().value(u"proxyminsize"_s).toInt(); }
int ProjectSettings::proxyImageMinSize() const { return m_proxy->values().value(u"proxyimageminsize"_s).toInt(); }
int ProjectSettings::proxyImageSize() const { return m_proxy->values().value(u"proxyimagesize"_s).toInt(); }
int ProjectSettings::proxyResize() const { return m_proxy->values().value(u"proxyscale"_s).toInt(); }
QString ProjectSettings::externalProxyParams() const { return m_proxy->values().value(u"camcorderProfile"_s).toString(); }
QString ProjectSettings::proxyParams() const { return m_proxy->values().value(u"videoProfile"_s).toString().section(u';', 0, 0); }
QString ProjectSettings::proxyExtension() const { return m_proxy->values().value(u"videoProfile"_s).toString().section(u';', 1, 1); }
