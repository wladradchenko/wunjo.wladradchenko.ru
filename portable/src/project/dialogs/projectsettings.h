// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
#pragma once
#include <QObject>
#include <QVariantMap>
#include <utility>

class WunjoDoc;
class GuideCategories;
class ProjectDefaultsSettings;
class ProxySettings;
class ProjectFiles;
class ProjectCache;
class EncodingProfileSettings;

class ProjectSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool newProject READ newProject CONSTANT)
    Q_PROPERTY(bool videoThumbs MEMBER m_videoThumbs NOTIFY thumbnailsChanged)
    Q_PROPERTY(bool audioThumbs MEMBER m_audioThumbs NOTIFY thumbnailsChanged)
    Q_PROPERTY(QVariantList fields MEMBER m_fields CONSTANT)
    Q_PROPERTY(QStringList cameraFields READ cameraFields NOTIFY cameraChanged)

public:
    ProjectSettings(WunjoDoc *doc, int video, int audio, int channels, QObject *parent);
    bool exec(int tab = 0);
    bool newProject() const { return !m_doc; }
    QString selectedProfile() const;
    std::pair<int, int> tracks() const;
    QStringList guidesCategories() const;
    QMap<int, int> remapGuidesCategories() const;
    int audioChannels() const;
    bool enableVideoThumbs() const { return m_videoThumbs; }
    bool enableAudioThumbs() const { return m_audioThumbs; }
    bool useProxy() const;
    bool useExternalProxy() const;
    bool generateProxy() const;
    bool docFolderAsStorageFolder() const;
    int proxyMinSize() const;
    bool generateImageProxy() const;
    int proxyImageMinSize() const;
    int proxyImageSize() const;
    int proxyResize() const;
    QString externalProxyParams() const;
    QString proxyParams() const;
    QString proxyExtension() const;
    QString previewParams() const;
    QString previewExtension() const;
    QMap<QString, QString> metadata() const { return m_metadata; }
    QString selectedPreview() const;
    QString storageFolder() const;
    QStringList cameraFields() const;
    Q_INVOKABLE void setMetadata(const QString &key, const QString &value);
    Q_INVOKABLE QStringList warnings() const;
    Q_INVOKABLE QString validationError() const;
    Q_INVOKABLE void compareProxies();

Q_SIGNALS:
    void disableProxies();
    void disablePreview();
    void refreshProfiles();
    void thumbnailsChanged();
    void cameraChanged();
    void accepted();

private:
    void loadMetadata();
    WunjoDoc *m_doc;
    EncodingProfileSettings *m_encoding;
    ProjectDefaultsSettings *m_project;
    ProxySettings *m_proxy;
    GuideCategories *m_categories;
    ProjectFiles *m_files;
    ProjectCache *m_cache;
    bool m_videoThumbs;
    bool m_audioThumbs;
    QVariantList m_fields;
    QMap<QString, QString> m_metadata;
};
