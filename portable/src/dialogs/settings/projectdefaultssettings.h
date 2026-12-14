// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QUrl>
#include <QVariantMap>
#include <memory>

class EncodingProfileSettings;
class ProfileFilter;
class WunjoDoc;
class ProfileTreeModel;

class ProjectDefaultsSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap values READ values NOTIFY changed)
    Q_PROPERTY(QVariantMap selectedProfile READ selectedProfile NOTIFY changed)
    Q_PROPERTY(QVariantList previewProfiles READ previewProfiles NOTIFY changed)
    Q_PROPERTY(QString previewNotice READ previewNotice NOTIFY changed)
    Q_PROPERTY(QUrl folderUrl READ folderUrl NOTIFY changed)
    Q_PROPERTY(QString defaultFolder READ defaultFolder CONSTANT)
    Q_PROPERTY(QVariantList frameRates READ frameRates NOTIFY profilesChanged)
    Q_PROPERTY(bool fieldOrderSupported READ fieldOrderSupported CONSTANT)
    Q_PROPERTY(QString frameRateFilter READ frameRateFilter NOTIFY filtersChanged)
    Q_PROPERTY(int scanningFilter READ scanningFilter NOTIFY filtersChanged)

public:
    explicit ProjectDefaultsSettings(EncodingProfileSettings *encodingProfiles, QObject *parent = nullptr);

    QVariantMap values() const;
    QVariantMap selectedProfile() const;
    QVariantList previewProfiles() const;
    QString previewNotice() const;
    QUrl folderUrl() const;
    QString defaultFolder() const;
    QVariantList frameRates() const;
    QString frameRateFilter() const;
    int scanningFilter() const;
    bool fieldOrderSupported() const;

    Q_INVOKABLE void setFolderMode(int mode);
    Q_INVOKABLE void setFolder(const QString &path);
    Q_INVOKABLE void pickFolder(const QUrl &url);
    Q_INVOKABLE void setTracks(int video, int audio);
    Q_INVOKABLE void setAudioChannels(int channels);
    Q_INVOKABLE void selectProfile(const QString &id);
    Q_INVOKABLE void selectPreview(const QString &value);
    Q_INVOKABLE void setFilters(const QString &frameRate, int scanning);
    Q_INVOKABLE QVariantList profileGroups(const QString &search);
    Q_INVOKABLE QVariantMap profile(const QString &id) const;
    Q_INVOKABLE QVariantList colorSpaces() const;
    Q_INVOKABLE QVariantMap saveProfile(const QString &id, const QVariantMap &fields);
    Q_INVOKABLE QString deleteProfile(const QString &id);

    void loadProject(WunjoDoc *doc, int video, int audio, int channels);
    bool hasChanges() const;
    bool isDefault() const;
    bool validProfile() const;
    void reset(bool defaults = false);
    void apply();
    void reloadProfiles();

Q_SIGNALS:
    void changed();
    void profilesChanged();
    void filtersChanged();

private:
    enum FolderMode { DefaultFolder, ProjectFileFolder, CustomFolder };

    struct Values {
        QString profile;
        QString folder;
        QString preview;
        int folderMode;
        int videoTracks;
        int audioTracks;
        int channels;
        bool operator==(const Values &) const = default;
    };

    Values loadValues(bool defaults) const;
    QString resolveProfile(const QString &profile) const;
    bool canEditProfile(const QString &id) const;
    void updatePreview();

    std::shared_ptr<ProfileTreeModel> m_tree;
    ProfileFilter *m_filter;
    Values m_saved;
    Values m_draft;
    QVariantList m_previewProfiles;
    QString m_previewNotice;
};
