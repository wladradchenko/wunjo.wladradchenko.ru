// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QVariantMap>

class EncodingProfileSettings;
class WunjoDoc;

class ProxySettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap values READ values NOTIFY changed)
    Q_PROPERTY(QVariantList videoProfiles READ videoProfiles NOTIFY changed)
    Q_PROPERTY(QVariantList alphaProfiles READ alphaProfiles NOTIFY changed)
    Q_PROPERTY(QVariantList camcorderProfiles READ camcorderProfiles NOTIFY changed)
    Q_PROPERTY(QString allowedParameters READ allowedParameters NOTIFY changed)

public:
    explicit ProxySettings(EncodingProfileSettings *encodingProfiles, QObject *parent = nullptr);

    QVariantMap values() const;
    QVariantList videoProfiles() const;
    QVariantList alphaProfiles() const;
    QVariantList camcorderProfiles() const;
    QString allowedParameters() const;

    Q_INVOKABLE bool editable(const QString &key) const;
    Q_INVOKABLE void setValue(const QString &key, const QVariant &value);
    Q_INVOKABLE void selectEncoding(bool alpha, const QString &value);
    Q_INVOKABLE void selectCamcorder(const QString &value);
    Q_INVOKABLE void setAllowedParameters(const QString &text);
    Q_INVOKABLE void resetAllowedParameters();

    void loadProject(WunjoDoc *doc);
    bool hasChanges() const;
    bool isDefault() const;
    void reset(bool defaults = false);
    void apply();
    void reloadCamcorderProfiles();

Q_SIGNALS:
    void changed();
    void camcorderEditorRequested();

private:
    struct Values {
        QVariantMap options;
        QString videoProfile;
        QString alphaProfile;
        QString camcorderProfile;
        bool operator==(const Values &) const = default;
    };

    Values loadValues(bool defaults = false) const;
    void refreshAllowedParameters();

    QMap<QString, QString> m_videoProfiles;
    QMap<QString, QString> m_alphaProfiles;
    QMap<QString, QString> m_camcorderProfiles;
    Values m_saved;
    Values m_draft;
    QString m_allowedText;
};
