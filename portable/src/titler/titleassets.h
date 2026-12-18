// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QImage>
#include <QUrl>
#include <QVariantMap>

class TitleAssets
{
public:
    explicit TitleAssets(QString directory);
    ~TitleAssets();
    QString folder;
    QStringList patterns;
    QVariantList templates() const;
    QVariantList gradients() const;
    void saveGradients(const QVariantList &list);
    QVariantMap defaults() const;
    QVariantMap settings() const;
    void saveSettings(const QVariantMap &options, const QVariantMap &style) const;
    QUrl picture(const QString &key, const QImage &image);
    QUrl render(const QString &xml, int width, const QString &key = "preview");
    QUrl textPreview(const QVariantMap &fields);
    static QString templateKey(const QString &saved);
    static QString localPath(const QString &input);

private:
    QString m_provider;
    QHash<QString, QImage> m_images;
    quint64 m_revision{0};
};
