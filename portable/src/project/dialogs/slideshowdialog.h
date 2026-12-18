// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "clipduration.h"
#include "imagesequence.h"
#include <QVariantMap>

class SlideshowDialog final : public ClipDuration
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap initial MEMBER m_initial CONSTANT)
    Q_PROPERTY(QVariantList formats MEMBER m_formats CONSTANT)
    Q_PROPERTY(QVariantList animations MEMBER m_animations CONSTANT)
    Q_PROPERTY(QVariantList wipes MEMBER m_wipes CONSTANT)
    Q_PROPERTY(QAbstractItemModel *images READ images CONSTANT)
public:
    // For edits source is the saved resource, for creation it is the current folder or first image.
    SlideshowDialog(const Timecode &timecode, const QString &source, const QStringList &lumas, const QMap<QString, QString> &properties = {});
    QAbstractItemModel *images() { return &m_images; }
    Q_INVOKABLE QUrl folderUrl(const QString &path) const;
    Q_INVOKABLE QString localPath(const QUrl &url) const;
    Q_INVOKABLE void selectMethod(bool byType);
    Q_INVOKABLE void showThumbnails(bool enabled);
    Q_INVOKABLE bool accept(const QVariantMap &values);
    bool accepted() const { return !m_properties.isEmpty(); }
    QString name() const { return m_name; }
    int duration() const { return m_duration; }
    QString resource() const { return m_images.resource(); }
    QString extension() const { return m_extension; }
    const QMap<QString, QString> &properties() const { return m_properties; }

private:
    SequenceImages m_images;
    QVariantMap m_initial;
    QVariantList m_formats;
    QVariantList m_animations;
    QVariantList m_wipes;
    QString m_name;
    QString m_extension;
    int m_duration{0};
    QMap<QString, QString> m_properties;
};
