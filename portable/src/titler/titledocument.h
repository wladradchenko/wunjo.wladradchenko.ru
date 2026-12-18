// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QDomDocument>
#include <QRectF>
#include <QTransform>
#include <QVariantMap>

// The title XML is also consumed by MLT, the project checker and the archiver.
class TitleDocument
{
public:
    explicit TitleDocument(QSize size = {1920, 1080}, int frames = 125);
    QSize size;
    int duration;
    QString background;
    QRectF start, end;
    QList<QVariantMap> items;

    bool load(const QDomDocument &source, const QString &directory);
    QDomDocument xml(bool embed = false, bool preview = false) const;
    QVariantMap create(const QString &type, QRectF rect, const QString &content, const QVariantMap &defaults) const;
    static void edit(QVariantMap &item, const QVariantMap &changes);
    static QRectF bounds(const QVariantMap &item);
    static QTransform transform(const QVariantMap &item);
    static bool contains(const QVariantMap &item, const QPointF &point);
    static QString extractBase64Image(const QString &titlePath, const QString &data);
    static QStringList extractImageList(const QString &xml, const QString &root);
    static QPair<QStringList, QStringList> extractAndFixImageAndFontsList(QDomElement &e, const QString &root);
    static QStringList extractFontList(const QString &xml);

private:
    QDomDocument m_original;
};
