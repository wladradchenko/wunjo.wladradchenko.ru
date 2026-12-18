/*
    SPDX-FileCopyrightText: 2025 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QFont>
#include <QIcon>
#include <QObject>
#include <QQmlEngine>
#include <QString>
#include <QtQmlIntegration>

class UiUtils : public QObject
{
    Q_OBJECT
    QML_SINGLETON
    QML_ELEMENT

    Q_PROPERTY(QFont fixedFont READ getFixedFont CONSTANT)
    Q_PROPERTY(QFont smallestReadableFont READ getSmallestReadableFont CONSTANT)
    Q_PROPERTY(qreal baseSizeMedium READ getBaseSizeMedium CONSTANT)

public:
    static UiUtils *instance();
    static UiUtils *create(QQmlEngine *, QJSEngine *);

    [[nodiscard]] QFont getFixedFont();
    [[nodiscard]] QFont getSmallestReadableFont();
    [[nodiscard]] qreal getBaseSizeMedium();

public: // STATIC
    /** @returns a rotated version of the icon associated with @param iconName.
     *  It will be of size @param iconSize and @param rotation.
     */
    static QIcon rotatedIcon(const QString &iconName, const QSize iconSize, qreal rotation = -90);
    static const QStringList getProxyForbiddenParams();
    static const QStringList getRenderForbiddenParams();
    static QString proxyParameterName(const QString &argument);
    static QStringList checkUnknownProxyParams(QString proxyData);
    static void addSafeParameters(QStringList unknownParams);
};
