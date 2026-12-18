/*
    SPDX-FileCopyrightText: 2025 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "uiutils.h"
#include "wunjosettings.h"

#include <QFontDatabase>
#include <QFontInfo>
#include <QIcon>
#include <QPixmap>

const QStringList UiUtils::getProxyForbiddenParams()
{
    static QStringList forbiddenParams = {QStringLiteral("attach"), QStringLiteral("metadata"), QStringLiteral("null"),   QStringLiteral("dump"),
                                          QStringLiteral("concat"), QStringLiteral("safe"),     QStringLiteral("ladspa"), QStringLiteral("protocol_whitelist"),
                                          QStringLiteral("-ante "), QStringLiteral("-post ")};
    return forbiddenParams;
}

const QStringList UiUtils::getRenderForbiddenParams()
{
    static QStringList forbiddenParams = {QStringLiteral(" ante="), QStringLiteral(" post=")};
    return forbiddenParams;
}

UiUtils *UiUtils::instance()
{
    static UiUtils *instance;
    if (!instance) instance = new UiUtils;

    return instance;
}

UiUtils *UiUtils::create(QQmlEngine *, QJSEngine *)
{
    return instance();
}

QFont UiUtils::getFixedFont()
{
    return QFontDatabase::systemFont(QFontDatabase::FixedFont);
}

QFont UiUtils::getSmallestReadableFont()
{
    return QFontDatabase::systemFont(QFontDatabase::SmallestReadableFont);
}

qreal UiUtils::getBaseSizeMedium()
{
    QFontInfo fi(getFixedFont());
    return fi.pixelSize();
}

QString UiUtils::proxyParameterName(const QString &argument)
{
    return argument.section(QLatin1Char(' '), 0, 0).section(QLatin1Char('='), 0, 0);
}

QStringList UiUtils::checkUnknownProxyParams(QString proxyData)
{
    // Next check if all our params are in the safe list
    if (!proxyData.startsWith(QLatin1Char(' '))) {
        proxyData.prepend(QLatin1Char(' '));
    }
    const QStringList params = proxyData.split(QLatin1String(" -"), Qt::SkipEmptyParts);
    const auto safe = WunjoSettings::safeFFmpegParams();
    QStringList unknownParams;
    for (const auto &argument : params) {
        const auto name = proxyParameterName(argument);
        if (!safe.contains(name) && !unknownParams.contains(name)) {
            unknownParams.append(name);
        }
    }
    return unknownParams;
}

void UiUtils::addSafeParameters(QStringList unknownParams)
{
    unknownParams << WunjoSettings::safeFFmpegParams();
    unknownParams.removeDuplicates();
    WunjoSettings::setSafeFFmpegParams(unknownParams);
}

QIcon UiUtils::rotatedIcon(const QString &iconName, const QSize iconSize, qreal rotation)
{
    QIcon icon = QIcon::fromTheme(iconName);
    QPixmap pix = icon.pixmap(iconSize);
    QTransform trans;
    trans.rotate(rotation);
    pix = pix.transformed(trans);
    return QIcon(pix);
}
