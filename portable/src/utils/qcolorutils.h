/*
    SPDX-FileCopyrightText: 2017 Dušan Hanuš <hanus@pixelhouse.cz>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QDebug>
#include <QtGlobal>
#include <QColor>

class QColor;

class QColorUtils
{
public:
    static QColor stringToColor(QString strColor);
    static QString colorToString(const QColor &color, bool alpha);
    static QColor complementary(QColor color);
};
