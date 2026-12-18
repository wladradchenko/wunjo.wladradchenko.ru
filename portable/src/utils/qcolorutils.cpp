/*
    SPDX-FileCopyrightText: 2010 Till Theato <root@ttill.de>
    SPDX-FileCopyrightText: 2017 Dušan Hanuš <hanus@pixelhouse.cz>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "qcolorutils.h"

#include <QTextStream>

QColor QColorUtils::stringToColor(QString strColor)
{
    bool ok = false;
    QColor color("black");
    if (strColor.startsWith(QLatin1String("0x"))) {
        if (strColor.length() == 10) {
            // 0xRRGGBBAA
            uint intval = strColor.toUInt(&ok, 16);
            color.setRgb((intval >> 24) & 0xff, // r
                         (intval >> 16) & 0xff, // g
                         (intval >> 8) & 0xff,  // b
                         intval & 0xff);        // a
        } else {
            // 0xRRGGBB, 0xRGB
            color = QColor::fromString(strColor.replace(0, 2, QLatin1Char('#')));
        }
    } else {
        if (strColor.length() == 9) {
            // #AARRGGBB
            strColor = strColor.replace('#', QLatin1String("0x"));
            uint intval = strColor.toUInt(&ok, 16);
            color.setRgb((intval >> 16) & 0xff,  // r
                         (intval >> 8) & 0xff,   // g
                         intval & 0xff,          // b
                         (intval >> 24) & 0xff); // a
        } else if (strColor.length() == 8) {
            // 0xRRGGBB
            strColor = strColor.replace('#', QLatin1String("0x"));
            color = QColor::fromString(strColor);
        } else {
            // #RRGGBB, #RGB
            color = QColor::fromString(strColor);
        }
    }

    return color;
}

QString QColorUtils::colorToString(const QColor &color, bool alpha)
{
    QString colorStr;
    QTextStream stream(&colorStr);
    stream << "0x";
    stream.setIntegerBase(16);
    stream.setFieldWidth(2);
    stream.setFieldAlignment(QTextStream::AlignRight);
    stream.setPadChar('0');
    stream << color.red() << color.green() << color.blue();
    if (alpha) {
        stream << color.alpha();
    } else {
        // MLT always wants 0xRRGGBBAA format
        stream << "ff";
    }
    return colorStr;
}

QColor QColorUtils::complementary(QColor color)
{
    color = color.toHsv();
    int hue = color.hsvHue() + 180;
    if (hue > 359) {
        hue -= 360;
    }
    color.setHsv(hue, color.hsvSaturation(), color.value());
    return color;
}
