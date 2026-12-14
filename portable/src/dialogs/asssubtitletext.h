/*
    SPDX-FileCopyrightText: 2024 Chengkun Chen <serix2004@gmail.com>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include <QList>
#include <QPair>
#include <QStringList>
#include <QStringView>

namespace AssSubtitleText {

struct Range {
    int start;
    int end;
};

struct Override {
    Range source;
    int visiblePosition;
    QString tags;
};

struct Projection {
    QString text;
    QList<Range> characters;
    QList<Override> overrides;

    int sourcePosition(int position, int sourceLength) const;
    int displayPosition(int position) const;
};

Projection project(QStringView source);
QString replacePlainText(const QString &source, const Projection &projection, const QString &replacement);
QString stripOverrides(const QString &source);
QString overrideValue(QStringView tags, const QString &name);
QString setOverrides(const QString &source, const Projection &projection, int position,
                     const QList<QPair<QString, QString>> &values);
QString setOverride(const QString &source, const Projection &projection, Range selection, const QString &name,
                    const QString &value, const QString &restore);
QStringList completions(const QString &text, int position);
int completionStart(const QString &text, int position);

}
