/*
    SPDX-FileCopyrightText: 2022 Gary Wang <wzc782970009@gmail.com>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "utils/gentime.h"
#include "markerdialogbase.h"

class ExportGuidesDialog : public MarkerDialogBase
{
    Q_OBJECT

public:
    explicit ExportGuidesDialog(const MarkerListModel *model, GenTime duration, QWindow *parent = nullptr);
    void exec();

    Q_INVOKABLE QVariantMap generate(int category, int type, const QString &format, int offsetFrames) const;
    Q_INVOKABLE void copy(const QString &text) const;
    Q_INVOKABLE QVariantMap save(const QUrl &url, int type, const QString &text) const;
    Q_INVOKABLE void rememberFormat(const QString &format) const;

private:
    QString ffmpegChapters(int category, const GenTime &offset) const;

    const MarkerListModel *m_model;
    const GenTime m_projectDuration;
};
