/*
    SPDX-FileCopyrightText: 2007 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-FileCopyrightText: 2013 Jean-Nicolas Artaud <jeannicolasartaud@gmail.com>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "project/dialogs/clipjobdialog.h"

class InvalidDialog final : public ClipJobDialog
{
    Q_OBJECT
    Q_PROPERTY(QStringList paths READ paths NOTIFY clipsChanged)
public:
    explicit InvalidDialog(const QString &message);
    void addClip(const QString &id, const QString &path);
    QStringList paths() const { return m_paths; }
    QStringList getIds() const { return m_ids; }

Q_SIGNALS:
    void clipsChanged();

private:
    QStringList m_ids;
    QStringList m_paths;
};
