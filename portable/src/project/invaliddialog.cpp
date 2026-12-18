/*
    SPDX-FileCopyrightText: 2007 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-FileCopyrightText: 2013 Jean-Nicolas Artaud <jeannicolasartaud@gmail.com>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "invaliddialog.h"

InvalidDialog::InvalidDialog(const QString &message)
    : ClipJobDialog({{QStringLiteral("message"), message}})
{
}

void InvalidDialog::addClip(const QString &id, const QString &path)
{
    if (m_ids.contains(id)) {
        return;
    }
    m_ids.append(id);
    m_paths.append(path);
    Q_EMIT clipsChanged();
}
