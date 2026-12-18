// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "clipjobdialog.h"

class QWindow;

// Multi-selection can contain both files and directories. Paths remain local
// because the import scanner and the frame encoder use the filesystem directly.
class MediaPicker final : public ClipJobDialog
{
    Q_OBJECT
public:
    explicit MediaPicker(QVariantMap initial);
    bool run(QWindow *parent);
    Q_INVOKABLE QUrl folder(const QString &path) const;
    Q_INVOKABLE QUrl newFolder(QWindow *parent, const QUrl &directory) const;
    Q_INVOKABLE bool confirm(QWindow *parent, const QUrl &directory, const QStringList &paths, const QString &fileName, const QVariantMap &options);
};
