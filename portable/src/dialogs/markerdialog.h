/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "definitions.h"
#include "markerdialogbase.h"

#include <QFutureWatcher>
#include <QImage>
#include <QTimer>
#include <memory>

class ProjectClip;

class MarkerDialog : public MarkerDialogBase
{
    Q_OBJECT
    Q_PROPERTY(QUrl preview READ preview NOTIFY previewChanged)

public:
    enum class Mode { Edit, Add, Category, Zone };

    MarkerDialog(std::shared_ptr<ProjectClip> clip, const CommentedTime &marker, const QString &caption, Mode mode, QWindow *parent);
    ~MarkerDialog() override;

    static bool edit(MarkerListModel &model, const GenTime &position, QWindow *parent, bool createIfMissing, std::shared_ptr<ProjectClip> clip);
    static bool changeCategory(MarkerListModel &model, const QList<GenTime> &positions, QWindow *parent);
    static bool add(MarkerListModel &model, const GenTime &position, QWindow *parent, std::shared_ptr<ProjectClip> clip);

    bool exec();
    const CommentedTime &marker() const;
    void rememberDefaultCategory() const;

    QUrl preview() const;
    Q_INVOKABLE void requestPreview(int frame);
    Q_INVOKABLE void acceptMarker(int frame, int end, const QString &comment, int category, int count, int interval);

Q_SIGNALS:
    void previewChanged();

private:
    void updatePreview();
    int maximumFrame() const;
    void cacheThumbnail();

    const std::shared_ptr<ProjectClip> m_clip;
    CommentedTime m_marker;
    QString m_caption;
    const Mode m_mode;
    bool m_accepted{false};
    int m_occurrences{1};
    int m_intervalFrames;
    QString m_providerId;
    int m_previewFrame{-1};
    int m_requestedFrame{-1};
    int m_loadedFrame{-1};
    QImage m_thumbnail;
    QTimer m_previewTimer;
    QFutureWatcher<QImage> m_watcher;
};
