/*
    SPDX-FileCopyrightText: 2024 Chengkun Chen <serix2004@gmail.com>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include "definitions.h"

#include <QImage>
#include <QObject>
#include <QSet>
#include <QUrl>
#include <QVariantMap>
#include <memory>

class SubtitleModel;
class QWidget;
class QWindow;

class SubtitleStyleEdit : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap settings READ settings CONSTANT)
    Q_PROPERTY(bool fixedName READ fixedName CONSTANT)
    Q_PROPERTY(QUrl previewSource READ previewSource NOTIFY previewChanged)

public:
    static const SubtitleStyle getStyle(QWidget *parent, const SubtitleStyle &style, QString &styleName, std::shared_ptr<const SubtitleModel> model,
                                        bool global, bool *ok, QWindow *transientParent = nullptr);
    QVariantMap settings() const;
    bool fixedName() const;
    QUrl previewSource() const;
    Q_INVOKABLE void renderPreview(const QVariantMap &settings, const QString &text);
    Q_INVOKABLE QString save(const QVariantMap &settings);

Q_SIGNALS:
    void previewChanged();

private:
    SubtitleStyleEdit(const SubtitleStyle &style, const QString &name, const SubtitleModel &model, bool global);
    void exec(QWindow *owner);
    SubtitleStyle readStyle(const QVariantMap &settings) const;

    SubtitleStyle m_style;
    QString m_name;
    QSet<QString> m_existingNames;
    QSize m_resolution;
    QString m_providerId;
    QImage m_preview;
    int m_revision{0};
    bool m_fixedName;
    bool m_accepted{false};
};
