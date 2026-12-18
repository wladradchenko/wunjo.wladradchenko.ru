/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "project/dialogs/clipduration.h"
#include <QVariantMap>
#include <QUrl>
#include <memory>

class AssetParameterView;
class MenuModel;
class QWindow;
namespace Mlt {
class Producer;
}

class Generators final : public ClipDuration
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap initial MEMBER m_initial CONSTANT)
    Q_PROPERTY(QUrl preview MEMBER m_preview NOTIFY previewChanged)
public:
    explicit Generators(const QString &path);
    ~Generators() override;
    static void getGenerators(const QStringList &producers, MenuModel *menu);
    static QPair<QString, QString> parseGenerator(const QString &path, const QStringList &producers);
    QUrl run(QWindow *owner);
    Q_INVOKABLE void updateDuration(int duration);
    Q_INVOKABLE bool save(const QUrl &url, int duration);
Q_SIGNALS:
    void previewChanged();

private:
    bool hasAudio() const;
    void updateProducer();
    std::unique_ptr<Mlt::Producer> m_producer;
    std::unique_ptr<AssetParameterView> m_view;
    QMap<QString, QStringList> m_audioCondition;
    QVariantMap m_initial;
    QUrl m_preview;
    QUrl m_saved;
    bool m_refreshDuration{false};
};
