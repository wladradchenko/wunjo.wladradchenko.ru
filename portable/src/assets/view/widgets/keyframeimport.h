/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QObject>
#include <QVariantMap>
#include <memory>

class AssetParameterModel;
class QWindow;

class KeyframeImport : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap options READ options NOTIFY optionsChanged)

public:
    explicit KeyframeImport(const QString &clipboard, std::shared_ptr<AssetParameterModel> model, int start, int duration, QObject *parent = nullptr);
    ~KeyframeImport() override;
    void show(QWindow *owner, QObject *timecode);
    QVariantMap options() const;
    Q_INVOKABLE void setOption(const QString &name, const QVariant &value);
    Q_INVOKABLE bool accept();
    Q_INVOKABLE void cancel();

Q_SIGNALS:
    void optionsChanged();

private:
    struct Session;
    std::unique_ptr<Session> m_session;
};
