/*
    SPDX-FileCopyrightText: 2023 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include <QObject>
#include <QUrl>
#include <QVariantList>
#include <QVariantMap>
#include <optional>

class QWindow;

class ImportSubtitle : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList encodings READ encodings CONSTANT)
    Q_PROPERTY(double projectFps READ projectFps CONSTANT)

public:
    struct Options {
        QString path;
        QByteArray encoding;
        QString trackName;
        bool createTrack;
        bool atPlayhead;
        float sourceRate;
        float targetRate;
    };

    static std::optional<Options> getOptions(const QString &path, bool createTrack, QWindow *owner);
    QVariantList encodings() const;
    double projectFps() const;
    Q_INVOKABLE QString localPath(const QUrl &url) const;
    Q_INVOKABLE QVariantMap inspect(const QString &path, const QString &encoding = {});
    Q_INVOKABLE bool accept(const QString &path, const QString &encoding, bool createTrack, const QString &trackName,
                            bool atPlayhead, double sourceRate, double targetRate);

private:
    std::optional<Options> m_options;
};
