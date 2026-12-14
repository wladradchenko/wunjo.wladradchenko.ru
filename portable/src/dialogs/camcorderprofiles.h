/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include <QMap>
#include <QObject>
#include <QStringList>
#include <QVariantMap>

class QWindow;

class CamcorderProfiles : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap entries READ entries NOTIFY changed)
    Q_PROPERTY(QStringList names READ names NOTIFY namesChanged)
    Q_PROPERTY(QString validationError READ validationError NOTIFY changed)

public:
    CamcorderProfiles();

    static QMap<QString, QString> profiles();
    static QStringList fields(const QString &pattern);
    static bool edit(QWindow *parent);

    QVariantMap entries() const;
    QStringList names() const;
    QString validationError() const;

    Q_INVOKABLE QString add(const QString &name, const QString &source);
    Q_INVOKABLE void remove(const QString &name);
    Q_INVOKABLE void setField(const QString &name, int index, const QString &value);
    Q_INVOKABLE void restoreDefaults();
    Q_INVOKABLE QString save();

Q_SIGNALS:
    void changed();
    void namesChanged();

private:
    static QMap<QString, QStringList> decode(const QMap<QString, QString> &profiles);
    static QString encode(const QStringList &fields);

    const QMap<QString, QStringList> m_initial;
    QMap<QString, QStringList> m_draft;
    bool m_saved{false};
};
