// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QMap>
#include <QObject>
#include <QStringList>

class ProxyWarning : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString projectName MEMBER m_projectName CONSTANT)
    Q_PROPERTY(QString commandHtml READ commandHtml CONSTANT)
    Q_PROPERTY(bool blocked READ blocked CONSTANT)

public:
    ProxyWarning(const QString &projectName, const QString &encoder, const QMap<QString, QString> &properties);

    bool required() const { return m_blocked || !m_unknown.isEmpty(); }
    bool blocked() const { return m_blocked; }
    QString commandHtml() const;

    Q_INVOKABLE void accept(bool allowProject, bool always);
    bool apply(QMap<QString, QString> &properties) const;
    QStringList parametersToRemember() const;

private:
    enum class Decision { Abort, Discard, AllowProject, AllowAlways };

    const QString m_projectName;
    const QString m_encoder;
    const QString m_parameters;
    const QString m_extension;
    QStringList m_unknown;
    bool m_blocked = false;
    Decision m_decision = Decision::Abort;
};
