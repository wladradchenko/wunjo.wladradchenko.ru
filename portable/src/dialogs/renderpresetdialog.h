// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include <QObject>
#include <QVariantMap>

class RenderPresetEditor final : public QObject
{
    Q_OBJECT
public:
    using QObject::QObject;
    Q_INVOKABLE QVariantMap draft(const QString &source, bool edit) const;
    Q_INVOKABLE QVariantMap preview(const QVariantMap &draft) const;
    Q_INVOKABLE QVariantMap save(const QVariantMap &draft, bool overwrite);
    Q_INVOKABLE void showParameters(bool visible);
Q_SIGNALS:
    void saved(const QString &name);
};
