/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include <QObject>
#include <QPointer>
#include <QVariantMap>

class MarkerListModel;
class QWindow;

class MarkerDialogBase : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool frameDisplay READ frameDisplay CONSTANT)

public:
    explicit MarkerDialogBase(QWindow *parent);
    bool frameDisplay() const;
    Q_INVOKABLE QString formatFrame(int frame, int offset) const;
    Q_INVOKABLE int parseFrame(const QString &text, int offset) const;
    static QVariantList categories(const MarkerListModel *model = nullptr);

protected:
    void openWindow(const QString &component, QVariantMap properties = {});

private:
    QPointer<QWindow> m_parent;
};
