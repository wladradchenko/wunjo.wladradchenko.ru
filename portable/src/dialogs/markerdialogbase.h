/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include <QObject>
#include <QVariantMap>

class MarkerListModel;
class QWidget;

class MarkerDialogBase : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool frameDisplay READ frameDisplay CONSTANT)

public:
    explicit MarkerDialogBase(QWidget *parent);
    bool frameDisplay() const;
    Q_INVOKABLE QString formatFrame(int frame, int offset) const;
    Q_INVOKABLE int parseFrame(const QString &text, int offset) const;

protected:
    static QVariantList categories(const MarkerListModel *model = nullptr);
    void openWindow(const QString &component, QVariantMap properties = {});

private:
    QWidget *m_parent;
};
