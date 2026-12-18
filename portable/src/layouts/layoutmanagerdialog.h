/*
SPDX-FileCopyrightText: 2012 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-FileCopyrightText: 2020 Julius Künzel <julius.kuenzel@kde.org>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "layouts/layoutcollection.h"
#include <QObject>
#include <QUrl>
#include <QVariantList>

class LayoutManagerDialog final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList layouts READ layouts NOTIFY layoutsChanged)
    Q_PROPERTY(QString currentId MEMBER m_currentId NOTIFY currentChanged)
public:
    LayoutManagerDialog(const LayoutCollection &layouts, const QString &currentId);
    QVariantList layouts() const;
    Q_INVOKABLE void rename(const QString &id, const QString &name);
    Q_INVOKABLE void move(int offset);
    Q_INVOKABLE void remove();
    Q_INVOKABLE void reset();
    Q_INVOKABLE void importLayout(const QUrl &url);
    Q_INVOKABLE void exportLayout(const QUrl &url);
    Q_INVOKABLE QUrl suggestedExport() const;

Q_SIGNALS:
    void layoutsChanged();
    void currentChanged();

private:
    void refresh(const QString &id);
    LayoutCollection m_previewCollection;
    QString m_currentId;
};
