/*
SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle <jb@kdenlive.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QObject>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

class QAction;
class QuickPanel;

/** The selected clip's tags and their actions. */
class TagWidget : public QObject
{
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("Project Bin tag buttons are owned by the editor")
    Q_PROPERTY(QVariantList tagButtons READ tagButtons NOTIFY tagButtonsChanged)

public:
    explicit TagWidget(QuickPanel *view);
    void setTagData(const QString &tagData = QString());
    void rebuildTags(const QMap<int, QStringList> &newTags);
    QVariantList tagButtons() const;
    Q_INVOKABLE void toggleTag(int row);
    Q_INVOKABLE void dragTag(int row);
    Q_INVOKABLE void showTagsConfig();

Q_SIGNALS:
    void tagButtonsChanged();
    void switchTag(const QString &tag, bool add);
    void updateProjectTags(const QMap<int, QStringList> &oldTags, const QMap<int, QStringList> &newTags);

private:
    QuickPanel *const m_view;
    QList<QAction *> m_tags;
};
