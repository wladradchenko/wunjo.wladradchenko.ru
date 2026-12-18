/*
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include <QObject>

class NotesWidget;
class WunjoDoc;
#include "layouts/editordock.h"

class NotesPlugin : public QObject
{
    Q_OBJECT

public:
    explicit NotesPlugin(EditorDock *tabbedDock, QObject *parent);
    NotesWidget *widget() const;
    void clear();
    void showDock();
    void setProject(WunjoDoc *document);

private:
    NotesWidget *m_widget;
    EditorDock *m_notesDock;
    QMetaObject::Connection m_modifiedConnection;
};
