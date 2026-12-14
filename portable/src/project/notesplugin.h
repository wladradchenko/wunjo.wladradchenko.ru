/*
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include <QObject>

class NotesWidget;
class WunjoDoc;
namespace KDDockWidgets::QtWidgets {
class DockWidget;
}

class NotesPlugin : public QObject
{
    Q_OBJECT

public:
    explicit NotesPlugin(KDDockWidgets::QtWidgets::DockWidget *tabbedDock, QObject *parent);
    NotesWidget *widget() const;
    void clear();
    void showDock();
    void setProject(WunjoDoc *document);

private:
    NotesWidget *m_widget;
    KDDockWidgets::QtWidgets::DockWidget *m_notesDock;
    QMetaObject::Connection m_modifiedConnection;
};
