/*
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "notesplugin.h"
#include "core.h"
#include "dialogs/noteswidget.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "project/projectmanager.h"

#include <KLocalizedString>
#include <kddockwidgets/DockWidget.h>
#include <kddockwidgets/core/DockWidget.h>

NotesPlugin::NotesPlugin(KDDockWidgets::QtWidgets::DockWidget *tabbedDock, QObject *parent)
    : QObject(parent)
    , m_widget(new NotesWidget())
{
    connect(m_widget, &NotesWidget::seekProject, pCore->projectManager(), &ProjectManager::seekTimeline);
    m_notesDock = pCore->window()->addDock(i18n("Project Notes"), QStringLiteral("notes_widget"), m_widget, KDDockWidgets::Location_None, tabbedDock);
    m_notesDock->close();
    m_notesDock->setFocusProxy(m_widget);
}

void NotesPlugin::setProject(WunjoDoc *document)
{
    disconnect(m_modifiedConnection);
    m_modifiedConnection = connect(m_widget, &NotesWidget::textChanged, document, [document] { document->setModified(true); });
}

void NotesPlugin::showDock()
{
    m_notesDock->open();
    if (m_notesDock->asDockWidgetController()->isTabbed()) {
        m_notesDock->setAsCurrentTab();
    }
}

NotesWidget *NotesPlugin::widget() const
{
    return m_widget;
}

void NotesPlugin::clear()
{
    m_widget->setHtml({});
}
