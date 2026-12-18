// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "projectbinpanel.h"
#include "core.h"
#include "projectbincontrols.h"
#include "projectbinview.h"
#include "tagwidget.hpp"
#include <QQuickItem>

using namespace Qt::StringLiterals;

ProjectBinPanel::ProjectBinPanel(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_controls(new ProjectBinControls(this))
    , m_tagsWidget(new TagWidget(this))
{
    setInitialProperties({{u"controls"_s, QVariant::fromValue(m_controls)}, {u"tagPanel"_s, QVariant::fromValue(m_tagsWidget)}});
    loadFromModule(u"online.wunjo.make"_s, u"ProjectBinWorkspace"_s);
    m_viewport = rootObject()->findChild<QQuickItem *>(u"binViewport"_s);
}

ProjectBinView *ProjectBinPanel::replaceView(bool grid)
{
    delete m_itemView;
    m_itemView = new ProjectBinView(grid, this);
    return m_itemView;
}

QString ProjectBinPanel::dockName() const
{
    const QObject *dock = rootObject()->parentItem();
    return dock ? dock->objectName() : QString();
}
