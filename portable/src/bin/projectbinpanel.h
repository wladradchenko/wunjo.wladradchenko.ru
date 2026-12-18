// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "widgets/quickpanel.h"

class ProjectBinControls;
class ProjectBinView;
class TagWidget;

// The editor supplies the actions and the project model. The visual tree can
// live in either a native Quick dock or the existing desktop window.
class ProjectBinPanel : public QuickPanel
{
public:
    explicit ProjectBinPanel(QObject *parent);
    ProjectBinView *replaceView(bool grid);
    ProjectBinControls *controls() const { return m_controls; }
    QQuickItem *viewport() const { return m_viewport; }
    QString dockName() const;

protected:
    ProjectBinControls *const m_controls;
    TagWidget *const m_tagsWidget;
    QQuickItem *m_viewport = nullptr;
    ProjectBinView *m_itemView = nullptr;
};
