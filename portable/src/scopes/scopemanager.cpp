// SPDX-FileCopyrightText: 2011 Simon Andreas Eugster <simon.eu@gmail.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "scopemanager.h"
#include "colorscopes/planeexport.h"
#include "core.h"
#include "mainwindow.h"
#include "layouts/workspacepanels.h"
#include "monitor/monitor.h"
#include "monitor/monitormanager.h"
#include "project/dialogs/projectdialog.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include "widgets/quickpanel.h"
#include "layouts/editordock.h"

using namespace Qt::StringLiterals;

ScopeManager::ScopeManager(QObject *parent)
    : QObject(parent)
{
    m_visibilityTimer.setSingleShot(true);
    m_visibilityTimer.setInterval(100);
    connect(&m_visibilityTimer, &QTimer::timeout, this, &ScopeManager::updateMonitoring);
    auto *manager = pCore->monitorManager();
    connect(manager, &MonitorManager::checkColorScopes, this, &ScopeManager::updateRenderer);
    connect(manager, &MonitorManager::clearScopes, this, [this] {
        if (m_renderer) {
            m_renderer->disconnect(this);
            m_renderer = nullptr;
        }
    });
    connect(manager, &MonitorManager::checkScopes, this, &ScopeManager::slotCheckActiveScopes);
    createScope(VideoScopeGraph::Vector, i18n("Vectorscope"), u"vectorscope"_s);
    createScope(VideoScopeGraph::Waveform, i18n("Waveform"), u"waveform"_s);
    createScope(VideoScopeGraph::Parade, i18n("RGB Parade"), u"rgb_parade"_s);
    createScope(VideoScopeGraph::Histogram, i18n("Histogram"), u"histogram"_s);
    updateRenderer();
}

void ScopeManager::createScope(VideoScopeGraph::Kind kind, const QString &title, const QString &name)
{
    auto [view, graph] = WorkspacePanels::videoScope(EditorWorkspace::panelParent(pCore->window()), kind);
    if (kind == VideoScopeGraph::Vector) {
        connect(view->rootObject(), SIGNAL(exportRequested()), this, SLOT(exportPlane()));
    }
    connect(view->rootObject(), SIGNAL(frameRequested()), this, SLOT(slotCheckActiveScopes()));
    m_panels.append({view, graph});
    connect(view, &QuickPanel::panelVisibilityChanged, this, &ScopeManager::slotCheckActiveScopes);
    m_scopeNames << name;
    auto *dock = pCore->window()->addDock(title, name, EditorWorkspace::surface(view));
    connect(dock, &EditorDock::isOpenChanged, this, &ScopeManager::slotCheckActiveScopes);
    dock->close();
}

void ScopeManager::exportPlane()
{
    PlaneExport plane;
    ProjectDialog::exec(Core::sharedQmlEngine(), pCore->window()->editorWindow(), u"ColorPlaneWindow"_s, &plane);
}

void ScopeManager::distributeFrame(const QImage &frame)
{
    for (const auto &panel : std::as_const(m_panels)) {
        if (panel.view && panel.view->isVisible()) {
            panel.graph->setFrame(frame);
        }
    }
    // Each graph has retained its own implicitly shared frame. Release the monitor once per input.
    if (m_renderer) {
        Q_EMIT m_renderer->scopesClear();
    }
}

void ScopeManager::updateRenderer()
{
    if (m_renderer) {
        m_renderer->disconnect(this);
    }
    m_renderer = pCore->monitorManager()->activeMonitor();
    if (m_renderer) {
        connect(m_renderer, &AbstractMonitor::frameUpdated, this, &ScopeManager::distributeFrame);
        slotCheckActiveScopes();
    }
}

void ScopeManager::slotCheckActiveScopes()
{
    m_visibilityTimer.start();
}

void ScopeManager::updateMonitoring()
{
    auto *manager = pCore->monitorManager();
    WunjoSettings::setMonitor_audio(pCore->audioMixerVisible);
    manager->slotUpdateAudioMonitoring();
    const bool active = std::any_of(m_panels.cbegin(), m_panels.cend(), [](const Panel &panel) {
        return panel.view && panel.view->isVisible();
    });
    for (const auto id : {Wunjo::ProjectMonitor, Wunjo::ClipMonitor}) {
        if (auto *monitor = static_cast<Monitor *>(manager->monitor(id))) {
            monitor->sendFrameForAnalysis(active);
        }
    }
    if (active && m_renderer) {
        m_renderer->refreshMonitorIfActive();
    }
}
