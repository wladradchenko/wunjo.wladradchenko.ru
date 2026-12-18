// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "colorscopes/videoscopegraph.h"
#include <QPointer>
#include <QTimer>

class AbstractMonitor;

class QuickPanel;

class ScopeManager : public QObject
{
    Q_OBJECT
public:
    explicit ScopeManager(QObject *parent = nullptr);
    QStringList getScopesNames() const { return m_scopeNames; }

public Q_SLOTS:
    void slotCheckActiveScopes();

private Q_SLOTS:
    void exportPlane();

private:
    struct Panel {
        QPointer<QuickPanel> view;
        VideoScopeGraph *graph;
    };
    void createScope(VideoScopeGraph::Kind kind, const QString &title, const QString &name);
    void updateRenderer();
    void updateMonitoring();
    void distributeFrame(const QImage &frame);

    QList<Panel> m_panels;
    QStringList m_scopeNames;
    QPointer<AbstractMonitor> m_renderer;
    QTimer m_visibilityTimer;
};
