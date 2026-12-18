/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "abstractparamwidget.hpp"
#include "utils/effectgeometry.hpp"

class Monitor;

class GeometryEditWidget final : public AbstractParamWidget
{
    Q_OBJECT
public:
    GeometryEditWidget(std::shared_ptr<AssetParameterModel> model, const QModelIndex &index, QSize frameSize, QObject *parent, int position = 0);
    void slotRefresh() override;
    void slotShowComment(bool) override {}
    void slotInitMonitor(bool active, bool outside) override;
    void refreshAt(int position);

Q_SIGNALS:
    void keyframeEdited(const QString &value, int component, bool undo);
    void monitorEdited(const QPersistentModelIndex &index, const QVariant &value);

private:
    void loadGeometry(const QString &value);
    void refreshFields();
    void handleCommand(const QString &name, const QVariant &data);
    void editField(int field, double value, bool undo);
    void applyAction(const QString &action);
    void publish(int component, bool undo);
    void updateMonitor();
    void updateLock();
    void monitorSeek(int position);
    void monitorRectChanged(const QRectF &rect);

    Monitor *m_monitor;
    EffectGeometry m_geometry;
    EffectGeometry m_beforeDrag;
    bool m_previewing{false};
    bool m_animated{false};
    bool m_active{false};
    bool m_inside{false};
    QPersistentModelIndex m_rotation;
    QPersistentModelIndex m_anchor;
};
