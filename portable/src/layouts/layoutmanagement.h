/*
SPDX-FileCopyrightText: 2012 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-FileCopyrightText: 2020 Julius Künzel <julius.kuenzel@kde.org>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "layoutcollection.h"
#include <QMap>
#include <QObject>
#include <QTimer>
#include <QVariantList>

class KSelectAction;
class KActionCategory;
class QAction;
class LayoutManagement : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList shortcuts MEMBER m_shortcuts NOTIFY shortcutsChanged)
    Q_PROPERTY(QString currentLayout MEMBER m_currentLayoutId NOTIFY currentLayoutChanged)
    Q_PROPERTY(bool saving READ saving NOTIFY savingChanged)

public:
    explicit LayoutManagement(QObject *parent);

    bool saving() const { return m_autosaveDisplayTimer.isActive(); }
Q_SIGNALS:
    void shortcutsChanged();
    void currentLayoutChanged();
    void aboutToRestore();
    void savingChanged();

public Q_SLOTS:
    /** @brief Loads a layout by LayoutInfo. */
    bool slotLoadLayout(LayoutInfo layout, bool onlyIfNoPrevious = false);
    /** @brief Load a layout by its name. */
    bool slotLoadLayoutById(const QString &layoutId);
    bool slotLoadLayoutFromData(const QString &layoutData, bool onlyIfNoPrevious = false);
    /** @brief Load a layout by its name. */
    void adjustLayoutToDar();

private Q_SLOTS:
    /** @brief Saves the widget layout. */
    void slotSaveLayout();
    /** @brief Loads a layout from a QAction containing its ID (for Toolbar buttons). */
    void slotLoadLayoutFromAction(QAction *action);
    /** @brief Manage layout. */
    void slotManageLayouts();
private:
    void initializeLayouts();
    void setCurrentLayout(const QString &id);
    QVariantList m_shortcuts;
    QTimer m_autosaveDisplayTimer;
    KSelectAction *m_loadLayout;
    QList<QAction *> m_layoutActions;
    LayoutCollection m_layoutCollection;
    KActionCategory *m_layoutCategory;
    QString m_currentLayoutId;
    bool m_firstLayoutLoaded{false};
};
