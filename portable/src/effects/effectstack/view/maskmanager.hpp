/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "definitions.h"
#include "assets/stackitem.hpp"

#include <QDir>
#include <QMutex>
#include <QReadWriteLock>
#include <QTimer>
#include <memory>

class ProjectClip;
class AutomaskHelper;

class MaskManager : public StackItem
{
    Q_OBJECT
public:
    MaskManager(QObject *parent);
    virtual ~MaskManager() override;
    void setOwner(ObjectId owner);
    bool jobRunning() const;
    /** @brief return true if a mask job is running */
    bool isLocked() const;

public Q_SLOTS:
    bool launchSimpleSam();
    void abortPreviewByMonitor();
    void slotOpenFolder();

private Q_SLOTS:
    bool initMaskMode(bool autoAdd = false, bool editMode = false);
    void addControlPoint(int position, QSize frameSize, int xPos, int yPos, bool extend, bool exclude);
    void moveControlPoint(int ix, int position, QSize frameSize, int xPos, int yPos);
    void addControlRect(int position, QSize frameSize, const QRect rect, bool extend);
    void previewMask(bool show);
    void editMask(bool show);
    void generateMask();
    void loadMasks();
    void checkModelAvailability();
    void applyMask();
    void deleteMask();
    void importMask();

private:
    ObjectId m_owner{WunjoObjectType::NoItem, {}};
    ObjectId m_filterOwner{WunjoObjectType::NoItem, {}};
    AutomaskHelper *m_maskHelper;
    QPoint m_zone;
    QDir m_maskFolder;
    bool m_connected{false};
    QTimer m_paramsTimer;
    std::shared_ptr<ProjectClip> getOwnerClip();
    void exportFrames(bool autoAdd, bool editMode = false);
    void disconnectMonitor();
    void setStatus(const QString &message, bool warning = false, const QString &action = {});
    void handleCommand(const QString &action, const QVariant &value);
    void resetMode();
    const MaskInfo *selection() const;
    QVector<MaskInfo> m_masks;
    int m_selected{-1};
    bool m_editing{false};
    bool m_previewing{false};
    QString m_log;

Q_SIGNALS:
    void maskReady();
    void progressUpdate(int progress, bool exportStep = false);
};
