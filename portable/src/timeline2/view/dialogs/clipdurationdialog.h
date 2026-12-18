/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "definitions.h"

#include <QVariantMap>
#include <memory>
#include <unordered_set>

class TimelineItemModel;

class ClipDurationDialog final
{
public:
    explicit ClipDurationDialog(std::shared_ptr<TimelineItemModel> model);
    void edit(const std::unordered_set<int> &clipIds);

private:
    void apply(const QVariantMap &edit, bool showCrop, bool applyAll);
    std::shared_ptr<TimelineItemModel> m_model;
    ItemInfo m_firstItemInfo;
};
