// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "project/dialogs/clipduration.h"
#include <QVariantMap>
#include <optional>

class TimelineItemModel;

class TimelineDialog final : public ClipDuration
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap initial MEMBER m_initial CONSTANT)
public:
    TimelineDialog(const Timecode &timecode, QVariantMap initial, bool frames = false);
    static std::optional<QVariantMap> run(const QString &type, QVariantMap initial);
    static QVariantMap tracks(const TimelineItemModel &model, int reference, bool deleting, int active);
    static int insertionPosition(int position, bool audio, bool under, bool mixed);
    Q_INVOKABLE void accept(const QVariantMap &values);
    const std::optional<QVariantMap> &result() const { return m_result; }

private:
    const QVariantMap m_initial;
    std::optional<QVariantMap> m_result;
};
