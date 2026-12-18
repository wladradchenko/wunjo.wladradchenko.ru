/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "clipdurationdialog.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "wunjosettings.h"
#include "timeline2/model/compositionmodel.hpp"
#include "timeline2/model/groupsmodel.hpp"
#include "timeline2/model/timelineitemmodel.hpp"

#include "timelinedialog.h"
#include <utility>

ClipDurationDialog::ClipDurationDialog(std::shared_ptr<TimelineItemModel> model)
    : m_model(std::move(model))
{
}

void ClipDurationDialog::edit(const std::unordered_set<int> &clipIds)
{
    // Calculate bounds for the resize
    int pos = -1;
    int maxLength = -1;
    int itemIn = -1;
    int minimumOffset = -1;
    int maximumOffset = INT_MAX;
    // Use first item in timeline as reference item
    bool groupedSameClip = true;
    for (auto &id : clipIds) {
        if (!m_model->isItem(id)) {
            continue;
        }
        ItemInfo currentInfo = m_model->getItemInfo(id);
        int currentPos = currentInfo.position;
        if (pos == -1) {
            pos = currentPos;
            m_firstItemInfo = currentInfo;
        } else if (currentPos < pos) {
            groupedSameClip = false;
            pos = currentPos;
            m_firstItemInfo = currentInfo;
        } else if (currentPos > pos) {
            groupedSameClip = false;
        } else if (currentInfo.playTime != m_firstItemInfo.playTime || currentInfo.cropStart != m_firstItemInfo.cropStart) {
            groupedSameClip = false;
        }
        int currentMaxFrame = -1;
        int currentMinFrame = -1;
        if (m_model->isClip(id)) {
            int currentIn = currentInfo.cropStart;
            if (itemIn == -1) {
                itemIn = currentIn;
            } else if (itemIn > -1 && itemIn != currentIn) {
                // Disable crop if the clips have different in points
                itemIn = -2;
            }
            const QString binId = m_model->getClipBinId(id);
            std::shared_ptr<ProjectClip> clip = pCore->projectItemModel()->getClipByBinID(binId);
            if (clip && clip->hasLimitedDuration()) {
                int currentMaxLength = clip->getProducerDuration();
                if (maxLength == -1 || currentMaxLength < maxLength) {
                    maxLength = currentMaxLength;
                }
            } else {
                itemIn = -2;
            }
            // Check if there is another selected clip appended
            int nextPos = currentPos + currentInfo.playTime;
            int nextId = m_model->getTrackById(currentInfo.trackId)->getClipByStartPosition(nextPos);
            if (nextId > -1 && clipIds.find(nextId) != clipIds.end()) {
                // Next clip is also selected, ignore max frame
            } else {
                currentMaxFrame = m_model->getTrackById(currentInfo.trackId)->getBlankSizeNearClip(id, true);
            }
            if (currentPos > 0) {
                int prevId = m_model->getTrackById(currentInfo.trackId)->getClipByPosition(currentPos - 1);
                if (prevId > -1 && clipIds.find(prevId) != clipIds.end()) {
                    // Previous clip is selected, ignore
                } else {
                    currentMinFrame = qMax(0, m_model->getTrackById(currentInfo.trackId)->getBlankSizeNearClip(id, false));
                }
            }
        } else if (m_model->isComposition(id)) {
            currentMaxFrame = m_model->getTrackById(currentInfo.trackId)->getBlankSizeNearComposition(id, true);
            currentMinFrame = qMax(0, m_model->getTrackById(currentInfo.trackId)->getBlankSizeNearComposition(id, false));
        } else if (m_model->isSubTitle(id)) {
            // TODO
        }
        if (currentMinFrame > -1) {
            if (minimumOffset == -1 || currentMinFrame < minimumOffset) {
                minimumOffset = currentMinFrame;
            }
        }
        if (currentMaxFrame < INT_MAX && currentMaxFrame < maximumOffset) {
            maximumOffset = currentMaxFrame;
        }
    }

    if (pos < 0) {
        return;
    }
    const bool activeRipple = pCore->activeTool() == ToolType::RippleTool;
    const bool multiple = clipIds.size() > 1 && !groupedSameClip;
    const int duration = m_firstItemInfo.playTime;
    const int end = maximumOffset >= 0 && maximumOffset < INT_MAX ? pos + duration + maximumOffset : -1;
    const bool showCrop = itemIn >= 0 && maxLength > 0;
    const auto edit = TimelineDialog::run(QStringLiteral("ClipDurationWindow"),
                                          {{"position", pos}, {"duration", duration}, {"crop", showCrop ? itemIn : 0},
                                           {"length", showCrop ? maxLength : m_firstItemInfo.maxDuration}, {"offset", pCore->currentTimelineOffset()},
                                           {"start", minimumOffset >= 0 ? pos - minimumOffset : 0}, {"end", end}, {"showCrop", showCrop},
                                           {"count", int(clipIds.size())}, {"grouped", groupedSameClip}, {"activeRipple", activeRipple},
                                           {"ripple", WunjoSettings::rippleResize()}});
    if (!edit) {
        return;
    }
    if (multiple && !activeRipple) {
        WunjoSettings::setRippleResize(edit->value("ripple").toBool());
    }
    apply(*edit, showCrop, !multiple || edit->value("applyAll").toBool());
}

void ClipDurationDialog::apply(const QVariantMap &edit, bool showCrop, bool applyAll)
{
    Fun undo = [] { return true; };
    Fun redo = [] { return true; };
    const int newPos = edit.value("position").toInt();
    const int newIn = edit.value("crop").toInt();
    const int newDuration = edit.value("duration").toInt();
    const bool ripple = edit.value("ripple").toBool();
    const auto selection = m_model->getCurrentSelection();
    QList<int> ordered(selection.cbegin(), selection.cend());
    std::unordered_set<int> children;
    for (int id : selection) {
        if (m_model->isGroup(id)) {
            const auto leaves = m_model->m_groups->getLeaves(id);
            children.insert(leaves.begin(), leaves.end());
        } else {
            children.insert(id);
        }
    }

    auto move = [&](int offset) {
        std::sort(ordered.begin(), ordered.end(), [&](int a, int b) {
            return offset > 0 ? m_model->getItemPosition(a) > m_model->getItemPosition(b) : m_model->getItemPosition(a) < m_model->getItemPosition(b);
        });
        for (int id : std::as_const(ordered)) {
            if (m_model->isGroup(id)) {
                const auto leaves = m_model->m_groups->getLeaves(id);
                if (leaves.empty() || !m_model->requestGroupMove(*leaves.begin(), id, 0, offset, true, true, undo, redo)) {
                    return false;
                }
                continue;
            }
            const ItemInfo info = m_model->getItemInfo(id);
            if (m_model->isClip(id)) {
                if (m_model->requestClipMove(id, info.trackId, info.position + offset, true, true, true, true, undo, redo) != TimelineModel::MoveSuccess) {
                    return false;
                }
            } else if (m_model->isComposition(id) &&
                       !m_model->requestCompositionMove(id, info.trackId, m_model->m_allCompositions[id]->getForcedTrack(), info.position + offset,
                                                        true, true, undo, redo)) {
                return false;
            }
        }
        return true;
    };
    const int delta = newPos - m_firstItemInfo.position;
    const int extendLeft = showCrop ? m_firstItemInfo.cropStart - newIn : 0;
    const int preMove = delta < 0 ? delta : (delta == 0 ? qMax(0, extendLeft) : 0);
    auto resize = [&](bool right) {
        for (int id : children) {
            const ItemInfo info = m_model->getItemInfo(id);
            int duration = right ? newDuration : info.playTime + info.cropStart - newIn;
            if (duration == info.playTime) {
                continue;
            }
            const bool success = ripple && (right || !preMove) && m_model->isClip(id)
                ? m_model->requestItemRippleResize(m_model, id, duration, right, true, !WunjoSettings::lockedGuides(), undo, redo)
                : m_model->requestItemResize(id, duration, right, true, undo, redo);
            if (!success) {
                return false;
            }
        }
        return true;
    };
    // Moving left creates space for the leading edge. Moving right needs the final size first.
    if ((preMove && !move(preMove)) || (extendLeft && !resize(false)) || (applyAll && !resize(true)) || (!preMove && delta && !move(delta))) {
        undo();
        return;
    }
    pCore->pushUndo(undo, redo, i18n("Edit item"));
}
