/*
    SPDX-FileCopyrightText: 2010 Till Theato <root@ttill.de>
    SPDX-FileCopyrightText: 2024 aisuneko icecat <iceneko@protonmail.ch>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "keyframecurveeditor.h"
#include "assets/model/assetparametermodel.hpp"
#include "core.h"
#include "utils/effectgeometry.hpp"
#include "wunjosettings.h"
#include <KLocalizedString>
#include <QtMath>

using Model = AssetParameterModel;

KeyframeCurveEditor::KeyframeCurveEditor(std::shared_ptr<KeyframeModelList> model, bool relative, QObject *parent)
    : QObject(parent)
    , m_model(std::move(model))
    , m_relative(relative)
{
    connect(m_model.get(), &KeyframeModelList::modelChanged, this, &KeyframeCurveEditor::changed);
}

void KeyframeCurveEditor::addChannel(const QPersistentModelIndex &index, int component)
{
    Channel channel{index, component, -99000., 99000., 1., 0.};
    if (component < 0) {
        channel.precision = qMax(1., index.data(Model::FactorRole).toDouble());
        channel.minimum = index.data(Model::MinRole).toDouble() / channel.precision;
        channel.maximum = index.data(Model::MaxRole).toDouble() / channel.precision;
        channel.padding = (channel.maximum - channel.minimum) / 10.;
    } else if (component == 4) {
        channel.minimum = 0.;
        channel.maximum = EffectGeometry::opacityScale(m_model->getAssetId());
        channel.precision = 100. / channel.maximum;
        channel.padding = channel.maximum / 10.;
    } else {
        if (component >= 2) {
            channel.minimum = 1.;
        }
        const auto size = pCore->getCurrentFrameSize();
        channel.padding = (component % 2 ? size.height() : size.width()) / 20.;
    }
    m_channels.append(channel);
}

void KeyframeCurveEditor::select(int channel)
{
    finish(false);
    m_channel = m_channels.value(channel);
    Q_EMIT changed();
}

void KeyframeCurveEditor::setDuration(int duration)
{
    if (duration != m_duration) {
        m_duration = duration;
        Q_EMIT changed();
    }
}

int KeyframeCurveEditor::offset() const
{
    return m_relative ? 0 : pCore->getItemIn(m_model->getOwnerId());
}

double KeyframeCurveEditor::valueAt(int frame) const
{
    const auto value = m_model->getInterpolatedValue(frame, m_channel.index);
    if (m_channel.component < 0) {
        return value.toDouble();
    }
    return value.toString().split(QLatin1Char(' '), Qt::SkipEmptyParts).value(m_channel.component, QStringLiteral("1")).toDouble();
}

double KeyframeCurveEditor::normalized(double value) const
{
    return qFuzzyCompare(m_minVal, m_maxVal) ? 0.5 : 0.1 + 0.8 * (value - m_minVal) / (m_maxVal - m_minVal);
}

double KeyframeCurveEditor::valueFromCanvasPos(double y) const
{
    const auto pad = m_channel.padding;
    if (qFuzzyCompare(m_minVal, m_maxVal)) {
        return m_minVal + (2 * y - 1) * pad;
    }
    if (y < 0.1) {
        return m_minVal + (10 * y - 1) * pad;
    }
    if (y > 0.9) {
        return m_maxVal + (10 * y - 9) * pad;
    }
    return m_minVal + (y - 0.1) * (m_maxVal - m_minVal) / 0.8;
}

QVariantMap KeyframeCurveEditor::plot(int width)
{
    if (!m_channel.index.isValid() || m_duration <= 0 || width < 1 || m_model->count() == 0) {
        return {};
    }
    const int start = offset();
    const int last = qMax(1, m_duration - 1);
    const auto fps = pCore->getCurrentFps();
    QList<QPointF> points;
    points.reserve(m_model->count());
    bool first = true;
    for (int row = 0; row < m_model->count(); ++row) {
        const int frame = m_model->getPosAtIndex(row).frames(fps);
        const double value = valueAt(frame);
        points.append({double(frame - start), value});
        if (m_row < 0 && frame >= start && frame < start + m_duration) {
            m_minVal = first ? value : qMin(value, m_minVal);
            m_maxVal = first ? value : qMax(value, m_maxVal);
            first = false;
        }
    }
    for (auto &point : points) {
        point.setY(normalized(point.y()));
    }
    // Skip repeated evaluations of the same frame for short clips.
    const int steps = qMin(width, last);
    QList<QPointF> samples;
    samples.reserve(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        const int frame = qRound(double(i) * last / steps);
        samples.append({double(frame), normalized(valueAt(start + qMin(frame, m_duration - 1)))});
    }
    auto label = [this](double value) -> QString {
        value = qBound(m_channel.minimum, value, m_channel.maximum);
        if (m_channel.component == 4) {
            return QString::number(qRound(value * m_channel.precision)) + QLatin1Char('%');
        }
        return m_model->getKeyModel(m_channel.index)->realValueFromInternal(value);
    };
    return {{QStringLiteral("points"), QVariant::fromValue(points)}, {QStringLiteral("samples"), QVariant::fromValue(samples)},
            {QStringLiteral("low"), label(valueFromCanvasPos(0))}, {QStringLiteral("high"), label(valueFromCanvasPos(1))}};
}

QVariant KeyframeCurveEditor::editedValue(int frame, double y) const
{
    const double bounded = qBound(m_channel.minimum, valueFromCanvasPos(qBound(0., y, 1.)), m_channel.maximum);
    const double value = qRound64(bounded * m_channel.precision) / m_channel.precision;
    if (m_channel.component < 0) {
        return value;
    }
    auto parts = m_model->getInterpolatedValue(frame, m_channel.index).toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (parts.size() == 4 && m_channel.component == 4) {
        parts.append(QString::number(m_channel.maximum));
    }
    if (m_channel.component >= parts.size()) {
        return {};
    }
    parts[m_channel.component] = QString::number(value);
    return parts.join(QLatin1Char(' '));
}

void KeyframeCurveEditor::begin(int row)
{
    if (!m_channel.index.isValid() || row < 0 || row >= m_model->count()) {
        return;
    }
    Q_EMIT activateEffect();
    m_row = row;
    m_origin = m_current = m_model->getPosAtIndex(row).frames(pCore->getCurrentFps());
    m_originalValue = m_model->getInterpolatedValue(m_origin, m_channel.index);
    m_model->setSelectedKeyframes({row});
    m_model->setActiveKeyframe(row);
    if (WunjoSettings::keyframeseek()) {
        Q_EMIT seekToPos(m_current - offset());
    }
}

void KeyframeCurveEditor::preview(int frame, const QVariant &value)
{
    if (value.isValid() && value != m_model->getInterpolatedValue(frame, m_channel.index)) {
        QUndoCommand preview;
        m_model->updateKeyframe(GenTime(frame, pCore->getCurrentFps()), value, m_channel.component, m_channel.index, &preview);
        preview.redo();
    }
}

void KeyframeCurveEditor::drag(int frame, double y, bool lockTime)
{
    if (m_row < 0 || m_row >= m_model->count()) {
        return;
    }
    const double fps = pCore->getCurrentFps();
    const int start = offset();
    if (m_row > 0 && !lockTime) {
        const int low = qMax(start, m_model->getPosAtIndex(m_row - 1).frames(fps) + 1);
        int high = start + m_duration - 1;
        if (m_row + 1 < m_model->count()) {
            high = qMin(high, m_model->getPosAtIndex(m_row + 1).frames(fps) - 1);
        }
        if (high >= low) {
            const int next = qBound(low, frame + start, high);
            if (next != m_current && m_model->moveKeyframe(GenTime(m_current, fps), GenTime(next, fps), false)) {
                m_current = next;
                Q_EMIT seekToPos(next - start);
            }
        }
    }
    preview(m_current, editedValue(m_current, y));
}

void KeyframeCurveEditor::finish(bool commit)
{
    if (m_row < 0) {
        return;
    }
    m_row = -1;
    if (!m_model->hasKeyframe(m_current)) {
        return;
    }
    const auto value = m_model->getInterpolatedValue(m_current, m_channel.index);
    const bool moved = m_origin != m_current;
    const bool edited = value != m_originalValue;
    if (!moved && !edited) {
        return;
    }

    // Restore the preview, then record one command for both axes.
    const auto fps = pCore->getCurrentFps();
    const GenTime from(m_origin, fps), to(m_current, fps);
    if (edited) {
        preview(m_current, m_originalValue);
    }
    if (moved && !m_model->moveKeyframe(to, from, false)) {
        return;
    }
    if (commit) {
        auto command = std::make_unique<QUndoCommand>(i18n("Move Keyframe"));
        if (moved) {
            Fun undo = []() { return true; };
            Fun redo = []() { return true; };
            if (!m_model->moveKeyframeWithUndo(from, to, undo, redo)) {
                return;
            }
            new FunctionalUndoCommand(undo, redo, QString(), command.get());
        }
        if (edited) {
            m_model->updateKeyframe(to, value, m_channel.component, m_channel.index, command.get());
        }
        pCore->pushUndo(command.release());
    } else {
        Q_EMIT seekToPos(m_origin - offset());
    }
    Q_EMIT changed();
}

void KeyframeCurveEditor::toggle(int row, int frame, double y)
{
    if (!m_channel.index.isValid() || m_duration < 1) {
        return;
    }
    Q_EMIT activateEffect();
    if (row >= 0) {
        if (row > 0 && row < m_model->count()) {
            m_model->removeKeyframe(m_model->getPosAtIndex(row));
        }
        return;
    }
    const int target = offset() + qBound(0, frame, m_duration - 1);
    const GenTime pos(target, pCore->getCurrentFps());
    if (!m_model->hasKeyframe(target) && m_model->addKeyframe(pos, KeyframeType::KeyframeEnum(WunjoSettings::defaultkeyframeinterp()))) {
        const auto value = editedValue(target, y);
        if (value.isValid()) {
            m_model->updateKeyframe(pos, value, m_channel.component, m_channel.index);
        }
    }
}
