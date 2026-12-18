/*
    SPDX-FileCopyrightText: 2016 Nicolas Carion
    SPDX-FileCopyrightText: 2025 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "valueparamwidget.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "assets/screencolorsampler.hpp"
#include "assets/stackitem.hpp"
#include "utils/qcolorutils.h"

#include <QGuiApplication>
#include <QScreen>

using Model = AssetParameterModel;

namespace {
// Qt Quick centers the dialog on the embedded field, which can be at the screen edge.
void centerColorDialog(QWindow *owner)
{
    auto *dialog = QGuiApplication::modalWindow();
    if (!owner || !dialog || dialog == owner) {
        return;
    }
    const auto available = owner->screen()->availableGeometry();
    const QPoint center = owner->frameGeometry().center() - QPoint(dialog->width() / 2, dialog->height() / 2);
    const QPoint limit = available.bottomRight() - QPoint(dialog->width() - 1, dialog->height() - 1);
    dialog->setPosition(QPoint(qMax(available.left(), qMin(center.x(), limit.x())), qMax(available.top(), qMin(center.y(), limit.y()))));
}

double scale(double factor)
{
    return qFuzzyIsNull(factor) ? 1.0 : factor;
}

// MLT stores a point as the first two components of a rectangle.
QPointF coordinates(const QVariant &value, QPointF fallback = {})
{
    const auto parts = value.toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    return parts.size() < 2 ? fallback : QPointF(parts.at(0).toDouble(), parts.at(1).toDouble());
}

QVariantMap range(double minimum, double maximum, double reset)
{
    return {{QStringLiteral("minimum"), minimum}, {QStringLiteral("maximum"), maximum}, {QStringLiteral("reset"), reset}};
}

QVariantList pointRanges(const QModelIndex &index, ParamType type, QPointF &factor)
{
    if (type == ParamType::FakePoint || type == ParamType::AnimatedFakePoint) {
        const auto info = index.data(Model::FakePointRole).value<AssetPointInfo>();
        factor = QPointF(scale(info.getFactor().x()), scale(info.getFactor().y()));
        return {range(info.getMinimum().x(), info.getMaximum().x(), info.getDefaultValue().x() * factor.x()),
                range(info.getMinimum().y(), info.getMaximum().y(), info.getDefaultValue().y() * factor.y())};
    }
    const auto minimum = coordinates(index.data(Model::MinRole));
    const auto maximum = coordinates(index.data(Model::MaxRole));
    const auto reset = coordinates(index.data(Model::DefaultRole));
    const auto raw = coordinates(index.data(Model::FactorRole));
    factor = QPointF(scale(raw.x()), scale(raw.y()));
    return {range(minimum.x() * factor.x(), maximum.x() * factor.x(), reset.x() * factor.x()),
            range(minimum.y() * factor.y(), maximum.y() * factor.y(), reset.y() * factor.y())};
}
}

ValueParamWidget::ValueParamWidget(std::shared_ptr<Model> model, const QModelIndex &index, QObject *parent, const QVariant &current)
    : AbstractParamWidget(std::move(model), index, parent)
{
    const auto type = index.data(Model::TypeRole).value<ParamType>();
    m_isPoint = type == ParamType::Point || type == ParamType::FakePoint || type == ParamType::AnimatedPoint || type == ParamType::AnimatedFakePoint;
    m_isColor = type == ParamType::Color || type == ParamType::FixedColor;
    QVariantMap fields{{QStringLiteral("label"), index.data(Qt::DisplayRole)}, {QStringLiteral("comment"), toolTip()}};
    if (m_isColor) {
        fields.insert(QStringLiteral("alpha"), index.data(Model::AlphaRole).toBool());
        fields.insert(QStringLiteral("canSample"), ScreenColorSampler::available(QGuiApplication::primaryScreen()));
        setupSampler();
    } else {
        QVariantList ranges;
        if (m_isPoint) {
            ranges = pointRanges(index, type, m_factor);
        } else {
            m_factor.setX(scale(index.data(Model::FactorRole).toDouble()));
            ranges << range(index.data(Model::MinRole).toDouble(), index.data(Model::MaxRole).toDouble(), index.data(Model::DefaultRole).toDouble() * m_factor.x());
        }
        fields.insert(QStringLiteral("ranges"), ranges);
        fields.insert(QStringLiteral("decimals"), index.data(Model::DecimalsRole).toInt());
        fields.insert(QStringLiteral("suffix"), index.data(Model::SuffixRole).toString());
        fields.insert(QStringLiteral("compact"), m_isPoint || index.data(Model::CompactRole).toBool());
        fields.insert(QStringLiteral("odd"), index.data(Model::OddRole).toBool());
    }
    load(QStringLiteral("EffectValue"), fields);
    connect(this, &StackItem::command, this, &ValueParamWidget::handleCommand);
    setValue(current.isValid() ? current : index.data(Model::ValueRole));
}

void ValueParamWidget::setupSampler()
{
    auto *sampler = new ScreenColorSampler(this);
    connect(this, &StackItem::command, sampler, [this, sampler](const QString &command, const QVariant &) {
        if (command == QLatin1String("sample")) {
            sampler->start(ownerWindow());
        }
    });
    connect(sampler, &ScreenColorSampler::activeChanged, this, [this](bool active) { setField("sampling", active); });
    connect(sampler, &ScreenColorSampler::activeChanged, this, &AbstractParamWidget::disableCurrentFilter);
    connect(sampler, &ScreenColorSampler::areaChanged, this, [this](const QRect &area) { setField("area", area); });
    connect(sampler, &ScreenColorSampler::previewChanged, this, [this](const QColor &color) { setField("preview", color); });
    connect(sampler, &ScreenColorSampler::picked, this, &ValueParamWidget::commitColor);
}

void ValueParamWidget::commitColor(const QColor &color)
{
    if (!color.isValid()) {
        setField("canSample", false);
        return;
    }
    const auto value = QColorUtils::colorToString(color, m_index.data(Model::AlphaRole).toBool());
    setValue(value);
    Q_EMIT valueChanged(m_index, value, true);
}

void ValueParamWidget::handleCommand(const QString &command, const QVariant &value)
{
    if (command == QLatin1String("centerDialog")) {
        centerColorDialog(ownerWindow());
    } else if (command == QLatin1String("color")) {
        commitColor(value.value<QColor>());
    } else if (command == QLatin1String("edit")) {
        const auto change = value.toMap();
        const double number = change.value(QStringLiteral("number")).toDouble();
        const bool undo = change.value(QStringLiteral("undo")).toBool();
        if (change.value(QStringLiteral("axis")).toInt() == 1) {
            m_point.setY(number / m_factor.y());
        } else {
            m_point.setX(number / m_factor.x());
        }
        QString text = QString::number(m_point.x(), 'g', 15);
        if (m_isPoint) {
            text += QLatin1Char(' ') + QString::number(m_point.y(), 'g', 15);
        }
        setValue(text);
        Q_EMIT valueChanged(m_index, text, undo);
    }
}

void ValueParamWidget::setValue(const QVariant &value)
{
    if (m_isColor) {
        setField("swatch", QColorUtils::stringToColor(value.toString()));
    } else if (m_isPoint) {
        m_point = coordinates(value, coordinates(m_index.data(Model::DefaultRole)));
        setField("numbers", QVariantList{m_point.x() * m_factor.x(), m_point.y() * m_factor.y()});
    } else {
        setField("numbers", QVariantList{value.toDouble() * m_factor.x()});
    }
}

void ValueParamWidget::slotRefresh()
{
    setValue(m_index.data(Model::ValueRole));
}

void ValueParamWidget::slotShowComment(bool show)
{
    setField("showComment", show);
}
