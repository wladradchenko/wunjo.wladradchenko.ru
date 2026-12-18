// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#include "stackitem.hpp"
#include "core.h"
#include "utils/numberexpression.hpp"
#include "wunjosettings.h"
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickRenderControl>
#include <QQuickWindow>
#include <QRegularExpression>
#include <utility>

StackItem::StackItem(QObject *parent)
    : QObject(parent)
{
}

StackItem::~StackItem()
{
    releaseItem();
}

void StackItem::releaseItem()
{
    // Destroy bindings before their child controllers and model adapters.
    delete std::exchange(m_item, nullptr);
}

void StackItem::load(const QString &name, QVariantMap initial)
{
    Q_ASSERT(!m_item);
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), name);
    initial.insert(QStringLiteral("host"), QVariant::fromValue(this));
    auto *object = component.createWithInitialProperties(initial);
    m_item = qobject_cast<QQuickItem *>(object);
    if (!m_item) {
        qWarning().noquote() << name << component.errorString();
        delete object;
        return;
    }
    m_item->setParent(this);
}

QWindow *StackItem::ownerWindow() const
{
    auto *window = m_item ? m_item->window() : nullptr;
    if (window) {
        if (auto *owner = QQuickRenderControl::renderWindowFor(window)) {
            return owner;
        }
    }
    return window;
}

QVariantMap StackItem::formRow(const QString &label)
{
    // Effect XML uses emphasis tags. StackForm measures and renders the same plain text.
    static const QRegularExpression emphasis(QStringLiteral("</?(?:b|u|i|em|strong)>"), QRegularExpression::CaseInsensitiveOption);
    QString caption = label;
    if (caption.contains(QLatin1Char('<'))) caption.remove(emphasis);
    return {{"controller", QVariant::fromValue(this)}, {"label", caption}};
}

void StackItem::setVisible(bool visible)
{
    if (m_shown != visible) {
        m_shown = visible;
        Q_EMIT shownChanged();
    }
}

bool StackItem::isEnabled() const
{
    return m_item && m_item->isEnabled();
}

void StackItem::setEnabled(bool enabled)
{
    if (m_item) {
        m_item->setEnabled(enabled);
    }
}

void StackItem::setToolTip(const QString &hint)
{
    if (m_hint != hint) {
        m_hint = hint;
        Q_EMIT hintChanged();
    }
}

void StackItem::setField(const char *name, const QVariant &value)
{
    if (m_item) {
        m_item->setProperty(name, value);
    }
}

QVariant StackItem::field(const char *name) const
{
    return m_item ? m_item->property(name) : QVariant();
}

double StackItem::evaluateNumber(const QString &text, double fallback) const
{
    QValidator::State state;
    const double result = NumberExpression::evaluate(text, state);
    return state == QValidator::Acceptable && qIsFinite(result) ? result : fallback;
}

int StackItem::dragMode() const
{
    return WunjoSettings::dragvalue_mode();
}

void StackItem::setDragMode(int mode)
{
    WunjoSettings::setDragvalue_mode(mode);
}

bool StackItem::directUpdate() const
{
    return WunjoSettings::dragvalue_directupdate();
}

void StackItem::setDirectUpdate(bool enabled)
{
    WunjoSettings::setDragvalue_directupdate(enabled);
}

bool StackItem::frameDisplay() const
{
    return WunjoSettings::frametimecode();
}

QString StackItem::formatFrame(int frame, int offset) const
{
    return frameDisplay() ? QString::number(frame) : pCore->timecode().getTimecodeFromFrames(frame + offset);
}

int StackItem::parseFrame(const QString &text, int offset) const
{
    return frameDisplay() ? text.toInt() : pCore->timecode().getFrameCount(text) - offset;
}
