/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#include "markerdialogbase.h"

#include "bin/model/markerlistmodel.hpp"
#include "core.h"
#include "doc/wunjodoc.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QEventLoop>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QScopedPointer>
#include <QSet>
#include <QWidget>
#include <algorithm>
#include <limits>

MarkerDialogBase::MarkerDialogBase(QWidget *parent)
    : m_parent(parent)
{
}

bool MarkerDialogBase::frameDisplay() const
{
    return WunjoSettings::frametimecode();
}

QString MarkerDialogBase::formatFrame(int frame, int offset) const
{
    if (frameDisplay()) {
        return QString::number(frame);
    }
    const int displayFrame = std::clamp<qint64>(qint64(frame) + offset, 0, std::numeric_limits<int>::max());
    return pCore->timecode().getTimecodeFromFrames(displayFrame);
}

int MarkerDialogBase::parseFrame(const QString &text, int offset) const
{
    const qint64 frame = frameDisplay() ? text.toLongLong() : qint64(pCore->timecode().getFrameCount(text)) - offset;
    return std::clamp<qint64>(frame, 0, std::numeric_limits<int>::max());
}

QVariantList MarkerDialogBase::categories(const MarkerListModel *model)
{
    QSet<int> usedCategories;
    QVariantList choices;
    if (model) {
        const auto markers = model->getAllMarkers();
        for (const auto &marker : markers) {
            usedCategories.insert(marker.markerType());
        }
        choices.append(QVariantMap{{QStringLiteral("id"), -1}, {QStringLiteral("name"), i18n("All Categories")},
                                   {QStringLiteral("color"), QColor(Qt::transparent)}});
    }
    for (auto it = pCore->markerTypes.cbegin(); it != pCore->markerTypes.cend(); ++it) {
        if (!model || usedCategories.contains(it.key())) {
            choices.append(QVariantMap{{QStringLiteral("id"), it.key()},
                                       {QStringLiteral("name"), it->displayName},
                                       {QStringLiteral("color"), it->color}});
        }
    }
    return choices;
}

void MarkerDialogBase::openWindow(const QString &name, QVariantMap properties)
{
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), name);
    properties.insert(QStringLiteral("backend"), QVariant::fromValue(this));
    QScopedPointer<QObject> object(component.createWithInitialProperties(properties));
    auto *window = qobject_cast<QQuickWindow *>(object.data());
    if (!window) {
        qWarning().noquote() << component.errorString();
        return;
    }

    auto *owner = m_parent ? m_parent->window()->windowHandle() : nullptr;
    window->setTransientParent(owner);
    window->setModality(owner ? Qt::WindowModal : Qt::ApplicationModal);
    if (owner) {
        window->setScreen(owner->screen());
        window->setPosition(owner->geometry().center() - QPoint(window->width() / 2, window->height() / 2));
        connect(owner, &QObject::destroyed, window, &QWindow::close);
    }

    if (auto *project = pCore->currentDoc()) {
        connect(project, &QObject::destroyed, window, &QWindow::close);
    }

    QEventLoop loop;
    connect(window, &QWindow::visibilityChanged, &loop, [&loop](QWindow::Visibility visibility) {
        if (visibility == QWindow::Hidden) {
            loop.quit();
        }
    });
    window->show();
    window->requestActivate();
    if (window->isVisible()) {
        loop.exec();
    }
}
