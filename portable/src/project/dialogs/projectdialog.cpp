// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "projectdialog.h"

#include <QEventLoop>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QScreen>
#include <memory>

QWindow *ProjectDialog::persistentOwner(QWindow *owner)
{
    // A command can run while focus still belongs to a closing submenu.
    // Its popup window is destroyed independently of the document.
    while (owner && owner->type() == Qt::Popup) {
        owner = owner->transientParent();
    }
    return owner;
}

std::unique_ptr<QWindow> ProjectDialog::createWindow(QQmlEngine *engine, QWindow *owner, const QString &type, QObject *backend)
{
    owner = persistentOwner(owner);
    QQmlComponent component(engine);
    component.loadFromModule(QStringLiteral("online.wunjo.make"), type);
    std::unique_ptr<QObject> object(component.createWithInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(backend)}}));
    auto *window = qobject_cast<QQuickWindow *>(object.get());
    if (!window) {
        qWarning().noquote() << component.errorString();
        return {};
    }
    if (owner) {
        window->setTransientParent(owner);
        window->setScreen(owner->screen());
        const QRect available = owner->screen()->availableGeometry();
        const QPoint center = owner->isVisible() ? owner->geometry().center() : available.center();
        const int left = qBound(available.left(), center.x() - window->width() / 2, qMax(available.left(), available.right() - window->width() + 1));
        const int top = qBound(available.top(), center.y() - window->height() / 2, qMax(available.top(), available.bottom() - window->height() + 1));
        window->setPosition(left, top);
        QObject::connect(owner, &QObject::destroyed, window, &QWindow::close);
    }
    object.release();
    return std::unique_ptr<QWindow>(window);
}

void ProjectDialog::open(QQmlEngine *engine, QWindow *owner, QObject *project, const QString &type,
          std::unique_ptr<QObject> backend, std::function<void()> closed, Qt::WindowModality modality)
{
    auto window = createWindow(engine, owner, type, backend.get());
    if (!window) {
        if (closed) {
            closed();
        }
        return;
    }
    window->setModality(modality);
    window->QObject::setParent(project ? project : window->transientParent());
    backend.release()->setParent(window.get());
    auto *view = window.release();
    QObject::connect(view, &QWindow::visibleChanged, view, [view, closed = std::move(closed)](bool visible) {
        if (!visible) {
            view->deleteLater();
            if (closed) {
                closed();
            }
        }
    });
    view->show();
    view->requestActivate();
}

void ProjectDialog::exec(QQmlEngine *engine, QWindow *owner, const QString &type, QObject *backend)
{
    const auto view = createWindow(engine, owner, type, backend);
    exec(view.get());
}

void ProjectDialog::exec(QWindow *window)
{
    if (!window) {
        return;
    }
    QEventLoop loop;
    QObject::connect(window, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    window->show();
    window->requestActivate();
    if (window->isVisible()) {
        loop.exec();
    }
}
