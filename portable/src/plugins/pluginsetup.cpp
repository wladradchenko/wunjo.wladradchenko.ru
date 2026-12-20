// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "pluginsetup.h"

#include "core.h"
#include "doc/wunjodoc.h"
#include "pluginmanager.h"
#include "pluginsettingstab.h"

#include <KLocalizedString>
#include <QGuiApplication>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickWindow>

namespace {
QHash<QString, QPointer<QQuickWindow>> windows;
QSet<QString> checked;
}

bool PluginSetup::pending(const QString &id)
{
    return windows.value(id);
}

bool PluginSetup::defer(const QString &id, QObject *owner, std::function<void()> resume)
{
    using namespace Qt::StringLiterals;
    auto &manager = PluginManager::instance();
    const auto plugin = manager.plugin(id);
    if (plugin.id().isEmpty() || (!plugin.hasDependencies() && plugin.models().isEmpty() && plugin.variants().isEmpty())) {
        return false;
    }
    if (auto *existing = windows.value(id).data()) {
        if (existing->isVisible()) {
            existing->showNormal();
            existing->raise();
            existing->requestActivate();
        }
        return true;
    }
    if (const auto progress = manager.installMessage(id); !progress.isEmpty()) {
        pCore->displayMessage(progress, InformationMessage);
        return true;
    }
    if (const auto blocker = plugin.appVersionBlocker(); !blocker.isEmpty()) {
        pCore->displayMessage(blocker, ErrorMessage);
        return true;
    }
    if ((!plugin.hasDependencies() || checked.contains(id)) && manager.runBlocker(id).isEmpty()
        && (plugin.variants().isEmpty() || manager.variantReady(plugin, PluginManager::selectedVariant(plugin)))) {
        return false;
    }
    static const auto invalidate = QObject::connect(&manager, &PluginManager::pluginsChanged, &manager, [] { checked.clear(); });
    Q_UNUSED(invalidate)
    auto *engine = Core::sharedQmlEngine();
    auto *tab = new PluginSettingsTab(plugin, engine);
    tab->activate();
    QQmlComponent component(engine);
    component.loadFromModule(u"online.wunjo.make"_s, u"PluginSetupWindow"_s);
    auto *object = component.createWithInitialProperties({{u"backend"_s, QVariant::fromValue(tab)}});
    auto *window = qobject_cast<QQuickWindow *>(object);
    if (!window) {
        qWarning().noquote() << component.errorString();
        delete object;
        tab->deleteLater();
        pCore->displayMessage(i18n("Could not open the plugin setup window."), ErrorMessage);
        return true;
    }
    windows.insert(id, window);
    window->QObject::setParent(engine);
    tab->setParent(window);
    auto *host = QGuiApplication::focusWindow();
    while (host && (host->flags() & Qt::WindowType_Mask) == Qt::Popup) {
        host = host->transientParent();
    }
    while (host && host->parent()) {
        host = host->parent();
    }
    window->setTransientParent(host);
    const QPointer<QObject> guard(owner);
    const QPointer<WunjoDoc> project(pCore->currentDoc());
    const auto finish = [=](bool accepted) {
        if (windows.value(id) != window) {
            return;
        }
        windows.remove(id);
        window->deleteLater();
        if (!accepted) {
            return;
        }
        const auto blocker = PluginManager::instance().runBlocker(id);
        if (!blocker.isEmpty()) {
            pCore->displayMessage(blocker, ErrorMessage);
            return;
        }
        checked.insert(id);
        if (guard && project == pCore->currentDoc()) {
            QTimer::singleShot(0, guard, [=] {
                if (project == pCore->currentDoc()) {
                    resume();
                }
            });
        } else {
            pCore->displayMessage(i18n("The plugin is ready. Select the action again."), InformationMessage);
        }
    };
    QObject::connect(window, &QWindow::visibleChanged, window, [window, finish](bool visible) {
        if (!visible) {
            finish(window->property("accepted").toBool());
        }
    });
    // Check an existing environment once per session, without flashing a
    // dialog for plugins whose dependencies are already present.
    const auto present = [=] {
        if (tab->environment()->busy() || window->isVisible() || windows.value(id) != window) {
            return;
        }
        if (window->property("ready").toBool()) {
            finish(true);
        } else {
            window->show();
        }
    };
    if (tab->environment()->busy()) {
        QObject::connect(tab->environment(), &PluginEnvironmentSettings::changed, window, present, Qt::QueuedConnection);
    } else {
        present();
    }
    return true;
}
