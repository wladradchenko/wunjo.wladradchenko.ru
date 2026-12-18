// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "stackdialog.hpp"
#include "core.h"
#include "effects/effectsrepository.hpp"

#include <KConfigGroup>
#include <KLocalizedString>
#include <KSharedConfig>
#include "utils/qstringutils.h"
#include <QDir>
#include <QDomDocument>
#include <QSaveFile>
#include <QStandardPaths>
#include <QEventLoop>
#include <QQmlComponent>
#include <QQuickWindow>

namespace {
QVariantMap run(QWindow *owner, const QVariantMap &properties)
{
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("StackDialog"));
    std::unique_ptr<QObject> object(component.createWithInitialProperties(properties));
    auto *window = qobject_cast<QQuickWindow *>(object.get());
    if (!window) {
        qWarning().noquote() << component.errorString();
        return {};
    }
    window->setTransientParent(owner);
    window->setModality(owner ? Qt::WindowModal : Qt::ApplicationModal);
    if (owner) {
        window->setScreen(owner->screen());
        window->setPosition(owner->geometry().center() - QPoint(window->width() / 2, window->height() / 2));
        QObject::connect(owner, &QObject::destroyed, window, &QWindow::close);
    }
    QEventLoop loop;
    QObject::connect(window, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    window->show();
    if (window->isVisible()) {
        loop.exec();
    }
    if (!window->property("submitted").toBool()) {
        return {};
    }
    return {{"name", window->property("entryName")}, {"description", window->property("entryDescription")}, {"remember", window->property("remembered")}};
}
}

std::optional<StackDialog::Entry> StackDialog::edit(QWindow *owner, Form form, const Entry &initial)
{
    const bool stack = form == Form::Stack;
    const bool preset = form == Form::Preset;
    QVariantMap settings{{"title", preset ? i18nc("@title:window", "Enter Preset Name") : stack ? i18nc("@title:window", "Save current Effect Stack")
                                                                                               : i18nc("@title:window", "Save Effect")},
                         {"nameLabel", stack ? i18n("Name for saved stack:") : preset ? i18n("Enter the name of this preset:") : i18n("Name:")},
                         {"descriptionLabel", preset ? QString() : stack ? i18n("Description:") : i18n("Comments:")},
                         {"initialName", initial.name}, {"initialDescription", initial.description}, {"action", i18n("Save")}};
    while (true) {
        const auto result = run(owner, settings);
        if (result.isEmpty()) {
            return {};
        }
        const auto name = result.value("name").toString().simplified();
        const auto description = result.value("description").toString();
        if (form != Form::Effect || !EffectsRepository::get()->exists(name)) {
            return Entry{name, description};
        }
        settings["initialName"] = name;
        settings["initialDescription"] = description;
        settings["warning"] = i18n("A profile with that name already exists");
    }
}

bool StackDialog::confirm(QWindow *owner, const QString &message, const QString &action, const QString &rememberKey)
{
    KConfigGroup config(KSharedConfig::openConfig(), QStringLiteral("Notification Messages"));
    if (!rememberKey.isEmpty() && !config.readEntry(rememberKey, true)) {
        return true;
    }
    const auto result = run(owner, {{"message", message}, {"action", action}, {"remember", !rememberKey.isEmpty()}});
    if (!rememberKey.isEmpty() && result.value("remember").toBool()) {
        config.writeEntry(rememberKey, false);
    }
    return !result.isEmpty();
}

void StackDialog::notify(QWindow *owner, const QString &message, const QString &title)
{
    run(owner, {{"title", title}, {"message", message}});
}

QString StackDialog::effectPath(QWindow *owner, const QString &name)
{
    QDir dir(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/effects/"));
    const QString filename = QStringUtils::getCleanFileName(name) + QStringLiteral(".xml");
    if (!dir.mkpath(QStringLiteral("."))) {
        notify(owner, i18n("Cannot write to file %1", dir.filePath(filename)));
        return {};
    }
    if (dir.exists(filename) && !confirm(owner, i18n("File %1 already exists.\nDo you want to overwrite it?", filename), i18n("Overwrite"))) {
        return {};
    }
    return dir.absoluteFilePath(filename);
}

bool StackDialog::saveEffect(QWindow *owner, const QString &path, const QDomDocument &doc)
{
    QSaveFile file(path);
    const auto data = doc.toByteArray();
    if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit()) {
        notify(owner, i18n("Cannot write to file %1", path));
        return false;
    }
    return true;
}
