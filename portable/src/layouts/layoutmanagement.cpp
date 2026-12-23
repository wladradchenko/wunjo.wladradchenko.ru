/*
SPDX-FileCopyrightText: 2012 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-FileCopyrightText: 2020 Julius Künzel <julius.kuenzel@kde.org>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/editorcommands.h"
#include "layouts/layoutmanagement.h"
#include "dialogs/userprompt.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "wunjosettings.h"
#include "layouts/layoutmanagerdialog.h"
#include "mainwindow.h"
#include "project/dialogs/projectdialog.h"
#include "widgets/quickpanel.h"
#include <QQuickItem>
#include <QSaveFile>
#include <QDir>
#include <QStandardPaths>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>

#include <KConfigGroup>
#include <KLocalizedString>
#include <KSharedConfig>

LayoutManagement::LayoutManagement(QObject *parent)
    : QObject(parent)
{
    // Initialize layout categories in KDE action framework
    m_layoutCategory = new KActionCategory(i18n("Layouts"), pCore->commands().actionCollection());
    m_loadLayout = new KSelectAction(i18n("Load Layout"), pCore->commands().actionCollection());
    pCore->commands().actionCollection()->setShortcutsConfigurable(m_loadLayout, false);

    // Required to enable user to add the load layout action to toolbar
    m_layoutCategory->addAction(QStringLiteral("load_layouts"), m_loadLayout);
    connect(m_loadLayout, &KSelectAction::actionTriggered, this,
            static_cast<void (LayoutManagement::*)(QAction *)>(&LayoutManagement::slotLoadLayoutFromAction));

    QAction *saveLayout = new QAction(i18n("Save Layout…"), pCore->commands().actionCollection());
    m_layoutCategory->addAction(QStringLiteral("save_layout"), saveLayout);
    connect(saveLayout, &QAction::triggered, this, &LayoutManagement::slotSaveLayout);

    QAction *manageLayout = new QAction(i18n("Manage Layouts…"), pCore->commands().actionCollection());
    m_layoutCategory->addAction(QStringLiteral("manage_layout"), manageLayout);
    connect(manageLayout, &QAction::triggered, this, &LayoutManagement::slotManageLayouts);

    // Create 9 layout actions
    for (int i = 1; i < 10; i++) {
        QAction *load = new QAction(QIcon(), QString(), this);
        m_layoutActions << m_layoutCategory->addAction("load_layout" + QString::number(i), load);
    }

    m_autosaveDisplayTimer.setInterval(2000);
    m_autosaveDisplayTimer.setSingleShot(true);
    connect(&m_autosaveDisplayTimer, &QTimer::timeout, this, &LayoutManagement::savingChanged);
    connect(pCore.get(), &Core::startAutoSave, this, [this]() {
        m_autosaveDisplayTimer.start();
        Q_EMIT savingChanged();
    });

    // Load layouts and initialize UI
    initializeLayouts();

}

void LayoutManagement::setCurrentLayout(const QString &id)
{
    if (m_currentLayoutId != id) {
        m_currentLayoutId = id;
        Q_EMIT currentLayoutChanged();
    }
}

void LayoutManagement::initializeLayouts()
{
    if (m_loadLayout == nullptr) {
        return;
    }

    // Load layouts from config
    m_layoutCollection.loadLayouts();

    // The scrollable switcher follows the same order as the layout menu.
    QList<LayoutInfo> allLayouts = m_layoutCollection.getAllLayouts();
    m_shortcuts.clear();
    for (const auto &layout : std::as_const(allLayouts)) {
        m_shortcuts.append(QVariantMap{{QStringLiteral("id"), layout.internalId}, {QStringLiteral("name"), layout.displayName}});
    }
    Q_EMIT shortcutsChanged();

    // Clear and recreate the menu actions
    m_loadLayout->removeAllActions();

    // Set up actions
    for (int i = 0; i < allLayouts.count(); i++) {
        const LayoutInfo &layout = allLayouts.at(i);
        QAction *load = nullptr;

        if (i >= m_layoutActions.count()) {
            load = new QAction(QIcon(), QString(), this);
            m_layoutActions << m_layoutCategory->addAction("load_layout" + QString::number(i + 1), load);
        } else {
            load = m_layoutActions.at(i);
        }

        if (layout.internalId.isEmpty()) {
            load->setText(QString());
            load->setIcon(QIcon());
        } else {
            load->setText(i18n("Layout %1: %2", i + 1, layout.displayName));
        }

        load->setData(layout.internalId);

        if (!layout.internalId.isEmpty()) {
            load->setEnabled(true);
            m_loadLayout->addAction(load);
        } else {
            load->setEnabled(false);
        }
    }

    // Required to trigger a refresh of the container buttons
}

void LayoutManagement::slotLoadLayoutFromAction(QAction *action)
{
    if (!action) return;
    const QString layoutId = action->data().toString();
    if (layoutId.isEmpty()) return;
    slotLoadLayoutById(layoutId);
}

bool LayoutManagement::slotLoadLayoutById(const QString &layoutId)
{
    // Get the layout from our collection
    LayoutInfo layout = m_layoutCollection.getLayout(layoutId);
    if (!layout.isValid()) {
        // stale id (e.g. a deleted custom layout) — fall back to the default workspace
        layout = m_layoutCollection.getLayout(QStringLiteral("editing"));
    }
    return slotLoadLayout(layout);
}

bool LayoutManagement::slotLoadLayout(LayoutInfo layout, bool onlyIfNoPrevious)
{
    if (!layout.isValid() || (onlyIfNoPrevious && m_firstLayoutLoaded)) {
        // Layout not found or has no data
        return false;
    }

    // Parse layout data
    KDDockWidgets::LayoutSaver dockLayout(KDDockWidgets::RestoreOption_RelativeToMainWindow);
    pCore->window()->editorWindow()->setProperty("restoringLayout", true);
    Q_EMIT aboutToRestore();
    bool restore = false;
    if (pCore->isVertical() && !layout.verticalPath.isEmpty()) {
        restore = dockLayout.restoreFromFile(layout.verticalPath);
    } else if (!layout.path.isEmpty()) {
        restore = dockLayout.restoreFromFile(layout.path);
    } else {
        restore = dockLayout.restoreFromFile(layout.verticalPath);
    }
    QMetaObject::invokeMethod(pCore->window()->editorWindow(), "finishLayoutRestore");
    if (!restore) {
        pCore->displayBinMessage(i18n("The layout %1 could not be restored, should be removed and recreated.", layout.displayName), KMessageWidget::Warning);
        return false;
    }
    m_firstLayoutLoaded = true;
    setCurrentLayout(layout.internalId);
    WunjoSettings::setActiveLayout(layout.internalId);
    if (!WunjoSettings::showtitlebars()) {
        Q_EMIT pCore->hideBars(!WunjoSettings::showtitlebars());
    }
    return true;
}

void LayoutManagement::adjustLayoutToDar()
{
    if (!m_currentLayoutId.isEmpty()) {
        LayoutInfo lay = m_layoutCollection.getLayout(m_currentLayoutId);
        if (lay.isValid()) {
            if (lay.hasHorizontalData() && lay.hasVerticalData()) {
                slotLoadLayoutById(lay.internalId);
            }
        }
    }
}

bool LayoutManagement::slotLoadLayoutFromData(const QString &layoutData, bool onlyIfNoPrevious)
{
    if (layoutData.isEmpty() || (onlyIfNoPrevious && m_firstLayoutLoaded)) {
        // Layout not found or has no data
        return false;
    }

    KDDockWidgets::LayoutSaver dockLayout(KDDockWidgets::RestoreOption_RelativeToMainWindow);
    pCore->window()->editorWindow()->setProperty("restoringLayout", true);
    Q_EMIT aboutToRestore();
    bool restore = dockLayout.restoreLayout(layoutData.toUtf8());
    QMetaObject::invokeMethod(pCore->window()->editorWindow(), "finishLayoutRestore");
    if (!restore) {
        pCore->displayBinMessage(i18n("The layout from the project file could not be restored."), KMessageWidget::Warning);
        return false;
    }
    // Loaded a layout from Wunjo settings or document
    setCurrentLayout({});
    if (!WunjoSettings::showtitlebars() && m_firstLayoutLoaded) {
        Q_EMIT pCore->hideBars(!WunjoSettings::showtitlebars());
    }
    m_firstLayoutLoaded = true;
    return true;
}

void LayoutManagement::slotSaveLayout()
{
    // Get a suggested name for the layout
    QString saveName = m_layoutCollection.getTranslatedName(m_currentLayoutId);

    // Ask user for a name
    saveName = Prompt::input(pCore->window()->editorWindow(), i18nc("@title:window", "Save Layout"), i18n("Layout name:"), saveName);
    if (saveName.isEmpty()) {
        return;
    }
    if (saveName.contains(QLatin1Char('/')) || saveName.contains(QLatin1Char('\\')) || saveName == QLatin1String(".") || saveName == QLatin1String("..")) {
        Prompt::error(pCore->window()->editorWindow(), i18n("Invalid layout name: %1", saveName));
        return;
    }
    // Ensure the layout directory exists
    QDir layoutsFolder(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
    layoutsFolder.mkdir(QStringLiteral("layouts"));
    if (!layoutsFolder.cd(QStringLiteral("layouts"))) {
        return;
    }
    LayoutInfo layout(saveName, saveName);
    // Get current window state
    QString fileName = saveName;
    if (pCore->isVertical()) {
        fileName.append(QStringLiteral("_vertical"));
    }
    fileName = layoutsFolder.absoluteFilePath(fileName + QStringLiteral(".json"));
    if (QFile::exists(fileName)) {
        if (Prompt::choose(nullptr, i18n("The layout %1 already exists. Do you want to replace it?", saveName), {}, i18n("Overwrite"), i18n("Cancel")) !=
            Prompt::Primary) {
            return;
        }
    }
    KDDockWidgets::LayoutSaver dockLayout(KDDockWidgets::RestoreOption_RelativeToMainWindow);
    if (pCore->isVertical()) {
        layout.verticalPath = fileName;
    } else {
        layout.path = fileName;
    }
    const QByteArray layoutData = dockLayout.serializeLayout();
    QJsonParseError jsonError;
    QJsonDocument doc = QJsonDocument::fromJson(layoutData, &jsonError);
    QJsonArray info;
    QJsonObject wunjoData;
    wunjoData.insert(QLatin1String("displayName"), QJsonValue(saveName));
    wunjoData.insert(QLatin1String("layoutVersion"), QJsonValue(1));
    wunjoData.insert(QLatin1String("vertical"), QJsonValue(pCore->isVertical()));
    info.push_back(wunjoData);
    bool ok;
    if (doc.isObject()) {
        QJsonObject updatedObject = doc.object();
        qDebug() << ":::: JSON INSERTED INFO: " << info.toVariantList();
        updatedObject.insert(QStringLiteral("wunjoInfo"), info);
        QJsonDocument updatedDoc(updatedObject);
        QSaveFile jsonFile(fileName);
        const QByteArray data = updatedDoc.toJson();
        ok = jsonFile.open(QFile::WriteOnly) && jsonFile.write(data) == data.size() && jsonFile.commit();
    } else {
        ok = false;
        qDebug() << ":::: JSON IS NOT AN OBJECT. IS ARRAY: " << doc.isArray();
    }
    if (!ok) {
        Prompt::error(nullptr, i18n("Could not save layout to file: %1", fileName));
        return;
    }

    // Update UI if saved successfully
    setCurrentLayout(layout.internalId);
    if (m_layoutCollection.hasLayout(layout.internalId)) {
        LayoutInfo currentLayout = m_layoutCollection.getLayout(layout.internalId);
        if (pCore->isVertical()) {
            currentLayout.verticalPath = fileName;
        } else {
            currentLayout.path = fileName;
        }
        m_layoutCollection.addLayout(currentLayout);
    } else {
        m_layoutCollection.addLayout(layout);
    }
    initializeLayouts();
}

void LayoutManagement::slotManageLayouts()
{
    LayoutManagerDialog dialog(m_layoutCollection, m_currentLayoutId);
    ProjectDialog::exec(Core::sharedQmlEngine(), pCore->window()->editorWindow(), QStringLiteral("LayoutManagerWindow"), &dialog);
    initializeLayouts();
}
