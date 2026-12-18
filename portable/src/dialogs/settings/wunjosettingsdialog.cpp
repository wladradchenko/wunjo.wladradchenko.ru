// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>
#include "wunjosettingsdialog.h"

#include "appearancesettings.h"
#include "colorssettings.h"
#include "core.h"
#include "dialogs/camcorderprofiles.h"
#include "encodingprofilesettings.h"
#include "environmentsettings.h"
#include "jogsettings.h"
#include "mainwindow.h"
#include "mediasettings.h"
#include "miscsettings.h"
#include "pluginssettings.h"
#include "projectdefaultssettings.h"
#include "proxysettings.h"
#include "timelinesettings.h"
#include "toolssettings.h"
#include "transcodesettings.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <QQuickView>
#include <QScreen>
#include <type_traits>

using namespace Qt::StringLiterals;

namespace
{
const QMap<Wunjo::ConfigPage, QString> pageNames{
    {Wunjo::PageMisc, u"misc"_s}, {Wunjo::PageProjectDefaults, u"project"_s}, {Wunjo::PageTimeline, u"timeline"_s},
    {Wunjo::PageTools, u"tools"_s}, {Wunjo::PageEnv, u"environment"_s}, {Wunjo::PageColorsGuides, u"colors"_s},
    {Wunjo::PageSpeech, u"plugins"_s}, {Wunjo::PagePlayback, u"playback"_s}, {Wunjo::PageCapture, u"capture"_s},
    {Wunjo::PageJogShuttle, u"jog"_s}, {Wunjo::PageTranscode, u"transcode"_s},
};
}

WunjoSettingsDialog::WunjoSettingsDialog(QMap<QString, QString> actions, bool gpuAllowed, QObject *parent)
    : QObject(parent)
    , m_view(std::make_unique<QQuickView>(Core::sharedQmlEngine(), nullptr))
{
    auto *encoding = new EncodingProfileSettings(this);
    m_misc = new MiscSettings(this);
    m_project = new ProjectDefaultsSettings(encoding, this);
    m_proxy = new ProxySettings(encoding, this);
    m_timeline = new TimelineSettings(this);
    m_tools = new ToolsSettings(this);
    m_environment = new EnvironmentSettings(this);
    m_colors = new ColorsSettings(this);
    m_appearance = new AppearanceSettings(this);
    m_plugins = new PluginsSettings(this);
    m_media = new MediaSettings(gpuAllowed, encoding, this);
    m_jog = new JogSettings(actions, this);
    m_transcode = new TranscodeSettings(this);

    QVariantMap models;
    const auto bind = [this, &models](const QString &name, auto *model) {
        using Model = std::remove_pointer_t<decltype(model)>;
        models.insert(name, QVariant::fromValue(model));
        connect(model, &Model::changed, this, &WunjoSettingsDialog::changed);
    };
    bind(u"misc"_s, m_misc);
    bind(u"project"_s, m_project);
    bind(u"proxy"_s, m_proxy);
    bind(u"timeline"_s, m_timeline);
    bind(u"tools"_s, m_tools);
    bind(u"environment"_s, m_environment);
    bind(u"colors"_s, m_colors);
    bind(u"appearance"_s, m_appearance);
    bind(u"media"_s, m_media);
    bind(u"jog"_s, m_jog);
    bind(u"transcode"_s, m_transcode);
    models.insert(u"plugins"_s, QVariant::fromValue(m_plugins));
    models.insert(u"encoding"_s, QVariant::fromValue(encoding));
    connect(m_plugins, &PluginsSettings::settingsChanged, this, &WunjoSettingsDialog::changed);
    connect(m_timeline, &TimelineSettings::trackHeightChanged, this, &WunjoSettingsDialog::resetView);
    connect(m_environment, &EnvironmentSettings::libraryChanged, this, &WunjoSettingsDialog::updateLibraryFolder);
    connect(m_media, &MediaSettings::resetConsumer, this, &WunjoSettingsDialog::doResetConsumer);
    connect(m_proxy, &ProxySettings::camcorderEditorRequested, this, [this] {
        if (CamcorderProfiles::edit(m_view.get())) {
            m_proxy->reloadCamcorderProfiles();
        }
    });

    m_view->setTitle(i18n("Configure — Wunjo Make"));
    m_view->setResizeMode(QQuickView::SizeRootObjectToView);
    m_view->setMinimumSize(QSize(680, 460));
    const KConfigGroup group(KSharedConfig::openConfig(), "settings");
    const QSize size = group.readEntry("dialogSize", QSize(1024, 708));
    m_view->resize(size.boundedTo(m_view->screen()->availableSize() * 0.95));
    m_view->setInitialProperties({{u"controller"_s, QVariant::fromValue(this)}, {u"models"_s, models}});
    m_view->loadFromModule(u"online.wunjo.make"_s, u"SettingsWindow"_s);
    connect(m_view.get(), &QWindow::visibleChanged, this, [this](bool visible) {
        if (!visible) {
            deleteLater();
        }
    });
}

WunjoSettingsDialog::~WunjoSettingsDialog() = default;

WunjoSettingsDialog *WunjoSettingsDialog::instance()
{
    auto *window = pCore->window();
    return window ? window->findChild<WunjoSettingsDialog *>(QString(), Qt::FindDirectChildrenOnly) : nullptr;
}

void WunjoSettingsDialog::show()
{
    if (!m_view->rootObject()) {
        qWarning() << m_view->errors();
        deleteLater();
        return;
    }
    m_view->show();
    m_view->raise();
    m_view->requestActivate();
}

void WunjoSettingsDialog::showPage(Wunjo::ConfigPage page, int option)
{
    if (page == Wunjo::PageSpeech) {
        if (option == 0) {
            m_plugins->checkSpeechDependencies();
        }
        m_plugins->setActiveTab(option);
    }
    Q_EMIT navigate(pageNames.value(page, u"misc"_s), option);
}

void WunjoSettingsDialog::showPluginTab(const QString &pluginId)
{
    Q_EMIT navigate(u"plugins"_s, -1);
    m_plugins->showPluginTab(pluginId);
}

void WunjoSettingsDialog::filterPlugins(const QString &target)
{
    Q_EMIT m_plugins->filterRequested(target);
    if (target == u"video") {
        m_plugins->setActiveTab(1);
    } else if (target == u"audio") {
        m_plugins->setActiveTab(0);
    }
}

void WunjoSettingsDialog::checkProfile()
{
    m_project->reloadProfiles();
}

void WunjoSettingsDialog::updateExternalApps()
{
    m_environment->updateExternalApps();
}

void WunjoSettingsDialog::showHelp()
{
    pCore->window()->appHelpActivated();
}

bool WunjoSettingsDialog::hasChanges() const
{
    return m_misc->hasChanges() || m_project->hasChanges() || m_proxy->hasChanges() || m_timeline->hasChanges() || m_tools->hasChanges()
        || m_environment->hasChanges() || m_colors->hasChanges() || m_appearance->hasChanges() || m_plugins->hasChanges()
        || m_media->hasChanges() || m_jog->hasChanges() || m_transcode->hasChanges();
}

bool WunjoSettingsDialog::isDefault() const
{
    return m_misc->isDefault() && m_project->isDefault() && m_proxy->isDefault() && m_timeline->isDefault() && m_tools->isDefault()
        && m_environment->isDefault() && m_colors->isDefault() && m_appearance->isDefault() && m_plugins->isDefault()
        && m_media->isDefault() && m_jog->isDefault();
}

void WunjoSettingsDialog::restoreDefaults()
{
    m_misc->reset(true);
    m_project->reset(true);
    m_proxy->reset(true);
    m_timeline->reset(true);
    m_tools->reset(true);
    m_environment->restoreDefaults();
    m_colors->restoreDefaults();
    m_appearance->reset(true);
    m_plugins->resetSettings(true);
    m_media->restoreDefaults();
    m_jog->restoreDefaults();
}

QString WunjoSettingsDialog::apply(bool close, const QString &page, bool restart)
{
    if (!m_project->validProfile()) {
        showPage(Wunjo::PageProjectDefaults, -1);
        return i18n("Please select a video profile");
    }
    if (!m_transcode->apply()) {
        return i18n("Unable to save transcoding profiles.");
    }
    const bool restartNeeded = restart && m_media->restartRequired();
    m_project->apply();
    m_misc->apply();
    m_proxy->apply();
    m_timeline->apply();
    m_tools->apply();
    m_environment->apply();
    m_colors->apply();
    m_media->apply();
    m_jog->apply();
    m_plugins->applySettings();
    m_appearance->apply();
    WunjoSettings::self()->save();
    KConfigGroup group(KSharedConfig::openConfig(), "settings");
    group.writeEntry("dialogSize", m_view->size());
    Q_EMIT settingsChanged();
    Q_EMIT checkTabPosition();
    if (close) {
        pCore->window()->m_lastConfigPage = pageNames.key(page, Wunjo::NoPage);
        m_view->close();
    }
    if (restartNeeded) {
        Q_EMIT restartWunjo();
    }
    return {};
}

void WunjoSettingsDialog::cancel()
{
    m_view->close();
}
