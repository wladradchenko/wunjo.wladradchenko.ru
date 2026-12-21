/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "splash.hpp"
#include "core.h"
#include "doc/projectcover.h"
#include "plugins/pluginmanager.h"
#include "plugins/plugincatalog.h"
#include "wizard.h"
#include "wunjosettings.h"
#include "theme.h"
#include "project/projectmanager.h"
#include <QDebug>
#include <QFileInfo>
#include <QQuickImageProvider>

#include <KColorSchemeManager>
#include <KLocalizedQmlContext>
#include <KLocalizedString>
#include <QDir>
#include <QSettings>
#include <QUrl>

namespace {
class ProjectCoverProvider final : public QQuickImageProvider
{
public:
    explicit ProjectCoverProvider(const QStringList &paths)
        : QQuickImageProvider(QQuickImageProvider::Image)
        , m_paths(paths)
    {
    }

    QImage requestImage(const QString &id, QSize *size, const QSize &) override
    {
        bool ok = false;
        const int index = id.toInt(&ok);
        QImage image;
        if (ok && index >= 0 && index < m_paths.size()) {
            image = ProjectCover::read(m_paths.at(index));
        }
        if (image.isNull()) {
            // Leave the standard welcome artwork underneath visible for older projects.
            image = QImage(1, 1, QImage::Format_ARGB32);
            image.fill(Qt::transparent);
        }
        if (size) {
            *size = image.size();
        }
        return image;
    }

private:
    const QStringList m_paths;
};

// The welcome screen runs before MLT is initialized. Read the saved profile
// fields without constructing the profile repository or changing its defaults.
QVariantMap profileDetails(const QString &id)
{
    const QString path = QDir(WunjoSettings::mltpath()).filePath(id);
    if (id.isEmpty() || !QFileInfo(path).isFile()) {
        return {};
    }
    QSettings profile(path, QSettings::IniFormat);
    QStringList fields;
    for (const char *key : {"width", "height", "colorspace", "sample_aspect_num", "sample_aspect_den", "display_aspect_num", "display_aspect_den"}) {
        fields << profile.value(QString::fromLatin1(key)).toString();
    }
    const int denominator = profile.value(QStringLiteral("frame_rate_den")).toInt();
    QString fps = profile.value(QStringLiteral("frame_rate_num")).toString();
    if (denominator > 1) {
        fps += QLatin1Char('/') + QString::number(denominator);
    }
    return {{QStringLiteral("resolution"), fields.join(QLatin1Char('x'))}, {QStringLiteral("fps"), fps},
            {QStringLiteral("interlaced"), !profile.value(QStringLiteral("progressive"), true).toBool()},
            {QStringLiteral("description"), profile.value(QStringLiteral("description"), id).toString()}};
}
}

Splash::Splash(const QString version, const QStringList urls, const QStringList profileIds, const QStringList profileNames, bool showWelcome, bool firstRun,
               bool showCrashRecovery, bool wasUpgraded, QObject *parent)
    : QObject(parent)
    , m_showWelcome(showWelcome)
    , m_hasCrashRecovery(showCrashRecovery)
    , m_wasUpgraded(wasUpgraded)
{
    m_engine = new QQmlApplicationEngine(this);
    KLocalization::setupLocalizedContext(m_engine);
    qDebug() << ":::::::::: CREATING SPLASH SCREEN";
    QLocale locale;

    QStringList fileNames;
    QStringList fileDates;
    for (auto &s : urls) {
        QFileInfo info(s);
        fileNames.append(info.fileName());
        fileDates.append(locale.toString(info.lastModified(), "dd/MM/yy HH:mm"));
    }
    if (firstRun) {
        switchPalette(true);
    } else {
        KColorSchemeManager::instance();
    }

    if (showWelcome) {
        m_engine->addImageProvider(QStringLiteral("projectcover"), new ProjectCoverProvider(urls));
        QVariantMap covers;
        for (int i = 0; i < urls.size(); ++i) {
            covers.insert(urls.at(i), QStringLiteral("image://projectcover/%1").arg(i));
        }
        QVariantMap recentDetails;
        for (const auto &id : profileIds) {
            recentDetails.insert(id, profileDetails(id));
        }
        const bool isPalFps = ProjectManager::getDefaultProjectFormat().endsWith(QLatin1String("_25"));
        m_engine->setInitialProperties({{"version", version},
                                        {"backend", QVariant::fromValue(this)},
                                        {"theme", QVariant::fromValue(WunjoTheme::instance())},
                                        {"hardware", Wizard::hardware()},
                                        {"savedProfile", profileDetails(WunjoSettings::default_profile())},
                                        {"profileDetails", recentDetails},
                                        {"videoTracks", WunjoSettings::videotracks()},
                                        {"audioTracks", WunjoSettings::audiotracks()},
                                        {"fileNames", fileNames},
                                        {"fileDates", fileDates},
                                        {"projectCovers", covers},
                                        {"urls", urls},
                                        {"profileIds", profileIds},
                                        {"profileNames", profileNames},
                                        {"palFps", isPalFps},
                                        {"firstRun", firstRun},
                                        {"crashRecovery", m_hasCrashRecovery},
                                        {"wasUpgraded", m_wasUpgraded}});
    } else {
        m_engine->setInitialProperties({{"version", version}, {"crashRecovery", m_hasCrashRecovery}, {"wasUpgraded", m_wasUpgraded}});
    }
    m_engine->load(showWelcome ? QUrl(QStringLiteral("qrc:/qt/qml/online/wunjo/make/Splash.qml"))
                               : QUrl(QStringLiteral("qrc:/qt/qml/online/wunjo/make/Simplesplash.qml")));
    m_rootObject = m_engine->rootObjects().at(0);
    if (showWelcome) {
        auto &catalog = PluginCatalog::instance();
        updatePlugins();
        connect(&PluginManager::instance(), &PluginManager::pluginsChanged, this, &Splash::updatePlugins);
        connect(&catalog, &PluginCatalog::changed, this, &Splash::updateCatalog);
        connect(&catalog, &PluginCatalog::refreshed, this, [this](bool success) {
            m_rootObject->setProperty("catalogFailed", !success);
            m_rootObject->setProperty("catalogLoading", false);
        });
        connect(m_rootObject, SIGNAL(openTool(QString,QString,QString)), this, SIGNAL(openTool(QString,QString,QString)));
        connect(m_rootObject, SIGNAL(openTool(QString,QString,QString)), this, SIGNAL(releaseLock()));
        connect(m_rootObject, SIGNAL(openBlank()), this, SIGNAL(openBlank()));
        connect(m_rootObject, SIGNAL(openOtherFile()), this, SIGNAL(openOtherFile()));
        connect(m_rootObject, SIGNAL(closeApp()), this, SIGNAL(closeApp()));
        connect(m_rootObject, SIGNAL(openFile(QString)), this, SIGNAL(openFile(QString)));
        connect(m_rootObject, SIGNAL(openLink(QString)), this, SIGNAL(openLink(QString)));
        connect(m_rootObject, SIGNAL(openTemplate(QString)), this, SIGNAL(openTemplate(QString)));
        connect(m_rootObject, SIGNAL(showWelcome(bool)), this, SLOT(updateWelcomeDisplay(bool)));
        connect(m_rootObject, SIGNAL(switchPalette(bool)), this, SLOT(switchPalette(bool)));
        connect(m_rootObject, SIGNAL(clearHistory()), this, SLOT(clearHistory()));
        connect(m_rootObject, SIGNAL(clearProfiles()), this, SLOT(clearProfiles()));
        connect(m_rootObject, SIGNAL(forgetFile(QString)), this, SLOT(forgetFile(QString)));
        connect(m_rootObject, SIGNAL(forgetProfile(QString)), this, SLOT(forgetProfile(QString)));

        // All signals should also trigger a release lock
        connect(m_rootObject, SIGNAL(resetConfig()), this, SIGNAL(resetConfig()));
        connect(m_rootObject, SIGNAL(openBlank()), this, SIGNAL(releaseLock()));
        connect(m_rootObject, SIGNAL(openOtherFile()), this, SIGNAL(releaseLock()));
        connect(m_rootObject, SIGNAL(openFile(QString)), this, SIGNAL(releaseLock()));
        connect(m_rootObject, SIGNAL(openTemplate(QString)), this, SIGNAL(releaseLock()));
        connect(m_rootObject, SIGNAL(firstStart(QString, QString, bool, int, int)), this, SIGNAL(firstStart(QString, QString, bool, int, int)));
    } else {
        if (m_hasCrashRecovery || m_wasUpgraded) {
            connect(m_rootObject, SIGNAL(resetConfig()), this, SIGNAL(resetConfig()));
            connect(m_rootObject, SIGNAL(openLink(QString)), this, SIGNAL(openLink(QString)));
            connect(m_rootObject, SIGNAL(openBlank()), this, SIGNAL(openBlank()));
            connect(m_rootObject, SIGNAL(openBlank()), this, SIGNAL(releaseLock()));
        }
    }
    if (m_wasUpgraded) {
        const QStringList currentVersion = version.split(QLatin1Char('.'));
        if (currentVersion.length() == 3) {
            // Store latest version
            WunjoSettings::setLastSeenVersionMajor(currentVersion.at(0).toInt());
            WunjoSettings::setLastSeenVersionMinor(currentVersion.at(1).toInt());
            WunjoSettings::setLastSeenVersionMicro(currentVersion.at(2).toInt());
        }
    }
    qApp->processEvents(QEventLoop::AllEvents);
}

void Splash::inspectArchive(const QUrl &url)
{
    QString error;
    m_import = PluginManager::instance().inspectArchive(url, &error);
    Q_EMIT importChanged();
    Q_EMIT importMessage(error, !error.isEmpty());
}

void Splash::discardImport()
{
    m_import = {};
    Q_EMIT importChanged();
}

void Splash::importPlugin()
{
    if (!m_import.valid()) {
        return;
    }
    const auto candidate = std::exchange(m_import, {});
    Q_EMIT importChanged();
    QString error;
    if (!PluginManager::instance().install(candidate, &error)) {
        Q_EMIT importMessage(i18n("Import failed: %1", error), true);
        return;
    }
    Q_EMIT importMessage(i18n("%1 added.", candidate.manifest.name()), false);
}

void Splash::updatePlugins()
{
    m_installedIds.clear();
    QVariantList installed;
    QVariantList generators;
    for (const auto &plugin : PluginManager::instance().installedPlugins()) {
        m_installedIds.insert(plugin.id());
        const bool missing = (plugin.hasDependencies() && PluginManager::venvPython(plugin.venvName()).isEmpty())
            || (!plugin.models().isEmpty() && !PluginManager::instance().runBlocker(plugin.id()).isEmpty());
        const QString status = missing ? i18n("Setup on first use") : i18n("Added");
        installed.append(QVariantMap{{QStringLiteral("name"), plugin.name()}, {QStringLiteral("group"), i18n("%1, %2", plugin.version(), status)},
                                     {QStringLiteral("missing"), missing},
                                     {QStringLiteral("installed"), true}});
        // Individual generator forms are still searchable by their manifest title.
        if (!plugin.isAgent()) {
            const auto cards = plugin.generators();
            for (const auto &card : cards) {
                generators.append(QVariantMap{{QStringLiteral("plugin"), plugin.id()}, {QStringLiteral("generator"), card.id},
                                              {QStringLiteral("name"), i18n(card.title.toUtf8().constData())}, {QStringLiteral("group"), plugin.name()}});
            }
        }
    }
    m_rootObject->setProperty("installed", installed);
    m_rootObject->setProperty("tools", generators);
    updateCatalog();
}

void Splash::updateCatalog()
{
    QVariantList rows;
    const QString os = PluginManifest::currentOs();
    QSet<QString> seen = m_installedIds;
    const auto entries = PluginCatalog::instance().entries();
    for (const auto &entry : entries) {
        if (seen.contains(entry.id) || (!entry.os.isEmpty() && !entry.os.contains(os)) || !entry.fitsThisApp()) {
            continue;
        }
        const QUrl link = QUrl(PluginCatalog::siteUrl()).resolved(QUrl(entry.url));
        if (!link.isValid() || link.host().isEmpty() || (link.scheme() != QLatin1String("https") && link.scheme() != QLatin1String("http"))) {
            continue;
        }
        seen.insert(entry.id);
        rows.append(QVariantMap{{QStringLiteral("name"), entry.name}, {QStringLiteral("group"), entry.description},
                                {QStringLiteral("targets"), entry.topics}, {QStringLiteral("url"), link.toString()}});
    }
    m_rootObject->setProperty("available", rows);
}

void Splash::refreshCatalog()
{
    m_rootObject->setProperty("catalogFailed", false);
    m_rootObject->setProperty("catalogLoading", true);
    PluginCatalog::instance().refresh();
}

QVariantMap Splash::checkHardware(bool decoding)
{
    return Wizard::checkHardware(decoding);
}

QString Splash::setDecoding(bool enabled, const QStringList &selected)
{
    return Wizard::setDecoding(enabled, selected);
}

bool Splash::welcomeDisplayed() const
{
    return m_showWelcome;
}

bool Splash::hasCrashRecovery() const
{
    return m_hasCrashRecovery;
}

bool Splash::hasEventLoop() const
{
    return m_hasCrashRecovery || m_showWelcome || (!m_showWelcome && m_wasUpgraded);
}

bool Splash::wasUpgraded() const
{
    return m_wasUpgraded;
}

void Splash::updateWelcomeDisplay(bool show)
{
    WunjoSettings::setShowWelcome(show);
}

void Splash::fadeOutAndDelete()
{
    QMetaObject::invokeMethod(m_rootObject, "close");
    // Plan deletion
    QTimer::singleShot(100, this, &Splash::deleteLater);
}

void Splash::fadeOut()
{
    QMetaObject::invokeMethod(m_rootObject, "fade");
}

void Splash::setReady()
{
    QMetaObject::invokeMethod(m_rootObject, "enableActions");
}

void Splash::switchPalette(bool dark)
{
    // Honor the requested palette: dark = "Wunjo", light = "WunjoLight".
    // WunjoTheme persists the choice and updates the palette and accent.
    WunjoTheme::instance()->setDark(dark);
}

void Splash::showProgressMessage(const QString &message, int)
{
    QMetaObject::invokeMethod(m_rootObject, "displayProgress", Qt::DirectConnection, Q_ARG(QVariant, message));
    qApp->processEvents();
}

void Splash::clearHistory()
{
    KConfigGroup history(KSharedConfig::openConfig(), "Recent Files");
    history.deleteGroup();
}

void Splash::forgetFile(const QString &path)
{
    KConfigGroup history(KSharedConfig::openConfig(), "Recent Files");
    auto entries = history.entryMap();
    QString entryName;
    for (auto i = entries.cbegin(), end = entries.cend(); i != end; ++i) {
        if (i.value() == path) {
            entryName = i.key();
            break;
        }
    }
    if (!entryName.isEmpty()) {
        history.deleteEntry(entryName);
        entryName.replace(QStringLiteral("File"), QStringLiteral("Name"));
        history.deleteEntry(entryName);
    }
}

void Splash::forgetProfile(const QString &path)
{
    KConfigGroup history(KSharedConfig::openConfig(), "Recent Profiles");
    QStringList profileIds = history.readEntry("recentProfiles").split(QLatin1Char(','));
    QStringList profileNames = history.readEntry("recentProfileNames").split(QLatin1Char(','));
    int ix = profileIds.indexOf(path);
    if (ix > -1) {
        profileIds.removeAt(ix);
        if (profileNames.size() > ix) {
            profileNames.removeAt(ix);
        }
        history.writeEntry("recentProfiles", profileIds);
        history.writeEntry("recentProfileNames", profileNames);
    }
}

void Splash::clearProfiles()
{
    KConfigGroup history(KSharedConfig::openConfig(), "Recent Profiles");
    history.deleteGroup();
}
