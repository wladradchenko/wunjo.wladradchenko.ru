// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "environmentsettings.h"
#include "core.h"
#include "dialogs/wizard.h"
#include "filefilter.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <QCoreApplication>
#include <QStandardPaths>
#include <QThread>

using namespace Qt::StringLiterals;

namespace
{
KConfigGroup breezeStyle()
{
    return KConfigGroup(KSharedConfig::openConfig(u"breezerc"_s, KConfig::SimpleConfig, QStandardPaths::GenericConfigLocation), "Style");
}
}

EnvironmentSettings::EnvironmentSettings(QObject *parent)
    : SettingsDraft({u"proxythreads"_s, u"nice_tasks"_s, u"maxcachesize"_s, u"showWelcome"_s, u"checkForUpdate"_s, u"usePowerManagement"_s,
                     u"ffmpegpath"_s, u"ffplaypath"_s, u"ffprobepath"_s, u"mltpath"_s, u"meltpath"_s, u"currenttmpfolder"_s,
                     u"capturetoprojectfolder"_s, u"capturefolder"_s, u"captureprojectsubfolder"_s, u"librarytodefaultfolder"_s,
                     u"libraryfolder"_s, u"videotodefaultfolder"_s, u"videofolder"_s, u"defaultimageapp"_s, u"defaultaudioapp"_s,
                     u"glaxnimatePath"_s, u"defaultvideoapp"_s, u"addedExtensions"_s}, parent)
    , m_titlebarOnly(breezeStyle().readEntry("WindowDragMode") == u"WD_NONE")
    , m_savedDrag(m_titlebarOnly)
{
    m_defaults[u"proxythreads"_s] = qBound(1, m_defaults.value(u"proxythreads"_s).toInt(), threadLimit());
    updateExtensions();
}

int EnvironmentSettings::threadLimit() const
{
    return qMax(1, QThread::idealThreadCount() - 1);
}

QString EnvironmentSettings::movieFolder() const
{
    return QStandardPaths::writableLocation(QStandardPaths::MoviesLocation);
}

QString EnvironmentSettings::libraryFolder() const
{
    return QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + u"/library"_s;
}

QString EnvironmentSettings::projectFolderLabel() const
{
    return WunjoSettings::customprojectfolder() ? i18n("Always use project folder: %1", WunjoSettings::defaultprojectfolder())
                                                : i18n("Always use active project folder");
}

bool EnvironmentSettings::showDrag() const
{
    return qEnvironmentVariable("XDG_CURRENT_DESKTOP") != u"KDE";
}

bool EnvironmentSettings::dragSupported() const
{
    const auto style = KConfigGroup(KSharedConfig::openConfig(), "KDE").readEntry("widgetStyle").toLower();
    return showDrag() && (style.isEmpty() || style == u"breeze");
}

void EnvironmentSettings::setTitlebarOnly(bool value)
{
    if (dragSupported() && value != m_titlebarOnly) {
        m_titlebarOnly = value;
        Q_EMIT changed();
    }
}

bool EnvironmentSettings::hasChanges() const
{
    return SettingsDraft::hasChanges() || m_titlebarOnly != m_savedDrag;
}

bool EnvironmentSettings::isDefault() const
{
    return SettingsDraft::isDefault() && (!dragSupported() || !m_titlebarOnly);
}

void EnvironmentSettings::restoreDefaults()
{
    setTitlebarOnly(false);
    SettingsDraft::restoreDefaults();
}

QUrl EnvironmentSettings::fileUrl(const QString &path) const
{
    return QUrl::fromLocalFile(path);
}

void EnvironmentSettings::selectPath(const QString &key, const QUrl &url)
{
    if (url.isLocalFile()) {
        setValue(key, url.toLocalFile());
    }
}

void EnvironmentSettings::updateExternalApps()
{
    for (const auto &key : {u"defaultimageapp"_s, u"defaultaudioapp"_s, u"glaxnimatePath"_s, u"defaultvideoapp"_s}) {
        reload(key);
    }
    Q_EMIT changed();
}

void EnvironmentSettings::updateExtensions()
{
    auto extensions = FileFilter::getExtensions();
    extensions.sort();
    m_extensions = extensions.join(u' ');
}

void EnvironmentSettings::apply()
{
    if (m_values.value(u"ffmpegpath"_s).toString().isEmpty()) {
        QString info, warnings, errors;
        Wizard::slotCheckPrograms(info, warnings, errors);
        for (const auto &key : {u"ffmpegpath"_s, u"ffplaypath"_s, u"ffprobepath"_s}) {
            m_values[key] = WunjoSettings::self()->findItem(key)->property();
        }
    }
    const bool library = modified(u"librarytodefaultfolder"_s) || (modified(u"libraryfolder"_s) && !m_values.value(u"librarytodefaultfolder"_s).toBool());
    const bool threads = modified(u"proxythreads"_s);
    const bool extensions = modified(u"addedExtensions"_s);
    if (m_savedDrag != m_titlebarOnly) {
        auto group = breezeStyle();
        if (m_titlebarOnly) {
            group.writeEntry("WindowDragMode", u"WD_NONE"_s);
        } else {
            group.deleteEntry("WindowDragMode");
        }
        group.sync();
        m_savedDrag = m_titlebarOnly;
        QEvent event(QEvent::ApplicationPaletteChange);
        QCoreApplication::sendEvent(QCoreApplication::instance(), &event);
    }
    SettingsDraft::apply();
    if (library) {
        Q_EMIT libraryChanged();
    }
    if (threads) {
        pCore->taskManager.updateConcurrency();
    }
    if (extensions) {
        updateExtensions();
        Q_EMIT changed();
    }
}
