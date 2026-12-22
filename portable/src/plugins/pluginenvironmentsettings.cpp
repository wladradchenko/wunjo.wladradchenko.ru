/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#include "pluginenvironmentsettings.h"

#include "pluginmanager.h"

#include <KLocalizedString>
#include <QFileInfo>

PluginEnvironmentSettings::PluginEnvironmentSettings(std::unique_ptr<AbstractPythonInterface> pythonInterface, bool hasDependencies, QObject *parent)
    : QObject(parent)
    , m_interface(std::move(pythonInterface))
    , m_hasDependencies(hasDependencies)
    , m_path(PluginManager::venvDir(m_interface->getVenvPath()))
{
    using Interface = AbstractPythonInterface;
    m_timer.setInterval(1000);
    connect(&m_timer, &QTimer::timeout, this, &PluginEnvironmentSettings::progress);
    connect(m_interface.get(), &Interface::gotPythonSize, this, [this](const QString &size) {
        m_size = size;
        Q_EMIT changed();
    });
    connect(m_interface.get(), &Interface::installFeedback, this, [this](const QString &text) {
        appendLog(text);
        if (m_operation == Operation::Installing) {
            m_lastLine = text.simplified().section(QLatin1Char('\n'), -1);
            progress();
        }
    });
    connect(m_interface.get(), &Interface::setupError, this, [this](const QString &message) {
        appendLog(message);
        if (busy()) {
            m_canInstall = true;
            finish(m_cancelling ? i18n("Installation cancelled.") : message, !m_cancelling);
        }
    });
    connect(m_interface.get(), &Interface::dependenciesAvailable, this, [this] {
        if (m_operation == Operation::Checking) {
            m_ready = true;
            m_canInstall = false;
            m_interface->calculateVenvSize();
            finish(i18n("The Python environment is ready."));
            Q_EMIT ready();
        }
    });
    connect(m_interface.get(), &Interface::dependenciesMissing, this, [this](const QStringList &messages) {
        if (m_operation == Operation::Checking) {
            m_canInstall = true;
            QString details = messages.join(QLatin1Char('\n'));
            details.remove(QStringLiteral("<application>")).remove(QStringLiteral("</application>"));
            appendLog(details);
            finish(i18n("Missing Python packages: %1", m_interface->missingDependencies().join(QStringLiteral(", "))), true);
        }
    });
    connect(m_interface.get(), &Interface::checkVersionsResult, this, [this](const QStringList &versions) {
        if (!versions.isEmpty()) {
            appendLog(versions.join(QLatin1Char('\n')).remove(QStringLiteral("<b>")).remove(QStringLiteral("</b>")));
        }
    });
    connect(m_interface.get(), &Interface::proposeUpdate, this, [this](const QString &message) {
        m_canUpdate = true;
        m_message = message;
        Q_EMIT changed();
    });
    connect(m_interface.get(), &Interface::scriptFinished, this, [this] {
        if (m_operation == Operation::Installing) {
            finish({});
            check();
        }
    });
    connect(&m_check, &QFutureWatcher<bool>::finished, this, [this] {
        if (m_operation == Operation::Checking) {
            m_canInstall = true;
            finish(i18n("The Python environment could not be checked. Reinstall the plugin environment and try again."), true);
        }
    });
    connect(&m_setup, &QFutureWatcher<bool>::finished, this, [this] {
        if (m_operation == Operation::Installing && !m_setup.result()) {
            m_canInstall = true;
            finish(m_cancelling ? i18n("Installation cancelled.") : i18n("Could not set up the Python environment."), !m_cancelling);
        }
    });
}

PluginEnvironmentSettings::~PluginEnvironmentSettings()
{
    m_interface->stopJobs();
}

void PluginEnvironmentSettings::activate()
{
    if (m_activated) {
        return;
    }
    m_activated = true;
    if (hasEnvironment() && m_hasDependencies) {
        check();
    }
}

bool PluginEnvironmentSettings::busy() const { return m_operation != Operation::Idle; }
bool PluginEnvironmentSettings::hasEnvironment() const { return QFileInfo(m_path).isDir(); }
QString PluginEnvironmentSettings::log() const { return m_log.join(QLatin1Char('\n')); }

QVariantMap PluginEnvironmentSettings::state() const
{
    const bool installed = hasEnvironment();
    return {{QStringLiteral("required"), m_hasDependencies}, {QStringLiteral("path"), m_path}, {QStringLiteral("size"), m_size},
            {QStringLiteral("installed"), installed}, {QStringLiteral("busy"), busy()}, {QStringLiteral("ready"), m_ready},
            {QStringLiteral("canInstall"), m_hasDependencies && (!installed || m_canInstall || m_canUpdate)},
            {QStringLiteral("update"), m_canUpdate}, {QStringLiteral("canCancel"), m_operation == Operation::Installing && !m_cancelling},
            {QStringLiteral("message"), m_message}, {QStringLiteral("warning"), m_warning}};
}

void PluginEnvironmentSettings::check()
{
    if (busy() || !m_hasDependencies) {
        return;
    }
    m_ready = false;
    m_canUpdate = false;
    if (!hasEnvironment()) {
        finish(i18n("Install the plugin environment to continue."), true);
        return;
    }
    m_operation = Operation::Checking;
    m_message = i18n("Checking configuration…");
    m_warning = false;
    Q_EMIT changed();
    m_check.setFuture(m_interface->checkDependenciesConcurrently(true));
}

void PluginEnvironmentSettings::install()
{
    if (busy() || !m_hasDependencies) {
        return;
    }
    const bool update = m_canUpdate;
    beginInstall(update ? i18n("Updating Python packages…") : i18n("Installing Python packages…"));
    if (update) {
        m_interface->updateDependencies();
    } else if (m_interface->status() == AbstractPythonInterface::MissingDependencies) {
        m_interface->installMissingDependencies();
    } else {
        m_setup.setFuture(m_interface->checkVenvConcurrently(true));
    }
}

void PluginEnvironmentSettings::installRequirements(const QString &absolutePath)
{
    if (!busy() && hasEnvironment()) {
        beginInstall(i18n("Installing GPU support…"));
        if (!m_interface->installRequirements(absolutePath)) {
            finish(i18n("GPU support could not be installed."), true);
        }
    }
}

void PluginEnvironmentSettings::cancel()
{
    if (m_operation == Operation::Installing && !m_cancelling) {
        m_cancelling = true;
        m_timer.stop();
        m_message = i18n("Cancelling installation…");
        Q_EMIT changed();
        Q_EMIT m_interface->abortScript();
    }
}

void PluginEnvironmentSettings::uninstall()
{
    if (busy() || !hasEnvironment()) {
        return;
    }
    m_interface->deleteVenv();
    if (hasEnvironment()) {
        finish(i18n("The Python environment could not be removed. Check the folder permissions."), true);
        return;
    }
    m_ready = false;
    m_canInstall = true;
    m_canUpdate = false;
    m_size.clear();
    finish(i18n("The Python environment was removed."));
}

void PluginEnvironmentSettings::beginInstall(const QString &message)
{
    m_ready = false;
    m_warning = false;
    m_cancelling = false;
    m_operation = Operation::Installing;
    m_log.clear();
    m_lastLine = message;
    m_elapsed.start();
    m_timer.start();
    Q_EMIT logChanged();
    progress();
}

void PluginEnvironmentSettings::finish(const QString &message, bool warning)
{
    m_timer.stop();
    m_operation = Operation::Idle;
    m_message = message;
    m_warning = warning;
    Q_EMIT changed();
}

void PluginEnvironmentSettings::progress()
{
    const int elapsed = int(m_elapsed.elapsed() / 1000);
    const QString time = QStringLiteral("%1:%2").arg(elapsed / 60).arg(elapsed % 60, 2, 10, QLatin1Char('0'));
    m_message = i18n("[%1] %2", time, m_lastLine.left(190));
    Q_EMIT changed();
}

void PluginEnvironmentSettings::appendLog(const QString &message)
{
    if (m_log.size() == 2000) {
        m_log.removeFirst();
    }
    m_log.append(message);
    Q_EMIT logChanged();
}
