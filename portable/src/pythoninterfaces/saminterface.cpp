/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "saminterface.h"
#include "wunjosettings.h"

#include <KConfig>
#include <KConfigGroup>
#include <KLocalizedString>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QStandardPaths>

SamInterface::SamInterface(QObject *parent)
    : AbstractPythonInterface(parent)
{
    QString scriptPath = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("scripts/automask/requirements-sam.txt"));
    if (!scriptPath.isEmpty()) {
        m_dependencies.insert(scriptPath, QString());
        // The torch this driver can actually run. Segmentation on the processor
        // is the difference between a wait and an afternoon, and picking the
        // wrong wheel fails silently — see cudaRequirementsFor.
        const QString cuda = cudaRequirementsFor(scriptPath);
        if (!cuda.isEmpty()) {
            m_dependencies.insert(cuda, QString());
        }
    }
    addScript(QStringLiteral("automask/sam-objectmask.py"));
}

const QString SamInterface::modelFolder(bool)
{
    // Object Detection is a plugin in everything but the manifest, so its
    // weights live where a plugin's do — plugins/<id>/models — instead of a
    // "sam2models" folder of its own beside them. Its environment already
    // follows the same rule: venv-sam is venv-<id>.
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/plugins/sam/models");
    QDir().mkpath(dir);
    // Weights fetched by an earlier version sit in the old folder; move them
    // over instead of asking for the same gigabytes again.
    const QString legacy = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/sam2models");
    QDir legacyDir(legacy);
    if (legacyDir.exists()) {
        const QStringList models = legacyDir.entryList({QStringLiteral("*.pt")}, QDir::Files);
        for (const QString &model : models) {
            QFile::rename(legacyDir.absoluteFilePath(model), dir + QLatin1Char('/') + model);
        }
        // only when nothing of ours is left behind — never take a folder with it
        legacyDir.rmdir(legacy);
    }
    return dir;
}

const QStringList SamInterface::getInstalledModels()
{
    QString modelDirectory = modelFolder();
    if (modelDirectory.isEmpty()) {
        return {};
    }
    QDir modelsFolder(modelDirectory);
    QStringList installedModels;
    QStringList files = modelsFolder.entryList({QStringLiteral("*.pt")}, QDir::Files);
    for (const auto &f : files) {
        installedModels << modelsFolder.absoluteFilePath(f);
    }
    return installedModels;
}

QString SamInterface::featureName()
{
    return i18n("Object Segmentation (SAM2)");
}

const QString SamInterface::getVenvPath()
{
    return QStringLiteral("venv-sam");
}

QMap<QString, QString> SamInterface::modelCatalog()
{
    KConfig config(QStringLiteral("sammodelsinfo.rc"), KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    return KConfigGroup(&config, QStringLiteral("models")).entryMap();
}

const QString SamInterface::configForModel()
{
    const auto catalog = modelCatalog();
    const QString selected = QFileInfo(WunjoSettings::samModelFile()).completeBaseName();
    for (auto model = catalog.cbegin(); model != catalog.cend(); ++model) {
        if (QFileInfo(model.value()).completeBaseName() == selected) {
            return model.key();
        }
    }
    return {};
}

void SamInterface::setPythonConfiguration(bool useSystem, const QString &path)
{
    QMutexLocker lock(&m_pythonMutex);
    m_python = PythonConfiguration{useSystem, path};
}

SamInterface::PythonConfiguration SamInterface::pythonConfiguration() const
{
    QMutexLocker lock(&m_pythonMutex);
    if (m_python) {
        return *m_python;
    }
    return {WunjoSettings::sam_system_python(), WunjoSettings::sam_system_python_path()};
}

AbstractPythonInterface::PythonExec SamInterface::venvPythonExecs(bool checkPip)
{
    const auto settings = pythonConfiguration();
    if (!settings.useSystem) {
        return AbstractPythonInterface::venvPythonExecs(checkPip);
    }
#ifdef Q_OS_WIN
    const QString pythonName = QStringLiteral("python");
    const QString pipName = QStringLiteral("pip");
#else
    const QString pythonName = QStringLiteral("python3");
    const QString pipName = QStringLiteral("pip3");
#endif
    const QFileInfo executable(settings.path.isEmpty() ? QStandardPaths::findExecutable(pythonName) : settings.path);
    if (!executable.isFile() || !executable.isExecutable()) {
        return {};
    }
    return {executable.absoluteFilePath(), checkPip ? QStandardPaths::findExecutable(pipName, {executable.absolutePath()}) : QString()};
}

bool SamInterface::useSystemPython()
{
    return pythonConfiguration().useSystem;
}

bool SamInterface::installRequirements(QString reqFile)
{
    QString scriptPath = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("scripts/automask/%1").arg(reqFile));
    if (!scriptPath.isEmpty()) {
        return AbstractPythonInterface::installRequirements(scriptPath);
    }
    return false;
}
