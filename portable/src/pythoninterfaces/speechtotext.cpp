/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-FileCopyrightText: 2022 Julius Künzel <julius.kuenzel@kde.org>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "speechtotext.h"
#include "wunjosettings.h"

#include <KLocalizedString>

#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

SpeechToText::SpeechToText(SpeechToTextEngine::EngineType engineType, QObject *parent)
    : AbstractPythonInterface(parent)
    , m_engineType(engineType)
{
}

QString SpeechToText::featureName()
{
    return i18n("Speech to text");
}

QMap<QString, QString> SpeechToText::speechLanguages()
{
    return {};
}

QString SpeechToText::subtitleScript()
{
    return QString();
}

QString SpeechToText::speechScript()
{
    return QString();
}

SpeechToTextEngine::EngineType SpeechToText::engineType() const
{
    return m_engineType;
}

AbstractPythonInterface::PythonExec SpeechToText::venvPythonExecs(bool checkPip)
{
    const auto settings = pythonConfiguration();
    if (settings.useSystem) {
        // Use system python for Speech plugin
#ifdef Q_OS_WIN
        const QString pythonName = QStringLiteral("python");
        const QString pipName = QStringLiteral("pip");
#else
        const QString pythonName = QStringLiteral("python3");
        const QString pipName = QStringLiteral("pip3");
#endif
        const QString path = settings.path.isEmpty() ? QStandardPaths::findExecutable(pythonName) : settings.path;
        const QFileInfo executable(path);
        if (!executable.isFile() || !executable.isExecutable()) {
            return {};
        }
        const QStringList pythonPaths = {executable.absolutePath()};
        const QString pythonExe = executable.absoluteFilePath();
        QString pipExe;
        if (checkPip) {
            pipExe = QStandardPaths::findExecutable(pipName, pythonPaths);
        }
        return {pythonExe, pipExe};
    }
    return AbstractPythonInterface::venvPythonExecs(checkPip);
}

void SpeechToText::setPythonConfiguration(bool useSystem, const QString &path)
{
    QMutexLocker lock(&m_pythonConfigurationMutex);
    m_pythonConfiguration = PythonConfiguration{useSystem, path};
}

SpeechToText::PythonConfiguration SpeechToText::pythonConfiguration() const
{
    QMutexLocker lock(&m_pythonConfigurationMutex);
    if (m_pythonConfiguration) {
        return *m_pythonConfiguration;
    }
    return {WunjoSettings::speech_system_python(), WunjoSettings::speech_system_python_path()};
}

bool SpeechToText::useSystemPython()
{
    return pythonConfiguration().useSystem;
}
