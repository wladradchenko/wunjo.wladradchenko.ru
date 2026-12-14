/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "abstractpythoninterface.h"

#include <QMutex>
#include <optional>

class SamInterface : public AbstractPythonInterface
{
    Q_OBJECT
public:
    SamInterface(QObject *parent = nullptr);
    const QString modelFolder(bool mainFolder = true);
    const QStringList getInstalledModels();
    const QString getVenvPath() override;
    static QMap<QString, QString> modelCatalog();
    static const QString configForModel();
    void setPythonConfiguration(bool useSystem, const QString &path);
    AbstractPythonInterface::PythonExec venvPythonExecs(bool checkPip = false) override;
    bool useSystemPython() override;
    bool installRequirements(QString reqFile) override;
    QString featureName() override;

private:
    struct PythonConfiguration {
        bool useSystem;
        QString path;
    };
    PythonConfiguration pythonConfiguration() const;
    mutable QMutex m_pythonMutex;
    std::optional<PythonConfiguration> m_python;
};
