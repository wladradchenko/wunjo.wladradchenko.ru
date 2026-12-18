/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "pluginmanifest.h"
#include "pythoninterfaces/abstractpythoninterface.h"

/** @class PluginPythonEnv
    @brief The Python environment of one installed plugin.

    Uses the same dependency checks, size calculation and installation code as
    Speech and SAM. Each plugin installs into its own environment (`venv-<id>`).
 */
class PluginPythonEnv : public AbstractPythonInterface
{
    Q_OBJECT
public:
    explicit PluginPythonEnv(const PluginManifest &manifest, QObject *parent = nullptr);
    const QString getVenvPath() override;
    QString featureName() override;

private:
    QString m_venvPath;
    QString m_featureName;
};
