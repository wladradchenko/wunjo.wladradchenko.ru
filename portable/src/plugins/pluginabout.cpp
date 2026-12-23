/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "pluginabout.h"

#include <KLocalizedString>

QList<QPair<QString, QString>> PluginAbout::usageSteps(const PluginManifest &manifest)
{
    QList<QPair<QString, QString>> steps;
    const QList<PluginEffect> effects = manifest.effects();
    const QStringList targets = manifest.targets();

    if (targets.contains(QLatin1String("agent"))) {
        steps.append({i18n("Ask in the Chat panel"),
                      i18n("Say what you want done. The assistant works in the editor and mirrors what it does back into the chat.")});
    }
    if (targets.contains(QLatin1String("face"))) {
        steps.append({i18n("Pick a face in the Project Monitor"),
                      i18n("Turn on face detection for the clip, then click the face you want — the plugin works on that one.")});
    }
    if (targets.contains(QLatin1String("video")) || targets.contains(QLatin1String("audio"))) {
        const QString kind = targets.contains(QLatin1String("video")) && targets.contains(QLatin1String("audio"))
            ? i18n("a video or audio clip")
            : (targets.contains(QLatin1String("video")) ? i18n("a video clip") : i18n("an audio clip"));
        steps.append({i18n("Select a clip on the timeline"),
                      i18n("Right-click %1 and choose this plugin from the Plugins submenu.", kind)});
    }
    if (targets.contains(QLatin1String("generator"))) {
        steps.append({i18n("Run it from the Plugins menu"), i18n("What it makes lands in the project bin.")});
    }
    if (!manifest.prompts().isEmpty()) {
        steps.append({i18n("Start a chat prompt"), i18n("Right-click the timeline, choose this plugin under Plugins, then complete the draft and send it.")});
    }
    if (!effects.isEmpty()) {
        QStringList names;
        for (const PluginEffect &effect : effects) {
            names << effect.name;
        }
        steps.append({i18n("It works through effects"),
                      i18n("Add %1 to the clip and set it up in the Effect/Composition Stack; it renders with the project.",
                           names.join(i18nc("separator in a list of effect names", ", ")))});
    }
    const PluginSetsUi sets = manifest.setsUi();
    if (!sets.label.isEmpty()) {
        steps.append({i18n("Register what it needs first"), i18n("On this page: %1. Then choose it in the effect's parameters.", sets.label)});
    }
    if (manifest.kind() == QLatin1String("api")) {
        steps.append({i18n("It needs an API key"), i18n("This plugin works through an online service, so it needs a key on this page and a connection.")});
    } else if (manifest.hasDependencies()) {
        steps.append({i18n("The first run installs its environment"), i18n("That download takes minutes; afterwards the plugin runs offline.")});
    }
    return steps;
}

QString PluginAbout::html(const PluginManifest &manifest)
{
    const auto field = [](const QString &label, const QString &value) {
        return value.isEmpty() ? QString() : QStringLiteral("<p><b>%1</b> %2</p>").arg(label.toHtmlEscaped(), value.toHtmlEscaped());
    };
    QString html = QStringLiteral("<p>%1</p>").arg(manifest.description().toHtmlEscaped());
    html += field(i18n("Version"), manifest.version());
    html += field(i18n("License"), manifest.license());
    html += field(i18n("Author"), manifest.author());
    html += field(i18n("Contact"), manifest.authorEmail());
    html += field(i18n("Website"), manifest.homepage());
    const auto steps = usageSteps(manifest);
    if (steps.isEmpty()) {
        return html + QStringLiteral("<p>%1</p>").arg(i18n("This plugin does not specify how to use it.").toHtmlEscaped());
    }
    html += QStringLiteral("<h3>%1</h3><ul>").arg(i18n("How to use").toHtmlEscaped());
    for (const auto &step : steps) {
        html += QStringLiteral("<li><b>%1</b> %2</li>").arg(step.first.toHtmlEscaped(), step.second.toHtmlEscaped());
    }
    return html + QStringLiteral("</ul>");
}
