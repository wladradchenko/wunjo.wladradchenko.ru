// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "transcodesettings.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <KSharedConfig>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

namespace
{
KSharedConfigPtr transcodingConfig()
{
    return KSharedConfig::openConfig(u"transcodingrc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
}
}

TranscodeSettings::TranscodeSettings(QObject *parent)
    : QObject(parent)
    , m_profiles(KConfigGroup(transcodingConfig(), "Transcoding").entryMap())
    , m_saved(m_profiles)
{
}

QVariantMap TranscodeSettings::profile(const QString &name) const
{
    const auto entry = m_profiles.value(name);
    const auto command = entry.section(u';', 0, 0);
    const int suffix = command.lastIndexOf(u"%1.");
    return {{u"description"_s, entry.section(u';', 1, 1)}, {u"audio"_s, entry.section(u';', 2, 2) == u"audio"},
            {u"parameters"_s, suffix < 0 ? command : command.left(suffix).trimmed()},
            {u"extension"_s, suffix < 0 ? QString() : command.mid(suffix + 3)}};
}

QString TranscodeSettings::saveProfile(const QString &name, const QString &parameters, const QString &extension,
                                       const QString &description, bool audio, bool create)
{
    if (name.trimmed().isEmpty() || extension.trimmed().isEmpty() || extension.contains(u';') || description.contains(u';') || parameters.contains(u';')) {
        return i18n("Enter a profile name and extension. Semicolons separate profile fields.");
    }
    if (create && m_profiles.contains(name)) {
        return i18n("A profile with that name already exists");
    }
    if (!create && !m_profiles.contains(name)) {
        return i18n("Choose a profile to update.");
    }
    QString entry = parameters.trimmed() + u" %1."_s + extension.trimmed() + u';' + description;
    // Some distributed profiles carry a codec filter after the audio flag.
    const auto filter = m_profiles.value(name).section(u';', 3);
    if (audio || !filter.isEmpty()) {
        entry += audio ? u";audio"_s : u";"_s;
    }
    if (!filter.isEmpty()) {
        entry += u';' + filter;
    }
    m_profiles.insert(name, entry);
    Q_EMIT changed();
    return {};
}

void TranscodeSettings::remove(const QString &name)
{
    if (m_profiles.remove(name)) {
        Q_EMIT changed();
    }
}

bool TranscodeSettings::apply()
{
    if (!hasChanges()) {
        return true;
    }
    auto config = transcodingConfig();
    KConfigGroup group(config, "Transcoding");
    for (auto it = m_saved.cbegin(); it != m_saved.cend(); ++it) {
        if (!m_profiles.contains(it.key())) {
            group.deleteEntry(it.key());
        }
    }
    for (auto it = m_profiles.cbegin(); it != m_profiles.cend(); ++it) {
        if (m_saved.value(it.key()) != it.value()) {
            group.writeEntry(it.key(), it.value());
        }
    }
    if (!config->sync()) {
        config->markAsClean();
        config->reparseConfiguration();
        return false;
    }
    m_saved = m_profiles;
    Q_EMIT changed();
    return true;
}
