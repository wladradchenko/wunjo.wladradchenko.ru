// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "encodingprofilesettings.h"

#include "dialogs/encodingprofilesmanager.h"
#include "utils/uiutils.h"
#include "wunjosettings.h"

#include <KConfig>
#include <KConfigGroup>
#include <KLocalizedString>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

namespace
{
using Encoding = EncodingProfilesManager;

bool isProxyCategory(int category)
{
    return category == Encoding::ProxyClips || category == Encoding::ProxyAlphaClips;
}

bool validCategory(int category)
{
    return category >= Encoding::ProxyClips && category <= Encoding::DecklinkCapture;
}
}

QVariantList EncodingProfileSettings::encodingProfiles(int category) const
{
    QVariantList profiles;
    if (validCategory(category)) {
        const auto entries = Encoding::profiles(static_cast<Encoding::ProfileType>(category));
        for (auto entry = entries.cbegin(); entry != entries.cend(); ++entry) {
            profiles.append(QVariantMap{{u"name"_s, entry.key()}, {u"params"_s, entry.value().section(u';', 0, 0)},
                                       {u"extension"_s, entry.value().section(u';', 1, 1)}});
        }
    }
    return profiles;
}

void EncodingProfileSettings::allowProxyParameters(const QStringList &params)
{
    UiUtils::addSafeParameters(params);
    WunjoSettings::self()->save();
    Q_EMIT proxyParametersAllowed(params);
}

QVariantMap EncodingProfileSettings::saveEncodingProfile(int category, const QString &original, const QString &name, const QString &params, const QString &extension)
{
    if (!validCategory(category)) {
        return {{u"error"_s, i18n("Choose an encoding profile category.")}};
    }
    const auto title = name.trimmed();
    const auto arguments = params.simplified();
    const auto suffix = extension.trimmed();
    if (title.isEmpty() || arguments.isEmpty() || suffix.isEmpty() || arguments.contains(u';') || suffix.contains(u';')) {
        return {{u"error"_s, i18n("Enter a name, encoding parameters and a file extension.")}};
    }
    if (isProxyCategory(category)) {
        const auto sanitized = QString(arguments).remove(u'\\');
        for (const auto &forbidden : UiUtils::getProxyForbiddenParams()) {
            if (sanitized.contains(forbidden)) {
                return {{u"error"_s, i18n("Remove the forbidden proxy parameter %1.", forbidden)}};
            }
        }
        const auto unknown = UiUtils::checkUnknownProxyParams(sanitized);
        if (!unknown.isEmpty()) {
            return {{u"error"_s, i18n("Remove or allow the unrecognized proxy parameters before saving.")}, {u"unknown"_s, unknown}};
        }
    }
    const auto type = static_cast<Encoding::ProfileType>(category);
    KConfig config(u"encodingprofiles.rc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    KConfigGroup group(&config, Encoding::configGroupName(type));
    if (title != original && group.hasKey(title)) {
        return {{u"error"_s, i18n("An encoding profile already uses this name.")}};
    }
    const auto oldValue = original.isEmpty() ? QString() : group.readEntry(original, QString());
    const QString newValue = arguments + u';' + suffix;
    group.writeEntry(title, newValue);
    if (!original.isEmpty() && original != title) {
        group.deleteEntry(original);
    }
    if (!config.sync()) {
        return {{u"error"_s, i18n("Unable to save the encoding profile.")}};
    }
    Q_EMIT profilesChanged(category, oldValue, newValue);
    return {};
}

QString EncodingProfileSettings::deleteEncodingProfile(int category, const QString &name)
{
    if (!validCategory(category) || name.isEmpty()) {
        return i18n("Choose an encoding profile to delete.");
    }
    const auto type = static_cast<Encoding::ProfileType>(category);
    KConfig config(u"encodingprofiles.rc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    KConfigGroup group(&config, Encoding::configGroupName(type));
    const auto value = group.readEntry(name, QString());
    group.deleteEntry(name);
    if (!config.sync()) {
        return i18n("Unable to delete the encoding profile.");
    }
    Q_EMIT profilesChanged(category, value, {});
    return {};
}
