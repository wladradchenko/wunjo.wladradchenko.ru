// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "proxysettings.h"

#include "dialogs/camcorderprofiles.h"
#include "doc/wunjodoc.h"
#include "dialogs/encodingprofilesmanager.h"
#include "encodingprofilesettings.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <algorithm>
#include <iterator>

using namespace Qt::StringLiterals;

namespace
{
using Encoding = EncodingProfilesManager;

const QString allowedKey = u"safeFFmpegParams"_s;
const QStringList optionKeys{
    u"enableproxy"_s, u"generateproxy"_s, u"proxyminsize"_s, u"proxyscale"_s,
    u"generateimageproxy"_s, u"proxyimageminsize"_s, u"proxyimagesize"_s,
    u"externalproxy"_s, allowedKey,
};

QVariant configured(const QString &key, bool defaults)
{
    const auto *item = WunjoSettings::self()->findItem(key);
    return defaults && !item->isImmutable() ? item->getDefault() : item->property();
}

QString valueAt(const QMap<QString, QString> &profiles, int index)
{
    if (index < 0 || index >= profiles.size()) {
        return {};
    }
    return std::next(profiles.cbegin(), index).value();
}

int indexOf(const QMap<QString, QString> &profiles, const QString &value, bool automatic)
{
    const auto found = std::find(profiles.cbegin(), profiles.cend(), value);
    return found == profiles.cend() ? 0 : int(std::distance(profiles.cbegin(), found)) + (automatic ? 1 : 0);
}

QString encodingValue(const QMap<QString, QString> &profiles, const QString &params, const QString &extension, int index)
{
    if (params.isEmpty() && extension.isEmpty()) {
        return valueAt(profiles, index - 1);
    }
    return params + u';' + extension;
}

QVariantList profileOptions(const QMap<QString, QString> &profiles, const QString &selected, bool autoOption)
{
    const auto option = [](const QString &name, const QString &value) {
        return QVariantMap{{u"name"_s, name}, {u"value"_s, value}};
    };
    QVariantList items;
    if (autoOption) {
        items.append(option(i18n("Automatic"), {}));
    }
    bool found = selected.isEmpty();
    for (auto it = profiles.cbegin(); it != profiles.cend(); ++it) {
        items.append(option(it.key(), it.value()));
        found |= it.value() == selected;
    }
    if (!found) {
        items.append(option(i18n("Current Settings"), selected));
    }
    return items;
}
}

ProxySettings::ProxySettings(EncodingProfileSettings *encodingProfiles, QObject *parent)
    : QObject(parent)
    , m_videoProfiles(Encoding::profiles(Encoding::ProxyClips))
    , m_alphaProfiles(Encoding::profiles(Encoding::ProxyAlphaClips))
    , m_camcorderProfiles(CamcorderProfiles::profiles())
    , m_saved(loadValues())
    , m_draft(m_saved)
{
    refreshAllowedParameters();
    connect(encodingProfiles, &EncodingProfileSettings::profilesChanged, this,
            [this](int category, const QString &previous, const QString &replacement) {
                if (category != Encoding::ProxyClips && category != Encoding::ProxyAlphaClips) {
                    return;
                }
                const bool alpha = category == Encoding::ProxyAlphaClips;
                auto &selected = alpha ? m_draft.alphaProfile : m_draft.videoProfile;
                auto &profiles = alpha ? m_alphaProfiles : m_videoProfiles;
                profiles = Encoding::profiles(static_cast<Encoding::ProfileType>(category));
                if (!previous.isEmpty() && selected == previous) {
                    selected = replacement;
                }
                Q_EMIT changed();
            });
    connect(encodingProfiles, &EncodingProfileSettings::proxyParametersAllowed, this, [this](const QStringList &added) {
        const auto saved = WunjoSettings::safeFFmpegParams();
        auto staged = m_draft.options.value(allowedKey).toStringList();
        if (m_draft.options.value(allowedKey) == m_saved.options.value(allowedKey)) {
            staged = saved;
        } else {
            staged.append(added);
            staged.removeDuplicates();
        }
        m_saved.options[allowedKey] = saved;
        m_draft.options[allowedKey] = staged;
        refreshAllowedParameters();
        Q_EMIT changed();
    });
}

ProxySettings::Values ProxySettings::loadValues(bool defaults) const
{
    Values settings;
    for (const auto &key : optionKeys) {
        settings.options.insert(key, configured(key, defaults));
    }
    settings.videoProfile = encodingValue(m_videoProfiles, configured(u"proxyparams"_s, defaults).toString(),
                                          configured(u"proxyextension"_s, defaults).toString(), configured(u"proxy_profile"_s, defaults).toInt());
    settings.alphaProfile = encodingValue(m_alphaProfiles, configured(u"proxyalphaparams"_s, defaults).toString(),
                                          configured(u"proxyalphaextension"_s, defaults).toString(), configured(u"alpha_profile"_s, defaults).toInt());
    settings.camcorderProfile = configured(u"externalProxyProfile"_s, defaults).toString();
    if (settings.camcorderProfile.isEmpty()) {
        settings.camcorderProfile = valueAt(m_camcorderProfiles, configured(u"external_proxy_profile"_s, defaults).toInt());
    }
    return settings;
}

QVariantMap ProxySettings::values() const
{
    auto options = m_draft.options;
    options.insert(u"videoProfile"_s, m_draft.videoProfile);
    options.insert(u"alphaProfile"_s, m_draft.alphaProfile);
    options.insert(u"camcorderProfile"_s, m_draft.camcorderProfile);
    return options;
}

QVariantList ProxySettings::videoProfiles() const
{
    return profileOptions(m_videoProfiles, m_draft.videoProfile, true);
}

QVariantList ProxySettings::alphaProfiles() const
{
    return profileOptions(m_alphaProfiles, m_draft.alphaProfile, true);
}

QVariantList ProxySettings::camcorderProfiles() const
{
    return profileOptions(m_camcorderProfiles, m_draft.camcorderProfile, false);
}

QString ProxySettings::allowedParameters() const
{
    return m_allowedText;
}

void ProxySettings::refreshAllowedParameters()
{
    m_allowedText = m_draft.options.value(allowedKey).toStringList().join(u", "_s);
}

bool ProxySettings::editable(const QString &key) const
{
    const auto *item = WunjoSettings::self()->findItem(key);
    return item && !item->isImmutable();
}

void ProxySettings::setValue(const QString &key, const QVariant &value)
{
    auto option = m_draft.options.find(key);
    if (option == m_draft.options.end() || !editable(key)) {
        return;
    }
    QVariant candidate = value;
    if (candidate.convert(option->metaType()) && *option != candidate) {
        *option = candidate;
        if (key == u"externalproxy" && candidate.toBool() && m_draft.camcorderProfile.isEmpty()) {
            m_draft.camcorderProfile = valueAt(m_camcorderProfiles, 0);
        }
        Q_EMIT changed();
    }
}

void ProxySettings::selectEncoding(bool alpha, const QString &value)
{
    auto &pending = alpha ? m_draft.alphaProfile : m_draft.videoProfile;
    const auto &profiles = alpha ? m_alphaProfiles : m_videoProfiles;
    if (value != pending && (value.isEmpty() || std::find(profiles.cbegin(), profiles.cend(), value) != profiles.cend())) {
        pending = value;
        Q_EMIT changed();
    }
}

void ProxySettings::selectCamcorder(const QString &value)
{
    if (value != m_draft.camcorderProfile && std::find(m_camcorderProfiles.cbegin(), m_camcorderProfiles.cend(), value) != m_camcorderProfiles.cend()) {
        m_draft.camcorderProfile = value;
        Q_EMIT changed();
    }
}

void ProxySettings::setAllowedParameters(const QString &text)
{
    if (!editable(allowedKey) || m_allowedText == text) {
        return;
    }
    m_allowedText = text;
    QStringList parameters;
    for (const auto &parameter : text.split(u',')) {
        const auto name = parameter.trimmed();
        if (!name.isEmpty()) {
            parameters.append(name);
        }
    }
    parameters.removeDuplicates();
    m_draft.options[allowedKey] = parameters;
    Q_EMIT changed();
}

void ProxySettings::resetAllowedParameters()
{
    m_draft.options[allowedKey] = configured(allowedKey, true);
    refreshAllowedParameters();
    Q_EMIT changed();
}

bool ProxySettings::hasChanges() const
{
    return m_draft != m_saved;
}

bool ProxySettings::isDefault() const
{
    return m_draft == loadValues(true);
}

void ProxySettings::reset(bool defaults)
{
    m_saved = loadValues();
    m_draft = defaults ? loadValues(true) : m_saved;
    refreshAllowedParameters();
    Q_EMIT changed();
}

void ProxySettings::apply()
{
    if (!hasChanges()) {
        return;
    }
    auto *settings = WunjoSettings::self();
    for (auto option = m_draft.options.cbegin(); option != m_draft.options.cend(); ++option) {
        if (*option != m_saved.options.value(option.key())) {
            settings->setProperty(option.key().toLatin1().constData(), *option);
        }
    }
    WunjoSettings::setProxy_profile(indexOf(m_videoProfiles, m_draft.videoProfile, true));
    WunjoSettings::setProxyparams(m_draft.videoProfile.section(u';', 0, 0));
    WunjoSettings::setProxyextension(m_draft.videoProfile.section(u';', 1, 1));
    WunjoSettings::setAlpha_profile(indexOf(m_alphaProfiles, m_draft.alphaProfile, true));
    WunjoSettings::setProxyalphaparams(m_draft.alphaProfile.section(u';', 0, 0));
    WunjoSettings::setProxyalphaextension(m_draft.alphaProfile.section(u';', 1, 1));
    WunjoSettings::setExternal_proxy_profile(indexOf(m_camcorderProfiles, m_draft.camcorderProfile, false));
    WunjoSettings::setExternalProxyProfile(m_draft.camcorderProfile);
    settings->save();
    m_saved = loadValues();
    m_draft = m_saved;
    refreshAllowedParameters();
    Q_EMIT changed();
}

void ProxySettings::reloadCamcorderProfiles()
{
    const auto previousName = m_camcorderProfiles.key(m_draft.camcorderProfile);
    m_camcorderProfiles = CamcorderProfiles::profiles();
    if (!previousName.isEmpty()) {
        m_draft.camcorderProfile = m_camcorderProfiles.value(previousName, valueAt(m_camcorderProfiles, 0));
    } else if (m_draft.camcorderProfile.isEmpty()) {
        m_draft.camcorderProfile = valueAt(m_camcorderProfiles, 0);
    }
    Q_EMIT changed();
}

void ProxySettings::loadProject(WunjoDoc *doc)
{
    if (!doc) {
        return;
    }
    auto &options = m_draft.options;
    options[u"enableproxy"_s] = doc->useProxy();
    options[u"externalproxy"_s] = doc->getDocumentProperty(u"enableexternalproxy"_s).toInt() != 0;
    options[u"proxyscale"_s] = doc->getDocumentProperty(u"proxyresize"_s).toInt();
    for (const auto &key : {u"generateproxy"_s, u"generateimageproxy"_s}) {
        options[key] = doc->getDocumentProperty(key).toInt() != 0;
    }
    for (const auto &key : {u"proxyminsize"_s, u"proxyimageminsize"_s, u"proxyimagesize"_s}) {
        options[key] = doc->getDocumentProperty(key).toInt();
    }
    m_draft.camcorderProfile = doc->getDocumentProperty(u"externalproxyparams"_s);
    const auto params = doc->getDocumentProperty(u"proxyparams"_s);
    const auto extension = doc->getDocumentProperty(u"proxyextension"_s);
    m_draft.videoProfile = params.isEmpty() && extension.isEmpty() ? QString() : params + u';' + extension;
    m_saved = m_draft;
    Q_EMIT changed();
}
