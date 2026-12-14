// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "jogsettings.h"
#include "wunjosettings.h"
#ifdef USE_JOGSHUTTLE
#include "jogshuttle/jogshuttle.h"
#include "jogshuttle/jogshuttleconfig.h"
#include <QDir>
#endif

using namespace Qt::StringLiterals;

JogSettings::JogSettings(const QMap<QString, QString> &actions, QObject *parent)
    : SettingsDraft(supported() ? QStringList{u"enableshuttle"_s, u"shuttledevice"_s, u"shuttlebuttons"_s} : QStringList{}, parent)
{
#ifdef USE_JOGSHUTTLE
    for (auto it = actions.cbegin(); it != actions.cend(); ++it) {
        m_actions.append(QVariantMap{{u"name"_s, it.key()}, {u"value"_s, it.value()}});
    }
    const auto names = WunjoSettings::shuttledevicenames();
    const auto paths = WunjoSettings::shuttledevicepaths();
    for (int i = 0; i < qMin(names.size(), paths.size()); ++i) {
        m_devices.append(QVariantMap{{u"name"_s, names.at(i)}, {u"value"_s, paths.at(i)}});
    }
    selectDevice(m_values.value(u"shuttledevice"_s).toString());
#else
    Q_UNUSED(actions)
#endif
}

bool JogSettings::supported()
{
#ifdef USE_JOGSHUTTLE
    return true;
#else
    return false;
#endif
}

void JogSettings::refresh()
{
#ifdef USE_JOGSHUTTLE
    const auto byId = u"/dev/input/by-id"_s;
    const auto devices = JogShuttle::enumerateDevices(QDir(byId).exists() ? byId : u"/dev/input"_s);
    m_devices.clear();
    for (auto it = devices.cbegin(); it != devices.cend(); ++it) {
        m_devices.append(QVariantMap{{u"name"_s, it.key()}, {u"value"_s, it.value()}});
    }
    WunjoSettings::setShuttledevicenames(devices.keys());
    WunjoSettings::setShuttledevicepaths(devices.values());
    Q_EMIT devicesChanged();
    auto path = m_values.value(u"shuttledevice"_s).toString();
    if (path.isEmpty() && !devices.isEmpty()) {
        path = devices.first();
    }
    selectDevice(path);
#endif
}

void JogSettings::selectDevice(const QString &path)
{
#ifdef USE_JOGSHUTTLE
    m_count = path.isEmpty() ? 0 : qBound(0, JogShuttle::keysCount(path), 15);
    setValue(u"shuttledevice"_s, path);
    Q_EMIT changed();
#else
    Q_UNUSED(path)
#endif
}

QStringList JogSettings::buttons() const
{
#ifdef USE_JOGSHUTTLE
    const auto mapping = m_values.value(u"shuttlebuttons"_s).toString();
    if (!mapping.isEmpty()) {
        return JogShuttleConfig::actionMap(mapping);
    }
#endif
    return {};
}

void JogSettings::assign(int button, const QString &action)
{
#ifdef USE_JOGSHUTTLE
    if (button < 1 || button > m_count) {
        return;
    }
    auto mapping = buttons();
    if (mapping.size() <= button) {
        mapping.resize(button + 1);
    }
    mapping[0] = u"monitor_pause"_s;
    mapping[button] = action;
    setValue(u"shuttlebuttons"_s, JogShuttleConfig::actionMap(mapping));
#else
    Q_UNUSED(button)
    Q_UNUSED(action)
#endif
}

void JogSettings::restoreDefaults()
{
    m_count = 0;
    SettingsDraft::restoreDefaults();
}
