// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "settingsdraft.h"
#include "wunjosettings.h"

SettingsDraft::SettingsDraft(const QStringList &keys, QObject *parent)
    : QObject(parent)
{
    auto *settings = WunjoSettings::self();
    for (const auto &key : keys) {
        const auto *item = settings->findItem(key);
        Q_ASSERT_X(item, "SettingsDraft", qPrintable(key));
        if (!item) {
            continue;
        }
        m_saved.insert(key, item->property());
        m_defaults.insert(key, item->isImmutable() ? item->property() : item->getDefault());
    }
    m_values = m_saved;
}

bool SettingsDraft::editable(const QString &key) const
{
    const auto *item = WunjoSettings::self()->findItem(key);
    return item && !item->isImmutable();
}

void SettingsDraft::setValue(const QString &key, QVariant value)
{
    auto field = m_values.find(key);
    if (field != m_values.end() && editable(key) && value.convert(field->metaType()) && value != *field) {
        *field = value;
        Q_EMIT changed();
    }
}

bool SettingsDraft::modified(const QString &key) const
{
    return m_saved.value(key) != m_values.value(key);
}

void SettingsDraft::reload(const QString &key)
{
    const auto value = WunjoSettings::self()->findItem(key)->property();
    if (!modified(key)) {
        m_values[key] = value;
    }
    m_saved[key] = value;
}

void SettingsDraft::restoreDefaults()
{
    m_values = m_defaults;
    Q_EMIT changed();
}

void SettingsDraft::apply()
{
    auto *settings = WunjoSettings::self();
    for (auto it = m_values.cbegin(); it != m_values.cend(); ++it) {
        if (modified(it.key())) {
            settings->setProperty(it.key().toLatin1().constData(), it.value());
        }
    }
    m_saved = m_values;
    Q_EMIT changed();
}
