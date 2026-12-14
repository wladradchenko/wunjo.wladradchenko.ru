/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#include "camcorderprofiles.h"

#include "core.h"

#include <KConfig>
#include <KConfigGroup>
#include <KLocalizedString>
#include <QDir>
#include <QEventLoop>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QStandardPaths>
#include <QWindow>
#include <algorithm>
#include <memory>
#include <utility>

using namespace Qt::StringLiterals;

namespace
{
const QString profileFile = u"externalproxies.rc"_s;
const QString profileGroup = u"proxy"_s;
constexpr int fieldsPerPattern = 6;
}

CamcorderProfiles::CamcorderProfiles()
    : m_initial(decode(profiles()))
    , m_draft(m_initial)
{
}

QMap<QString, QString> CamcorderProfiles::profiles()
{
    KConfig config(profileFile, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    auto values = KConfigGroup(&config, profileGroup).entryMap();
    for (auto it = values.begin(); it != values.end();) {
        if (it.key().isEmpty() || !it.value().contains(u';')) {
            it = values.erase(it);
        } else {
            ++it;
        }
    }
    return values;
}

QStringList CamcorderProfiles::fields(const QString &pattern)
{
    const auto tokens = pattern.split(u';');
    QStringList values(fieldsPerPattern, QString());
    for (int field = 0; field < fieldsPerPattern; ++field) {
        QStringList entries;
        for (qsizetype row = 0; row + fieldsPerPattern <= tokens.size(); row += fieldsPerPattern) {
            entries.append(tokens.at(row + field));
        }
        values[field] = entries.join(u';');
    }
    return values;
}

QMap<QString, QStringList> CamcorderProfiles::decode(const QMap<QString, QString> &profiles)
{
    QMap<QString, QStringList> decoded;
    for (auto profile = profiles.cbegin(); profile != profiles.cend(); ++profile) {
        decoded.insert(profile.key(), fields(profile.value()));
    }
    return decoded;
}

QString CamcorderProfiles::encode(const QStringList &fields)
{
    QList<QStringList> columns;
    columns.reserve(fields.size());
    for (const auto &field : fields) {
        columns.append(field.split(u';'));
    }
    QStringList values;
    const auto rows = columns.constFirst().size();
    values.reserve(rows * fieldsPerPattern);
    for (qsizetype row = 0; row < rows; ++row) {
        for (const auto &column : std::as_const(columns)) {
            values.append(column.at(row).trimmed());
        }
    }
    return values.join(u';');
}

QVariantMap CamcorderProfiles::entries() const
{
    QVariantMap entries;
    for (auto it = m_draft.cbegin(); it != m_draft.cend(); ++it) {
        entries.insert(it.key(), it.value());
    }
    return entries;
}

QStringList CamcorderProfiles::names() const
{
    return m_draft.keys();
}

QString CamcorderProfiles::validationError() const
{
    for (auto it = m_draft.cbegin(); it != m_draft.cend(); ++it) {
        const auto &fields = it.value();
        if (m_initial.value(it.key()) == fields) {
            continue;
        }
        const auto separators = fields.constFirst().count(u';');
        for (const auto &field : fields) {
            if (field.count(u';') != separators) {
                return i18n("Each field in “%1” needs the same number of semicolons.", it.key());
            }
        }
        const auto packed = encode(fields).split(u';');
        for (qsizetype start = 0; start < packed.size(); start += fieldsPerPattern) {
            const auto row = packed.sliced(start, fieldsPerPattern);
            if (std::all_of(row.cbegin(), row.cend(), [](const QString &field) { return field.isEmpty(); })) {
                return i18n("Enter a filename pattern or folder for every rule in “%1”.", it.key());
            }
        }
    }
    return {};
}

QString CamcorderProfiles::add(const QString &name, const QString &source)
{
    const auto title = name.trimmed();
    if (title.isEmpty()) {
        return i18n("Enter a profile name.");
    }
    if (m_draft.contains(title)) {
        return i18n("A camcorder profile already uses this name.");
    }
    const auto values = m_draft.value(source, QStringList(fieldsPerPattern, QString()));
    m_draft.insert(title, values);
    Q_EMIT namesChanged();
    Q_EMIT changed();
    return {};
}

void CamcorderProfiles::remove(const QString &name)
{
    if (m_draft.remove(name)) {
        Q_EMIT namesChanged();
        Q_EMIT changed();
    }
}

void CamcorderProfiles::setField(const QString &name, int index, const QString &value)
{
    auto profile = m_draft.find(name);
    if (profile == m_draft.end() || index < 0 || index >= fieldsPerPattern || profile.value()[index] == value) {
        return;
    }
    profile.value()[index] = value;
    Q_EMIT changed();
}

void CamcorderProfiles::restoreDefaults()
{
    const auto writableFile = QDir(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation)).filePath(profileFile);
    const auto paths = QStandardPaths::locateAll(QStandardPaths::AppDataLocation, profileFile);
    QMap<QString, QString> defaults;
    for (auto path = paths.crbegin(); path != paths.crend(); ++path) {
        if (*path == writableFile) {
            continue;
        }
        KConfig config(*path, KConfig::SimpleConfig);
        const auto values = KConfigGroup(&config, profileGroup).entryMap();
        for (auto entry = values.cbegin(); entry != values.cend(); ++entry) {
            defaults.insert(entry.key(), entry.value());
        }
    }
    m_draft = decode(defaults);
    Q_EMIT namesChanged();
    Q_EMIT changed();
}

QString CamcorderProfiles::save()
{
    const auto error = validationError();
    if (!error.isEmpty()) {
        return error;
    }
    KConfig config(profileFile, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    KConfigGroup group(&config, profileGroup);
    for (auto original = m_initial.cbegin(); original != m_initial.cend(); ++original) {
        if (!m_draft.contains(original.key())) {
            group.deleteEntry(original.key());
        }
    }
    for (auto draft = m_draft.cbegin(); draft != m_draft.cend(); ++draft) {
        if (m_initial.value(draft.key()) != draft.value()) {
            group.writeEntry(draft.key(), encode(draft.value()));
        }
    }
    if (!config.sync()) {
        return i18n("Could not save the camcorder profiles.");
    }
    m_saved = true;
    return {};
}

bool CamcorderProfiles::edit(QWindow *parent)
{
    CamcorderProfiles settings;
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(u"online.wunjo.make"_s, u"CamcorderProfilesEditor"_s);
    std::unique_ptr<QObject> editor(component.createWithInitialProperties({{u"backend"_s, QVariant::fromValue(&settings)}}));
    auto *window = qobject_cast<QQuickWindow *>(editor.get());
    if (!window) {
        qWarning() << component.errors();
        return false;
    }

    window->setTransientParent(parent);
    window->setModality(Qt::WindowModal);
    QEventLoop loop;
    connect(window, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    window->show();
    if (window->isVisible()) {
        loop.exec();
    }
    return settings.m_saved;
}
