/*
    SPDX-FileCopyrightText: 2015 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "effectbasket.h"
#include "effects/effectsrepository.hpp"
#include "wunjosettings.h"

#include <algorithm>

EffectBasket::EffectBasket(QObject *parent)
    : StackItem(parent)
{
    load(QStringLiteral("FavoriteEffects"));
    connect(this, &StackItem::command, this, [this](const QString &command, const QVariant &id) {
        if (command == QStringLiteral("activate")) {
            Q_EMIT activateAsset({{QStringLiteral("wunjo/effect"), id}});
        }
    });
    slotReloadBasket();
}

void EffectBasket::slotReloadBasket()
{
    const auto &repository = EffectsRepository::get();
    const auto favorites = WunjoSettings::favorite_effects();
    QVariantList entries;
    for (const auto &id : favorites) {
        if (repository->exists(id)) {
            entries.append(QVariantMap{{"id", id}, {"name", repository->getName(id)}});
        }
    }
    std::sort(entries.begin(), entries.end(), [](const QVariant &a, const QVariant &b) {
        return QString::localeAwareCompare(a.toMap().value("name").toString(), b.toMap().value("name").toString()) < 0;
    });
    setField("entries", entries);
}
