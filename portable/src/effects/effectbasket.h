/*
    SPDX-FileCopyrightText: 2015 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "assets/stackitem.hpp"

/**
 * @class EffectBasket
 * @brief A list of favorite effects that can be embedded in a toolbar
 * @author Jean-Baptiste Mardelle
 */
class EffectBasket : public StackItem
{
    Q_OBJECT

public:
    explicit EffectBasket(QObject *parent);

public Q_SLOTS:
    void slotReloadBasket();

Q_SIGNALS:
    void activateAsset(const QVariantMap &);
};
