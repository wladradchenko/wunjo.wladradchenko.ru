// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#include "stackquickview.hpp"
#include "core.h"
#include "assets/stackitem.hpp"

StackQuickView::StackQuickView(StackItem *controller, QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
{
    setInitialProperties({{"controller", QVariant::fromValue(controller)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("StackSlot"));
}
