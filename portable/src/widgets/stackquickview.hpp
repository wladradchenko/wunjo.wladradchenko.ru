// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#pragma once

#include "widgets/quickpanel.h"

class StackItem;

class StackQuickView final : public QuickPanel
{
public:
    explicit StackQuickView(StackItem *controller, QObject *parent);
};
