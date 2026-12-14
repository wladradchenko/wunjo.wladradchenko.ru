// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2022 Jean-Baptiste Mardelle <jb@kdenlive.org>
#include "guidecategories.h"
#include "bin/bin.h"
#include "bin/model/markerlistmodel.hpp"
#include "core.h"
#include "doc/wunjodoc.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <algorithm>

using namespace Qt::StringLiterals;

GuideCategories::GuideCategories(WunjoDoc *doc, bool editable, QObject *parent)
    : QObject(parent)
    , m_editable(editable)
{
    reset(doc ? doc->guidesCategories() : WunjoSettings::guidesCategories());
    if (doc) {
        const auto guides = doc->getGuideModel(doc->activeUuid);
        for (auto &item : m_categories) {
            item.usage = pCore->bin()->getAllClipMarkers(item.id) + (guides ? guides->getAllMarkers(item.id).size() : 0);
        }
    }
}

void GuideCategories::reset(const QStringList &entries)
{
    m_remap.clear();
    m_categories.clear();
    m_nextId = 0;
    for (const auto &entry : entries) {
        bool ok;
        const int id = entry.section(u':', -2, -2).toInt(&ok);
        if (ok && entry.count(u':') >= 2) {
            m_categories.append({id, entry.section(u':', 0, -3), QColor(entry.section(u':', -1)), 0});
            m_nextId = qMax(m_nextId, id + 1);
        }
    }
    Q_EMIT changed();
}

QVariantList GuideCategories::categories() const
{
    QVariantList rows;
    for (const auto &item : m_categories) {
        rows.append(QVariantMap{{u"id"_s, item.id}, {u"name"_s, item.name}, {u"color"_s, item.color}, {u"usage"_s, item.usage}});
    }
    return rows;
}

QStringList GuideCategories::entries() const
{
    QStringList result;
    for (const auto &item : m_categories) {
        result.append(item.name + u':' + QString::number(item.id) + u':' + item.color.name());
    }
    return result;
}

QString GuideCategories::saveCategory(int id, const QString &name, const QColor &color)
{
    const auto title = name.trimmed();
    if (!m_editable || title.isEmpty() || !color.isValid()) {
        return i18n("Enter a category name and choose a color.");
    }
    Category *selected = nullptr;
    for (auto &item : m_categories) {
        if (item.id == id) {
            selected = &item;
        } else if (item.color.rgb() == color.rgb()) {
            return i18n("This color is already used in another category");
        }
    }
    if (selected) {
        selected->name = title;
        selected->color = color;
    } else if (id == -1) {
        m_categories.append({m_nextId++, title, color, 0});
    } else {
        return i18n("Category not found");
    }
    Q_EMIT changed();
    return {};
}

void GuideCategories::remove(int id, int replacement)
{
    if (!m_editable || m_categories.size() <= 1 || id == replacement) {
        return;
    }
    const auto find = [this](int key) {
        return std::find_if(m_categories.begin(), m_categories.end(), [key](const Category &item) { return item.id == key; });
    };
    const auto from = find(id);
    if (from == m_categories.end()) {
        return;
    }
    if (from->usage > 0) {
        if (replacement >= 0) {
            const auto target = find(replacement);
            if (target == m_categories.end()) {
                return;
            }
            target->usage += from->usage;
        }
        // Flatten A -> B -> C before the document applies the change in one undo step.
        for (auto it = m_remap.begin(); it != m_remap.end();) {
            if (it.value() == id) {
                if (replacement < 0) {
                    it = m_remap.erase(it);
                    continue;
                }
                it.value() = replacement;
            }
            ++it;
        }
        if (replacement >= 0) {
            m_remap.insert(id, replacement);
        }
    }
    m_categories.erase(from);
    Q_EMIT changed();
}
