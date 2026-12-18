/*
SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle <jb@kdenlive.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/editorcommands.h"
#include "tagwidget.hpp"
#include "widgets/quickpanel.h"
#include "core.h"
#include "project/dialogs/clipjobdialog.h"
#include "project/dialogs/projectdialog.h"

#include <QAction>
#include <KIconEffect>
#include <KLocalizedString>

#include <QDrag>
#include <QMimeData>
#include <QPainter>
#include <QQuickItem>
#include <QSignalBlocker>

TagWidget::TagWidget(QuickPanel *view)
    : QObject(view)
    , m_view(view)
{
}

void TagWidget::setTagData(const QString &tagData)
{
    const auto colors = tagData.toLower().split(QLatin1Char(';'));
    for (auto *action : std::as_const(m_tags)) {
        const QSignalBlocker blocker(action);
        action->setChecked(colors.contains(action->data().toString()));
    }
    Q_EMIT tagButtonsChanged();
}

void TagWidget::rebuildTags(const QMap<int, QStringList> &newTags)
{
    qDeleteAll(m_tags);
    m_tags.clear();
    int index = 1;
    for (const auto &tag : newTags) {
        const auto color = tag.at(1).toLower();
        const auto description = tag.at(2);
        QImage image(QSize(16, 16), QImage::Format_ARGB32_Premultiplied);
        image.fill(Qt::transparent);
        {
            QPainter painter(&image);
            QIcon::fromTheme(QStringLiteral("tag")).paint(&painter, image.rect());
        }
        KIconEffect::toMonochrome(image, QColor(color), QColor(color), 1);
        auto *action = new QAction(QIcon(QPixmap::fromImage(image)), description.isEmpty() ? i18n("Tag %1", index) : description, this);
        action->setProperty("tagDescription", description);
        action->setData(color);
        action->setCheckable(true);
        connect(action, &QAction::triggered, this, [this, color](bool checked) { Q_EMIT switchTag(color, checked); });
        connect(action, &QAction::changed, this, &TagWidget::tagButtonsChanged);
        pCore->commands().add(QStringLiteral("tag_%1").arg(index), action, {}, QStringLiteral("bintags"));
        m_tags.append(action);
        ++index;
    }
    Q_EMIT tagButtonsChanged();
}

QVariantList TagWidget::tagButtons() const
{
    QVariantList result;
    for (auto *action : std::as_const(m_tags)) {
        result.append(QVariantMap{{QStringLiteral("title"), action->text()}, {QStringLiteral("tint"), QColor(action->data().toString())},
                                  {QStringLiteral("checked"), action->isChecked()}});
    }
    return result;
}

void TagWidget::toggleTag(int row)
{
    if (row >= 0 && row < m_tags.size()) {
        m_tags.at(row)->trigger();
    }
}

void TagWidget::dragTag(int row)
{
    if (row < 0 || row >= m_tags.size()) {
        return;
    }
    auto *action = m_tags.at(row);
    auto *data = new QMimeData;
    data->setData(QStringLiteral("wunjo/tag"), action->data().toString().toUtf8());
    auto *drag = new QDrag(m_view->dragSource());
    drag->setMimeData(data);
    drag->setPixmap(action->icon().pixmap(22, 22));
    drag->exec(Qt::CopyAction | Qt::MoveAction);
    drag->deleteLater();
}

void TagWidget::showTagsConfig()
{
    QMap<int, QStringList> originalTags;
    QVariantList rows;
    for (auto *action : std::as_const(m_tags)) {
        const int id = rows.size() + 1;
        const QString color = action->data().toString();
        const QString text = action->property("tagDescription").toString();
        originalTags.insert(id, {QString::number(id), color, text});
        rows.append(QVariantMap{{QStringLiteral("key"), id}, {QStringLiteral("shade"), color}, {QStringLiteral("name"), text}});
    }
    ClipJobDialog draft({{QStringLiteral("tags"), rows}});
    ProjectDialog::exec(Core::sharedQmlEngine(), m_view->ownerWindow(), QStringLiteral("TagManagerWindow"), &draft);
    if (!draft.result()) {
        return;
    }

    QMap<int, QStringList> tags;
    const auto result = draft.result()->value(QStringLiteral("tags")).toList();
    for (const auto &item : result) {
        const QVariantMap row = item.toMap();
        tags.insert(tags.size() + 1,
                    {row.value(QStringLiteral("key")).toString(), row.value(QStringLiteral("shade")).toString(), row.value(QStringLiteral("name")).toString()});
    }
    if (tags != originalTags) {
        Q_EMIT updateProjectTags(originalTags, tags);
    }
}
