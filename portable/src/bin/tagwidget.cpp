/*
SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle <jb@kdenlive.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "tagwidget.hpp"
#include "core.h"
#include "mainwindow.h"

#include <KActionCollection>
#include <KColorCombo>
#include <KIconEffect>
#include <KLineEdit>
#include <KLocalizedString>
#include <KMessageWidget>

#include <QApplication>
#include <QDebug>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDomDocument>
#include <QDrag>
#include <QFontDatabase>
#include <QLabel>
#include <QListWidget>
#include <QMimeData>
#include <QToolButton>
#include <QPainter>
#include <QQuickItem>
#include <QSignalBlocker>
#include <QVBoxLayout>

TagWidget::TagWidget(QWidget *parent)
    : QQuickWidget(Core::sharedQmlEngine(), parent)
{
    setResizeMode(SizeRootObjectToView);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
    setFocusPolicy(Qt::StrongFocus);
    setInitialProperties({{QStringLiteral("tagPanel"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ProjectBinTags"));
    if (auto *root = rootObject()) {
        const auto updateHeight = [this, root] { setFixedHeight(qCeil(root->implicitHeight())); };
        connect(root, &QQuickItem::implicitHeightChanged, this, updateHeight);
        updateHeight();
    }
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
        pCore->window()->addAction(QStringLiteral("tag_%1").arg(index), action, {}, QStringLiteral("bintags"));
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
    auto *drag = new QDrag(this);
    drag->setMimeData(data);
    drag->setPixmap(action->icon().pixmap(22, 22));
    drag->exec(Qt::CopyAction | Qt::MoveAction);
    drag->deleteLater();
}

void TagWidget::showTagsConfig()
{
    QDialog d(this);
    QDialogButtonBox *buttonBox = new QDialogButtonBox(QDialogButtonBox::Cancel | QDialogButtonBox::Save);
    auto *l = new QVBoxLayout;
    d.setLayout(l);
    QLabel lab(i18n("Configure Project Tags"), &d);
    QListWidget list(&d);
    list.setDragEnabled(true);
    list.setDragDropMode(QAbstractItemView::InternalMove);
    l->addWidget(&lab);
    l->addWidget(&list);
    QHBoxLayout *lay = new QHBoxLayout;
    l->addLayout(lay);
    l->addWidget(buttonBox);
    QList<QColor> existingTagColors;
    int ix = 1;
    // Build list of tags
    QMap<int, QStringList> originalTags;
    list.setIconSize(QSize(16, 16));
    for (auto *action : std::as_const(m_tags)) {
        const QString color = action->data().toString();
        existingTagColors << color;
        const QString desc = action->property("tagDescription").toString();
        auto *item = new QListWidgetItem(action->icon(), desc, &list);
        item->setData(Qt::UserRole, color);
        item->setData(Qt::UserRole + 1, ix);
        originalTags.insert(ix, {QString::number(ix), color, desc});
        item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsDragEnabled);
        ix++;
    }
    Fun editItem = [&d, &list, &colors = existingTagColors, &existingTagColors]() {
        QListWidgetItem *item = list.currentItem();
        if (!item) {
            return false;
        }
        // Edit an existing tag
        QDialog d2(&d);
        d2.setWindowTitle(i18n("Edit Tag"));
        QDialogButtonBox *buttonBox2 = new QDialogButtonBox(QDialogButtonBox::Cancel | QDialogButtonBox::Ok);
        auto *l2 = new QVBoxLayout;
        d2.setLayout(l2);
        auto *l3 = new QHBoxLayout;
        KColorCombo cb;
        l3->addWidget(&cb);
        KLineEdit le;
        le.setText(item->text());
        QColor originalColor(item->data(Qt::UserRole).toString());
        colors.removeAll(originalColor);
        cb.setColor(originalColor);
        l3->addWidget(&le);
        l2->addLayout(l3);
        KMessageWidget mw;
        mw.setText(i18n("This color is already used in another tag"));
        mw.setMessageType(KMessageWidget::Warning);
        mw.setCloseButtonVisible(false);
        mw.hide();
        l2->addWidget(&mw);
        l2->addWidget(buttonBox2);
        d2.connect(buttonBox2, &QDialogButtonBox::rejected, &d2, &QDialog::reject);
        d2.connect(buttonBox2, &QDialogButtonBox::accepted, &d2, &QDialog::accept);
        connect(&le, &KLineEdit::textChanged, &d2, [buttonBox2, &le, &cb, &colors]() {
            if (le.text().isEmpty()) {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(false);
            } else {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(!colors.contains(cb.color()));
            }
        });
        connect(&cb, &KColorCombo::activated, &d2, [buttonBox2, &colors, &mw, &le](const QColor &selectedColor) {
            if (colors.contains(selectedColor)) {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(false);
                mw.animatedShow();
            } else {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(!le.text().isEmpty());
                mw.animatedHide();
            }
        });
        if (colors.contains(cb.color())) {
            buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(false);
            mw.animatedShow();
        }
        le.setFocus();
        le.selectAll();
        if (d2.exec() == QDialog::Accepted) {
            QImage img(list.iconSize(), QImage::Format_ARGB32_Premultiplied);
            img.fill(Qt::transparent);
            QIcon icon = QIcon::fromTheme(QStringLiteral("tag"));
            QPainter p(&img);
            icon.paint(&p, 0, 0, img.width(), img.height());
            p.end();
            KIconEffect::toMonochrome(img, QColor(cb.color()), QColor(cb.color()), 1);
            item->setIcon(QIcon(QPixmap::fromImage(img)));
            item->setText(le.text());
            item->setData(Qt::UserRole, cb.color());
            existingTagColors.removeAll(originalColor);
            existingTagColors << cb.color();
        }
        return true;
    };
    // set the editable triggers for the list widget
    QAction *a = KStandardAction::renameFile(this, editItem, &d);
    a->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    list.addAction(a);
    d.connect(&list, &QListWidget::itemDoubleClicked, &d, [editItem]() { editItem(); });
    QToolButton *tb = new QToolButton(&d);
    tb->setIcon(QIcon::fromTheme(QStringLiteral("edit-delete")));
    lay->addWidget(tb);
    QToolButton *tb2 = new QToolButton(&d);
    tb2->setIcon(QIcon::fromTheme(QStringLiteral("tag-new")));
    lay->addWidget(tb2);
    lay->addStretch(10);
    d.connect(tb2, &QToolButton::clicked, &d, [&d, &list, &existingTagColors]() {
        // Add a new tag
        QDialog d2(&d);
        d2.setWindowTitle(i18n("Add Tag"));
        QDialogButtonBox *buttonBox2 = new QDialogButtonBox(QDialogButtonBox::Cancel | QDialogButtonBox::Ok);
        auto *l2 = new QVBoxLayout;
        d2.setLayout(l2);
        auto *l3 = new QHBoxLayout;
        KColorCombo cb;
        l3->addWidget(&cb);
        KLineEdit le;
        le.setText(i18n("New tag"));
        l3->addWidget(&le);
        l2->addLayout(l3);
        KMessageWidget mw;
        mw.setText(i18n("This color is already used in another tag"));
        mw.setMessageType(KMessageWidget::Warning);
        mw.setCloseButtonVisible(false);
        mw.hide();
        l2->addWidget(&mw);
        l2->addWidget(buttonBox2);
        d2.connect(buttonBox2, &QDialogButtonBox::rejected, &d2, &QDialog::reject);
        d2.connect(buttonBox2, &QDialogButtonBox::accepted, &d2, &QDialog::accept);
        connect(&le, &KLineEdit::textChanged, &d2, [buttonBox2, &le, &cb, &existingTagColors]() {
            if (le.text().isEmpty()) {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(false);
            } else {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(!existingTagColors.contains(cb.color()));
            }
        });
        connect(&cb, &KColorCombo::activated, &d2, [buttonBox2, &existingTagColors, &mw, &le](const QColor &selectedColor) {
            if (existingTagColors.contains(selectedColor)) {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(false);
                mw.animatedShow();
            } else {
                buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(!le.text().isEmpty());
                mw.animatedHide();
            }
        });
        if (existingTagColors.contains(cb.color())) {
            buttonBox2->button(QDialogButtonBox::Ok)->setEnabled(false);
            mw.animatedShow();
        }
        le.setFocus();
        le.selectAll();
        if (d2.exec() == QDialog::Accepted) {
            QImage img(list.iconSize(), QImage::Format_ARGB32_Premultiplied);
            img.fill(Qt::transparent);
            QIcon icon = QIcon::fromTheme(QStringLiteral("tag"));
            QPainter p(&img);
            icon.paint(&p, 0, 0, img.width(), img.height());
            p.end();
            KIconEffect::toMonochrome(img, QColor(cb.color()), QColor(cb.color()), 1);
            auto *item = new QListWidgetItem(QIcon(QPixmap::fromImage(img)), le.text(), &list);
            item->setData(Qt::UserRole, cb.color());
            item->setData(Qt::UserRole + 1, list.count());
            item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsDragEnabled);
            existingTagColors << cb.color();
        }
    });
    d.connect(tb, &QToolButton::clicked, &d, [&list]() {
        // Delete selected tag
        auto *item = list.currentItem();
        if (item) {
            delete item;
        }
    });
    d.connect(buttonBox, &QDialogButtonBox::rejected, &d, &QDialog::reject);
    d.connect(buttonBox, &QDialogButtonBox::accepted, &d, &QDialog::accept);
    if (d.exec() != QDialog::Accepted) {
        return;
    }
    QMap<int, QStringList> newTags;
    int newIx = 1;
    for (int i = 0; i < list.count(); i++) {
        QListWidgetItem *item = list.item(i);
        if (item) {
            newTags.insert(newIx, {QString::number(item->data(Qt::UserRole + 1).toInt()), item->data(Qt::UserRole).toString(), item->text()});
            newIx++;
        }
    }
    Q_EMIT updateProjectTags(originalTags, newTags);
}
