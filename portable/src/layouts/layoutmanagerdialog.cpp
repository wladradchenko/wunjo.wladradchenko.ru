/*
SPDX-FileCopyrightText: 2012 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-FileCopyrightText: 2020 Julius Künzel <julius.kuenzel@kde.org>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/layoutmanagerdialog.h"
#include "wunjosettings.h"
#include "layouts/layoutcollection.h"
#include "layouts/layoutinfo.h"
#include <KLocalizedString>
#include <KMessageBox>
#include <KStandardGuiItem>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMessageBox>
#include <QPainter>
#include <QSaveFile>
#include <QStandardPaths>

LayoutManagerDialog::LayoutManagerDialog(QWidget *parent, LayoutCollection &layouts, const QString &currentLayoutId)
    : QDialog(parent)
    , m_previewCollection(layouts)
{
    setupUi(currentLayoutId);
}

void LayoutManagerDialog::setupUi(const QString &currentLayoutId)
{
    setWindowTitle(i18n("Manage Layouts"));
    auto *mainLayout = new QVBoxLayout(this);
    mainLayout->addWidget(new QLabel(i18n("Current Layouts"), this));

    m_listWidget = new QListWidget(this);
    m_listWidget->setAlternatingRowColors(true);
    mainLayout->addWidget(m_listWidget);

    int iconSize = style()->pixelMetric(QStyle::PM_SmallIconSize);
    qDebug() << "::: PAINTING ITEMS WITH ICON SIZE: " << iconSize;
    QIcon horizontalIcon = QIcon::fromTheme(QStringLiteral("video-television"));
    QIcon verticalIcon = QIcon::fromTheme(QStringLiteral("smartphone"));
    QPixmap pix(iconSize * 2, iconSize);
    pix.fill(Qt::transparent);
    QPainter p(&pix);
    horizontalIcon.paint(&p, QRect(0, 0, iconSize, iconSize));
    p.end();
    m_horizontalProfile = QIcon(pix);
    p.begin(&pix);
    verticalIcon.paint(&p, QRect(iconSize, 0, iconSize, iconSize));
    p.end();
    m_horizontalAndVerticalProfile = QIcon(pix);
    pix.fill(Qt::transparent);
    p.begin(&pix);
    verticalIcon.paint(&p, QRect(iconSize, 0, iconSize, iconSize));
    p.end();
    m_verticalProfile = QIcon(pix);

    m_listWidget->setIconSize(QSize(2 * iconSize, iconSize));

    // Add layouts to list
    QList<LayoutInfo> allLayouts = m_previewCollection.getAllLayouts();
    for (const LayoutInfo &layout : std::as_const(allLayouts)) {
        addLayoutItem(layout);
    }
    // Select current
    int ix = 0;
    for (int i = 0; i < m_listWidget->count(); ++i) {
        if (m_listWidget->item(i)->data(Qt::UserRole).toString() == currentLayoutId) {
            ix = i;
            break;
        }
    }
    m_listWidget->setCurrentRow(ix);

    // Buttons
    auto *buttonLayout = new QHBoxLayout;
    m_deleteButton = new QToolButton(this);
    m_deleteButton->setIcon(QIcon::fromTheme(QStringLiteral("edit-delete")));
    m_deleteButton->setAutoRaise(true);
    m_deleteButton->setToolTip(i18n("Delete the layout."));
    buttonLayout->addWidget(m_deleteButton);

    m_upButton = new QToolButton(this);
    m_upButton->setIcon(QIcon::fromTheme(QStringLiteral("go-up")));
    m_upButton->setAutoRaise(true);
    buttonLayout->addWidget(m_upButton);

    m_downButton = new QToolButton(this);
    m_downButton->setIcon(QIcon::fromTheme(QStringLiteral("go-down")));
    m_downButton->setAutoRaise(true);
    buttonLayout->addWidget(m_downButton);

    m_resetButton = new QToolButton(this);
    m_resetButton->setIcon(QIcon::fromTheme(QStringLiteral("view-refresh")));
    m_resetButton->setAutoRaise(true);
    m_resetButton->setToolTip(i18n("Reset"));
    buttonLayout->addWidget(m_resetButton);

    m_importButton = new QToolButton(this);
    m_importButton->setIcon(QIcon::fromTheme(QStringLiteral("document-import")));
    m_importButton->setAutoRaise(true);
    m_importButton->setToolTip(i18n("Import"));
    buttonLayout->addWidget(m_importButton);

    m_exportButton = new QToolButton(this);
    m_exportButton->setIcon(QIcon::fromTheme(QStringLiteral("document-export")));
    m_exportButton->setAutoRaise(true);
    m_exportButton->setToolTip(i18n("Export selected"));
    buttonLayout->addWidget(m_exportButton);

    buttonLayout->addStretch();
    mainLayout->addLayout(buttonLayout);

    m_buttonBox = new QDialogButtonBox(QDialogButtonBox::Close, this);
    mainLayout->addWidget(m_buttonBox);

    // Connections
    connect(m_buttonBox, &QDialogButtonBox::rejected, this, &QDialog::accept);
    connect(m_deleteButton, &QToolButton::clicked, this, &LayoutManagerDialog::deleteCurrentItem);
    connect(m_upButton, &QToolButton::clicked, this, &LayoutManagerDialog::moveItemUp);
    connect(m_downButton, &QToolButton::clicked, this, &LayoutManagerDialog::moveItemDown);
    connect(m_listWidget, &QListWidget::currentRowChanged, this, &LayoutManagerDialog::updateButtonStates);
    connect(m_resetButton, &QToolButton::clicked, this, &LayoutManagerDialog::resetToDefaults);
    connect(m_importButton, &QToolButton::clicked, this, &LayoutManagerDialog::importLayout);
    connect(m_exportButton, &QToolButton::clicked, this, &LayoutManagerDialog::exportLayout);
    updateButtonStates();
}

void LayoutManagerDialog::deleteCurrentItem()
{
    if (m_listWidget->currentItem()) {
        if (QMessageBox::question(this, i18n("Delete Layout"), i18n("Are you sure you want to delete the layout %1?", m_listWidget->currentItem()->text())) !=
            QMessageBox::Yes) {
            return;
        }
        const QString layoutId = m_listWidget->currentItem()->data(Qt::UserRole).toString();
        LayoutInfo info = m_previewCollection.getLayout(layoutId);
        QDir layoutsFolder(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
        if (layoutsFolder.cd(QStringLiteral("layouts"))) {
            // Process deletion
            QFileInfo path(info.path);
            if (layoutsFolder.exists(path.fileName())) {
                QFile::remove(layoutsFolder.absoluteFilePath(path.fileName()));
            }
            QFileInfo vPath(info.verticalPath);
            if (layoutsFolder.exists(vPath.fileName())) {
                QFile::remove(layoutsFolder.absoluteFilePath(vPath.fileName()));
            }
        }
        if (info.isDefault) {
            // We never delete default layouts, just set empty paths
            info.path.clear();
            info.verticalPath.clear();
            m_previewCollection.addLayout(info);
        } else {
            m_previewCollection.removeLayout(layoutId);
        }
        delete m_listWidget->currentItem();
    }
    updateButtonStates();
}

void LayoutManagerDialog::moveItemUp()
{
    int row = m_listWidget->currentRow();
    if (row > 0) {
        QListWidgetItem *item = m_listWidget->takeItem(row);
        m_listWidget->insertItem(row - 1, item);
        m_listWidget->setCurrentRow(row - 1);
    }
    updateButtonStates();
}

void LayoutManagerDialog::moveItemDown()
{
    int row = m_listWidget->currentRow();
    if (row < m_listWidget->count() - 1) {
        QListWidgetItem *item = m_listWidget->takeItem(row);
        m_listWidget->insertItem(row + 1, item);
        m_listWidget->setCurrentRow(row + 1);
    }
    updateButtonStates();
}

void LayoutManagerDialog::resetToDefaults()
{
    if (QMessageBox::question(this, i18n("Reset Layouts"),
                              i18n("Are you sure you want to reset all layouts to the default set? This will remove all custom layouts.")) ==
        QMessageBox::Yes) {
        m_previewCollection.resetDefaultLayouts();
        // Reset and reload list
        m_listWidget->clear();
        // Add layouts to list
        QList<LayoutInfo> allLayouts = m_previewCollection.getAllLayouts();
        for (const LayoutInfo &layout : std::as_const(allLayouts)) {
            addLayoutItem(layout);
        }
        updateButtonStates();
    }
}

namespace {
QString writeLayoutFile(const QString &path, const QByteArray &data)
{
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit()) {
        return i18n("Could not write %1.\n%2", path, file.errorString());
    }
    return {};
}
} // namespace

void LayoutManagerDialog::importLayout()
{
    const QString fileName = QFileDialog::getOpenFileName(this, i18n("Import Layout"), QString(), i18n("Wunjo Layout (*.json)"));
    if (fileName.isEmpty()) {
        return;
    }

    QFile srcFile(fileName);
    if (!srcFile.open(QIODevice::ReadOnly)) {
        QMessageBox::critical(this, i18n("Import Layout"), i18n("Could not read %1.\n%2", fileName, srcFile.errorString()));
        return;
    }
    const QByteArray data = srcFile.readAll();
    if (srcFile.error() != QFileDevice::NoError) {
        QMessageBox::critical(this, i18n("Import Layout"), i18n("Could not read %1.\n%2", fileName, srcFile.errorString()));
        return;
    }
    srcFile.close();

    QJsonParseError parseError;
    QJsonObject document = QJsonDocument::fromJson(data, &parseError).object();
    if (parseError.error != QJsonParseError::NoError) {
        QMessageBox::critical(this, i18n("Import Layout"), i18n("Invalid JSON in %1.\n%2", fileName, parseError.errorString()));
        return;
    }
    QJsonArray metadata = document.value(QStringLiteral("wunjoInfo")).toArray();
    if (metadata.isEmpty() || !metadata.first().isObject() || !document.value(QStringLiteral("serializationVersion")).isDouble()
        || !document.value(QStringLiteral("allDockWidgets")).isArray() || document.value(QStringLiteral("mainWindows")).toArray().isEmpty()) {
        QMessageBox::critical(this, i18n("Import Layout"), i18n("%1 is not a Wunjo layout.", fileName));
        return;
    }

    const QFileInfo fileInfo(fileName);
    const QLatin1StringView verticalSuffix("_vertical");
    QString suggestedName = fileInfo.completeBaseName();
    const bool hasVerticalSuffix = suggestedName.endsWith(verticalSuffix);
    if (hasVerticalSuffix) {
        suggestedName.chop(verticalSuffix.size());
    }
    QJsonObject description = metadata.first().toObject();
    const bool isVertical = description.value(QStringLiteral("vertical")).toBool(hasVerticalSuffix);
    const QString layoutName = QInputDialog::getText(this, i18n("Import Layout"), i18n("Layout name:"), QLineEdit::Normal, suggestedName).trimmed();
    if (layoutName.isEmpty()) {
        return;
    }
    if (layoutName.contains(QLatin1Char('/')) || layoutName.contains(QLatin1Char('\\')) || layoutName == QLatin1String(".")
        || layoutName == QLatin1String("..")) {
        QMessageBox::critical(this, i18n("Import Layout"), i18n("Invalid layout name: %1", layoutName));
        return;
    }

    const QDir layoutsFolder(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/layouts"));
    if (fileInfo.dir().canonicalPath() == layoutsFolder.canonicalPath()) {
        KMessageBox::information(this, i18n("Selected layout is already imported"));
        return;
    }
    if (!QDir().mkpath(layoutsFolder.absolutePath())) {
        QMessageBox::critical(this, i18n("Import Layout"), i18n("Could not create the layouts folder %1.", layoutsFolder.absolutePath()));
        return;
    }
    LayoutInfo info = m_previewCollection.hasLayout(layoutName) ? m_previewCollection.getLayout(layoutName) : LayoutInfo(layoutName, layoutName);
    const QString newFile = layoutsFolder.absoluteFilePath(layoutName + (isVertical ? QStringLiteral("_vertical.json") : QStringLiteral(".json")));
    const QFileInfo destFile(newFile);
    if (destFile.exists() || destFile.isSymLink()) {
        if (KMessageBox::questionTwoActions(this, i18n("The layout %1 already exists. Do you want to replace it?", layoutName), {},
                                            KStandardGuiItem::overwrite(), KStandardGuiItem::cancel()) != KMessageBox::PrimaryAction) {
            return;
        }
    }

    // The layout scanner reads this metadata when the dialog closes and after a restart.
    description.insert(QStringLiteral("id"), info.internalId);
    description.insert(QStringLiteral("displayName"), info.displayName);
    description.insert(QStringLiteral("vertical"), isVertical);
    description.insert(QStringLiteral("default"), info.isDefault);
    metadata.replace(0, description);
    document.insert(QStringLiteral("wunjoInfo"), metadata);
    const QString error = writeLayoutFile(newFile, QJsonDocument(document).toJson());
    if (!error.isEmpty()) {
        QMessageBox::critical(this, i18n("Import Layout"), error);
        return;
    }

    if (isVertical) {
        info.verticalPath = newFile;
    } else {
        info.path = newFile;
    }
    m_previewCollection.addLayout(info);
    for (int row = 0; row < m_listWidget->count(); ++row) {
        if (m_listWidget->item(row)->data(Qt::UserRole).toString() == info.internalId) {
            delete m_listWidget->takeItem(row);
            addLayoutItem(info, row);
            m_listWidget->setCurrentRow(row);
            return;
        }
    }
    addLayoutItem(info);
    m_listWidget->setCurrentRow(m_listWidget->count() - 1);
}

void LayoutManagerDialog::exportLayout()
{
    if (!m_listWidget->currentItem()) {
        QMessageBox::warning(this, i18n("Export Layout"), i18n("No layout selected."));
        return;
    }

    const QString layoutId = m_listWidget->currentItem()->data(Qt::UserRole).toString();
    const LayoutInfo layout = m_previewCollection.getLayout(layoutId);
    if (!layout.isValid()) {
        QMessageBox::warning(this, i18n("Export Layout"), i18n("Cannot find layout file for %1.", layoutId));
        return;
    }
    QFileDialog dialog(this, i18n("Export Layout"), QString(), i18n("Wunjo Layout (*.json)"));
    dialog.setAcceptMode(QFileDialog::AcceptSave);
    dialog.setDefaultSuffix(QStringLiteral("json"));
    dialog.setOption(QFileDialog::DontConfirmOverwrite);
    dialog.selectFile(layoutId + (layout.hasHorizontalData() ? QStringLiteral(".json") : QStringLiteral("_vertical.json")));
    if (dialog.exec() != QDialog::Accepted) {
        return;
    }
    const QFileInfo target(dialog.selectedFiles().constFirst());
    QList<QPair<QString, QString>> exports;
    if (layout.hasHorizontalData()) {
        exports.append({layout.path, target.absoluteFilePath()});
    }
    if (layout.hasVerticalData()) {
        const QString destination = layout.hasHorizontalData()
            ? target.dir().absoluteFilePath(target.completeBaseName() + QStringLiteral("_vertical.json"))
            : target.absoluteFilePath();
        exports.append({layout.verticalPath, destination});
    }

    QStringList existingFiles;
    for (const auto &[source, destination] : std::as_const(exports)) {
        const QFileInfo info(destination);
        if (info.exists() || info.isSymLink()) {
            existingFiles.append(destination);
        }
    }
    if (!existingFiles.isEmpty()
        && KMessageBox::warningContinueCancelList(this, i18n("Do you want to overwrite these layout files?"), existingFiles, i18n("Export Layout"),
                                                   KStandardGuiItem::overwrite()) != KMessageBox::Continue) {
        return;
    }

    // Read both sources before overwriting anything. A destination can be the other variant's source.
    QStringList errors;
    QList<QPair<QString, QByteArray>> pendingWrites;
    for (const auto &[source, destination] : std::as_const(exports)) {
        QFile input(source);
        if (input.open(QIODevice::ReadOnly)) {
            QByteArray data = input.readAll();
            if (input.error() == QFileDevice::NoError) {
                pendingWrites.append({destination, std::move(data)});
                continue;
            }
        }
        errors.append(i18n("Could not read %1 for export to %2.\n%3", source, destination, input.errorString()));
    }
    QStringList saved;
    for (const auto &[destination, data] : std::as_const(pendingWrites)) {
        const QString error = writeLayoutFile(destination, data);
        if (error.isEmpty()) {
            saved.append(destination);
        } else {
            errors.append(error);
        }
    }
    if (errors.isEmpty()) {
        QMessageBox::information(this, i18n("Export Layout"), i18n("Layout exported successfully."));
    } else if (saved.isEmpty()) {
        KMessageBox::errorList(this, i18n("Could not export the layout."), errors, i18n("Export Layout"));
    } else {
        KMessageBox::errorList(this, i18n("Exported %1. The other layout file could not be exported.", saved.constFirst()), errors, i18n("Export Layout"));
    }
}

void LayoutManagerDialog::addLayoutItem(const LayoutInfo &layout, int row)
{
    if (!layout.isValid()) {
        // Don't show items with no path
        return;
    }
    QIcon icon;
    QString toolTip;
    if (layout.hasHorizontalData()) {
        if (layout.hasVerticalData()) {
            icon = m_horizontalAndVerticalProfile;
            toolTip = i18nc("@info:tooltip", "This layout contains horizontal and vertical profiles");
        } else {
            icon = m_horizontalProfile;
            toolTip = i18nc("@info:tooltip", "This layout contains a horizontal profile");
        }
    } else {
        icon = m_verticalProfile;
        toolTip = i18nc("@info:tooltip", "This layout contains a vertical profile");
    }
    auto *item = new QListWidgetItem(icon, layout.displayName);
    m_listWidget->insertItem(row < 0 ? m_listWidget->count() : row, item);
    item->setData(Qt::UserRole, layout.internalId);
    item->setToolTip(toolTip);
    /*if (!layout.isKDDockWidgetsLayout()) {
        item->setIcon(QIcon::fromTheme("dialog-warning"));
        item->setToolTip(i18n("This layout uses an old and unsupported format, should be removed and recreated"));
    }*/
    item->setFlags(Qt::ItemIsEditable | Qt::ItemIsEnabled | Qt::ItemIsSelectable);
}

void LayoutManagerDialog::updateButtonStates()
{
    int row = m_listWidget->currentRow();
    m_upButton->setEnabled(row > 0);
    m_downButton->setEnabled(row >= 0 && row < m_listWidget->count() - 1);
    m_deleteButton->setEnabled(row >= 0);
    m_exportButton->setEnabled(row >= 0);
}

void LayoutManagerDialog::updateOrder()
{
    QStringList newOrder;
    for (int i = 0; i < m_listWidget->count(); ++i) {
        QListWidgetItem *item = m_listWidget->item(i);
        QString layoutId = item->data(Qt::UserRole).toString();
        QString displayName = item->text();
        LayoutInfo info = m_previewCollection.getLayout(layoutId);
        if (info.isValid()) {
            if (info.displayName != displayName) {
                info.displayName = displayName;
                m_previewCollection.addLayout(info);
            }
        }
        newOrder.append(layoutId);
    }
    qDebug() << "::: UPDATING LAYOUTS ORDER TO: " << newOrder;
    WunjoSettings::setLayoutsOrder(newOrder);
}

QString LayoutManagerDialog::getSelectedLayoutId() const
{
    if (m_listWidget->currentItem()) {
        return m_listWidget->currentItem()->data(Qt::UserRole).toString();
    }
    return QString();
}
