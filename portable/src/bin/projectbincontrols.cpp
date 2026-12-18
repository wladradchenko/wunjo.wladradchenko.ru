/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "projectbincontrols.h"
#include "widgets/quickmenu.h"
#include "widgets/quickpanel.h"

#include <QAction>
#include "widgets/menumodel.h"

ProjectBinControls::ProjectBinControls(QObject *parent)
    : QAbstractListModel(parent)
{
}

int ProjectBinControls::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : m_controls.size();
}

QVariant ProjectBinControls::data(const QModelIndex &index, int role) const
{
    if (!checkIndex(index, CheckIndexOption::IndexIsValid)) {
        return {};
    }
    const auto &control = m_controls.at(index.row());
    const auto *action = control.action;
    switch (role) {
    case Label:
        return action->text();
    case Icon:
        return action->icon().name();
    case ToolTip:
        return action->toolTip();
    case Available:
        return action->isEnabled();
    case Visible:
        return action->isVisible();
    case Checkable:
        return action->isCheckable();
    case Checked:
        return action->isChecked();
    case Mode:
        return int(control.interaction);
    default:
        return {};
    }
}

QHash<int, QByteArray> ProjectBinControls::roleNames() const
{
    return {{Label, "label"}, {Icon, "iconName"}, {ToolTip, "hint"}, {Available, "available"},
            {Visible, "shown"}, {Checkable, "toggle"}, {Checked, "on"}, {Mode, "interaction"}};
}

void ProjectBinControls::addControl(QAction *action, MenuModel *menu, Interaction interaction)
{
    const int row = m_controls.size();
    beginInsertRows({}, row, row);
    m_controls.append({action, menu, interaction});
    endInsertRows();
    connect(action, &QAction::changed, this, [this, row] {
        const auto changedIndex = index(row, 0);
        Q_EMIT dataChanged(changedIndex, changedIndex);
    });
}

void ProjectBinControls::activate(int row, bool useMenu, const QPointF &anchor)
{
    if (row < 0 || row >= m_controls.size()) {
        return;
    }
    const auto &control = m_controls.at(row);
    if (!control.action->isEnabled() || !control.action->isVisible()) {
        return;
    }
    if (control.menu && (control.interaction == Menu || useMenu)) {
        auto *panel = qobject_cast<QuickPanel *>(parent());
        QuickMenu::popup(control.menu, panel ? panel->rootObject() : nullptr, anchor);
    } else {
        QMetaObject::invokeMethod(control.action, &QAction::trigger, Qt::QueuedConnection);
    }
}

QString ProjectBinControls::searchText() const
{
    return m_searchText;
}

void ProjectBinControls::setSearchText(const QString &searchText)
{
    if (m_searchText != searchText) {
        m_searchText = searchText;
        Q_EMIT searchTextChanged();
    }
}

ProjectBinControls::MediaType ProjectBinControls::mediaType() const
{
    return m_mediaType;
}

void ProjectBinControls::setMediaType(MediaType mediaType)
{
    if (m_mediaType != mediaType) {
        m_mediaType = mediaType;
        Q_EMIT mediaTypeChanged();
    }
}
