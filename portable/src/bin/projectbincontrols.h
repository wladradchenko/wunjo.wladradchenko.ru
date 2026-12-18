/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QAbstractListModel>
#include <QPointF>
#include <QtQml/qqmlregistration.h>

class QAction;
class MenuModel;

class ProjectBinControls final : public QAbstractListModel
{
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("Project Bin controls are owned by the editor")
    Q_PROPERTY(QString searchText READ searchText WRITE setSearchText NOTIFY searchTextChanged)
    Q_PROPERTY(MediaType mediaType READ mediaType WRITE setMediaType NOTIFY mediaTypeChanged)

public:
    enum MediaType { All, Video, Image, Audio };
    Q_ENUM(MediaType)
    enum Interaction { Command, Menu, SplitMenu };
    Q_ENUM(Interaction)

    explicit ProjectBinControls(QObject *parent);
    int rowCount(const QModelIndex &parent = {}) const override;
    QVariant data(const QModelIndex &index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

    void addControl(QAction *action, MenuModel *menu = nullptr, Interaction interaction = Command);
    Q_INVOKABLE void activate(int row, bool useMenu, const QPointF &anchor);

    QString searchText() const;
    void setSearchText(const QString &searchText);
    MediaType mediaType() const;
    void setMediaType(MediaType mediaType);

Q_SIGNALS:
    void searchTextChanged();
    void mediaTypeChanged();

private:
    enum Role { Label = Qt::UserRole, Icon, ToolTip, Available, Visible, Checkable, Checked, Mode };
    struct Control {
        QAction *action;
        MenuModel *menu;
        Interaction interaction;
    };
    QList<Control> m_controls;
    QString m_searchText;
    MediaType m_mediaType = All;
};
