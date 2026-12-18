/*
    SPDX-FileCopyrightText: 2021 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "quickparamwidget.hpp"
#include <QSet>

class UrlListParamWidget final : public QuickParamWidget
{
public:
    UrlListParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent);
    void slotRefresh() override;

protected:
    void selectChoice(int row) override;

private:
    enum ListType { LUMALIST, LUTLIST, MASKLIST, PLUGINSETLIST, OTHERLIST };
    void applyPluginSet(const QString &file);
    void openFile();
    void fileSelected(const QString &path) override;
    bool isValidCubeFile(const QString &path);
    void addItemsInSameFolder(const QString currentValue, QMap<QString, QString> *listValues);
    QStringList m_fileExt;
    QString m_setKind;
    ListType m_listType{OTHERLIST};
    QSet<QString> m_setThumbsTried;
};
