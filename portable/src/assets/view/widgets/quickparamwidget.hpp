// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#pragma once

#include "abstractparamwidget.hpp"
#include <QHash>
#include <QVariant>
#include <QUrl>


class QuickParamWidget : public AbstractParamWidget
{
public:
    QuickParamWidget(std::shared_ptr<AssetParameterModel> model, const QModelIndex &index, QObject *parent);
    void slotRefresh() override;
    void slotShowComment(bool show) override;

protected:
    void loadEditor(const QString &kind, QVariantMap properties);
    void addChoice(const QString &label, const QString &value = {}, const QUrl &image = {}, const QString &hint = {});
    void showChoices(const QString &value);
    virtual void selectChoice(int row);
    void browse(const QString &path, bool save = false);
    virtual void fileSelected(const QString &path);
    QVariantList m_choices;

private:
    void readDependencies();
    void checkDependencies(const QString &value);
    void changeSwitch(bool checked, int method);
    void refreshSwitch(const QString &value);
    void refreshList(const QString &value);
    struct Dependency {
        QString folder;
        QStringList files;
        QString message;
    };
    QHash<QString, Dependency> m_dependencies;
};
