/*
    SPDX-FileCopyrightText: 2023 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include <QObject>
#include <QPointer>
#include <QUrl>
#include <QVariantList>
#include <memory>

class QQuickWindow;
class QWidget;
class SubtitleModel;
class TimelineController;

class ManageSubtitles : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QUrl exportFolder READ exportFolder CONSTANT)
    Q_PROPERTY(int activeFile READ activeFile NOTIFY changed)
    Q_PROPERTY(QVariantList files READ files NOTIFY changed)
    Q_PROPERTY(QVariantList layers READ layers NOTIFY changed)
    Q_PROPERTY(QVariantList info READ info NOTIFY changed)
    Q_PROPERTY(QStringList localStyleNames READ localStyleNames NOTIFY changed)

public:
    ManageSubtitles(std::shared_ptr<SubtitleModel> model, TimelineController *controller, int activeFile, QWidget *parent);
    void exec(int initialPage);
    QUrl exportFolder() const;
    int activeFile() const;
    QVariantList files() const;
    QVariantList layers() const;
    QVariantList info() const;
    QStringList localStyleNames() const;

    Q_INVOKABLE QVariantList styles(bool global) const;
    Q_INVOKABLE QVariantList styleProperties(const QString &name, bool global) const;
    Q_INVOKABLE void selectFile(int id);
    Q_INVOKABLE void createFile(int duplicate = -1);
    Q_INVOKABLE void renameFile(int id, const QString &name);
    Q_INVOKABLE void deleteFile(int id);
    Q_INVOKABLE int createLayer(int duplicate = -1);
    Q_INVOKABLE void deleteLayer(int layer);
    Q_INVOKABLE void setLayerStyle(int layer, const QString &style);
    Q_INVOKABLE QString editStyle(const QString &name, bool global);
    Q_INVOKABLE QString duplicateStyle(const QString &name, bool global);
    Q_INVOKABLE void deleteStyle(const QString &name, bool global);
    Q_INVOKABLE QString transferLayer(int layer, int destination, bool move);
    Q_INVOKABLE QString transferStyle(const QString &name, bool global, int destination, bool move);
    Q_INVOKABLE void importFile();
    Q_INVOKABLE QString exportFile(const QUrl &url, bool ass);

Q_SIGNALS:
    void changed();

private:
    int fileRow(int id) const;
    void addFile(const QString &name, int duplicate = -1);
    bool canDeleteStyle(const QString &name, bool global) const;

    std::shared_ptr<SubtitleModel> m_model;
    QPointer<TimelineController> m_controller;
    QPointer<QWidget> m_parent;
    QPointer<QQuickWindow> m_window;
    int m_activeFile;
};
