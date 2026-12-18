/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "assets/assetlist/view/assetlistwidget.hpp"
#include <QProcess>

class TransitionListWidget : public AssetListWidget
{
    Q_OBJECT
    Q_PROPERTY(bool canGenerate READ canGenerate CONSTANT)
    Q_PROPERTY(bool generating READ generating NOTIFY generatingChanged)

public:
    TransitionListWidget(QAction *includeList, QAction *tenBit, QObject *parent = nullptr);
    ~TransitionListWidget() override;
    void setFilterType(const QString &type) override;
    void refreshLumas();
    Q_INVOKABLE void setGridMode(bool enabled);
    Q_INVOKABLE void generatePreviews();
    Q_INVOKABLE QUrl previewUrl(const QString &id, int type) const;

Q_SIGNALS:
    void generatingChanged();
    void previewsReady();

private:
    bool isAudio(const QString &assetId) const override;
    bool canGenerate() const { return !m_python.isEmpty(); }
    bool generating() const { return bool(m_previewProcess); }
    void previewDone(int exitCode, QProcess::ExitStatus exitStatus);
    QString m_python;
    std::unique_ptr<QProcess> m_previewProcess;
};
