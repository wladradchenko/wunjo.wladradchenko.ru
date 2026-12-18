/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "transitionlistwidget.hpp"
#include "../model/transitiontreemodel.hpp"
#include "core.h"
#include "mltconnection.h"
#include "transitions/transitionlist/model/transitionfilter.hpp"
#include "transitions/transitionsrepository.hpp"
#include "wunjosettings.h"

#include "dialogs/localresources.h"
#include <QDir>
#include <QStandardPaths>

TransitionListWidget::TransitionListWidget(QAction *includeList, QAction *tenBit, QObject *parent)
    : AssetListWidget(false, parent)
{
    m_model = TransitionTreeModel::construct(true, this);
    m_proxyModel = std::make_unique<TransitionFilter>(this);
    connect(m_model.get(), &AssetTreeModel::rowsInserted, this, [this]() { m_proxyModel->sort(0); });
#ifdef Q_OS_WIN
    m_python = QStandardPaths::findExecutable(QStringLiteral("python"));
#else
    m_python = QStandardPaths::findExecutable(QStringLiteral("python3"));
#endif
    auto *libraryAction = LocalResources::action(ResourceKind::Wipes, this, [this] {
        refreshLumas();
        m_model->reparseUpdatedAssets();
        generatePreviews();
    });
    initializeBrowser(includeList, tenBit, libraryAction);
    if (WunjoSettings::transitionViewAsIcon()) {
        setGridMode(true);
    }
}

TransitionListWidget::~TransitionListWidget()
{
    if (m_previewProcess) {
        disconnect(m_previewProcess.get(), nullptr, nullptr, nullptr);
        m_previewProcess->kill();
        m_previewProcess->waitForFinished();
    }
}

void TransitionListWidget::setGridMode(bool enabled)
{
    WunjoSettings::setTransitionViewAsIcon(enabled);
    if (enabled && canGenerate()) {
        const QDir folder(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/transitions/previews"));
        if (!folder.exists() || folder.isEmpty()) {
            generatePreviews();
        }
    }
}

QUrl TransitionListWidget::previewUrl(const QString &id, int type) const
{
    const QString name = type == AssetListType::LumaTransition ? QFileInfo(id).baseName() : id;
    const QString stem = QStringLiteral("transitions/previews/") + name;
    QString path = QStandardPaths::locate(QStandardPaths::AppDataLocation, stem + QStringLiteral(".webp"));
    if (path.isEmpty()) {
        path = QStandardPaths::locate(QStandardPaths::AppDataLocation, stem + QStringLiteral(".gif"));
    }
    return QUrl::fromLocalFile(path);
}

bool TransitionListWidget::isAudio(const QString &assetId) const
{
    return TransitionsRepository::get()->isAudio(assetId);
}

void TransitionListWidget::setFilterType(const QString &type)
{
    if (type == "favorites") {
        static_cast<TransitionFilter *>(m_proxyModel.get())->setFilterType(true, AssetListType::AssetType::Favorites);
    } else if (type == "transition") {
        static_cast<TransitionFilter *>(m_proxyModel.get())->setFilterType(true, AssetListType::AssetType::VideoTransition);
    } else if (type == "lumas") {
        static_cast<TransitionFilter *>(m_proxyModel.get())->setFilterType(true, AssetListType::AssetType::LumaTransition);
    } else {
        static_cast<TransitionFilter *>(m_proxyModel.get())->setFilterType(false, AssetListType::AssetType::Favorites);
    }
}

void TransitionListWidget::refreshLumas()
{
    MltConnection::refreshLumas();
}

void TransitionListWidget::generatePreviews()
{
    if (generating()) {
        return;
    }
    if (!canGenerate()) {
        Q_EMIT notice(i18n("Python interpreter not found. Please make sure Python is installed."), true, 7000);
        return;
    }
    QString scriptPath = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("scripts/generate_transition_previews.py"));
    if (scriptPath.isEmpty()) {
        const QString app = QCoreApplication::applicationDirPath();
        const QString source = qEnvironmentVariable("WUNJO_SOURCE_DIR");
        const QStringList folders{source.isEmpty() ? QString() : source + QStringLiteral("/data"), app + QStringLiteral("/../share/wunjo"), app};
        for (const auto &folder : folders) {
            const QString candidate = folder + QStringLiteral("/scripts/generate_transition_previews.py");
            if (!folder.isEmpty() && QFileInfo::exists(candidate)) {
                scriptPath = candidate;
                break;
            }
        }
    }
    if (scriptPath.isEmpty()) {
        Q_EMIT notice(i18n("Could not find the preview generation script. Please make sure it is installed correctly."), true, 7000);
        return;
    }

    const QString outputDir = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/transitions/previews");
    QDir().mkpath(outputDir);

    qDebug() << "Generating previews to:" << outputDir;

    m_previewProcess.reset(new QProcess(this));
    m_previewProcess->setProcessChannelMode(QProcess::MergedChannels);

    connect(m_previewProcess.get(), &QProcess::readyReadStandardOutput, this,
            [this]() { qDebug() << "Preview generation:" << m_previewProcess->readAllStandardOutput(); });

    connect(m_previewProcess.get(), QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, &TransitionListWidget::previewDone,
            Qt::UniqueConnection);

    connect(m_previewProcess.get(), &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            previewDone(-1, QProcess::CrashExit);
        }
    });
    QStringList args{scriptPath};
    args << QStringLiteral("--output-dir") << outputDir;
    args << QStringLiteral("--width") << QStringLiteral("176");
    args << QStringLiteral("--height") << QStringLiteral("99");
    args << QStringLiteral("--file-format") << QStringLiteral("gif");

    const QStringList lumaFolders = QStandardPaths::locateAll(QStandardPaths::AppLocalDataLocation, QStringLiteral("lumas"), QStandardPaths::LocateDirectory);
    QStringList encodedLumas;
    for (auto &l : lumaFolders) {
        encodedLumas << QUrl::toPercentEncoding(l, "{/}");
    }
    if (!lumaFolders.isEmpty()) {
        args << QStringLiteral("--luma-path") << encodedLumas.join(QLatin1Char(' '));
    }

    Q_EMIT generatingChanged();
    Q_EMIT notice(i18n("Generating transition previews. This may take a few minutes..."), false, 0);
    m_previewProcess->start(m_python, args);
}

void TransitionListWidget::previewDone(int exitCode, QProcess::ExitStatus exitStatus)
{
    m_previewProcess.release()->deleteLater();
    Q_EMIT generatingChanged();
    if (exitCode == 0 && exitStatus == QProcess::NormalExit) {
        Q_EMIT previewsReady();
        Q_EMIT notice(i18n("Transition previews have been generated successfully."), false, 5000);
    } else {
        Q_EMIT notice(i18n("Failed to generate transition previews. Check the application log for details."), true, 7000);
    }
}
