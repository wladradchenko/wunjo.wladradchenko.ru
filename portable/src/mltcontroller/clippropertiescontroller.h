/*
SPDX-FileCopyrightText: 2015 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-FileCopyrightText: 2025 Julius Künzel <julius.kuenzel@kde.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "definitions.h"

#include <QFutureWatcher>
#include "widgets/quickpanel.h"
#include <QVariantList>

#include <mlt++/Mlt.h>

class ClipController;
class QUrl;

/** Presents a clip's producer properties and editing commands to the Clip Properties QML panel. */
class ClipPropertiesController : public QuickPanel
{
    Q_OBJECT
    Q_PROPERTY(int page READ page NOTIFY pageChanged)
    Q_PROPERTY(QVariantMap clip READ clip NOTIFY clipChanged)
    Q_PROPERTY(QVariantList fields READ fields NOTIFY fieldsChanged)
    Q_PROPERTY(QVariantList fileInfo READ fileInfo NOTIFY fileInfoChanged)
    Q_PROPERTY(QVariantList metadata READ metadata NOTIFY metadataChanged)
    Q_PROPERTY(QVariantList analyses READ analyses NOTIFY analysesChanged)
    Q_PROPERTY(QVariantList audioStreams READ audioStreams NOTIFY audioChanged)
    Q_PROPERTY(QVariantMap audioControls READ audioControls NOTIFY audioChanged)

public:
    explicit ClipPropertiesController(const QString &clipName, ClipController *controller, QObject *parent);
    Q_INVOKABLE void activatePage(int page);

    int page() const { return m_page; }
    QVariantMap clip() const;
    QVariantList fields() const { return m_fields; }
    QVariantList fileInfo() const { return m_fileInfo; }
    QVariantList metadata() const { return m_metadata; }
    QVariantList analyses() const { return m_analyses; }
    QVariantList audioStreams() const;
    QVariantMap audioControls() const;

    Q_INVOKABLE void revealFile();
    Q_INVOKABLE void transcode();
    Q_INVOKABLE void openClipEditor();
    Q_INVOKABLE void editField(const QString &key, const QVariant &value, bool enabled);
    Q_INVOKABLE QString formatTimecode(int frames) const;
    Q_INVOKABLE int parseTimecode(const QString &text) const;
    Q_INVOKABLE void toggleProxy();
    Q_INVOKABLE void removeProxy();
    Q_INVOKABLE void revealProxy();
    Q_INVOKABLE void playProxy();
    Q_INVOKABLE void copyProxyPath();
    Q_INVOKABLE void selectAudioStream(int stream);
    Q_INVOKABLE void setAudioEnabled(bool enabled);
    Q_INVOKABLE void toggleAudioStream(int stream, bool checked);
    Q_INVOKABLE void renameAudioStream(int stream, const QString &text);
    Q_INVOKABLE void setAudioEffect(const QString &effect, int value);
    Q_INVOKABLE void setAudioSync(int milliseconds);
    Q_INVOKABLE void removeAnalysis(int row);
    Q_INVOKABLE void exportAnalysis(int row, const QUrl &destination);
    Q_INVOKABLE void importAnalysis(const QUrl &source);
    Q_INVOKABLE void dragAnalysis(int row);

public Q_SLOTS:
    void slotReloadProperties();
    void slotFillAnalysisData();
    void updateStreamInfo(int streamIndex);

Q_SIGNALS:
    void pageChanged();
    void clipChanged();
    void fieldsChanged();
    void fileInfoChanged();
    void metadataChanged();
    void analysesChanged();
    void audioChanged();
    void updateClipProperties(const QString &, const QMap<QString, QString> &, const QMap<QString, QString> &);
    void seekToFrame(int frame);
    void editAnalysis(const QString &id, const QString &name, const QString &value);
    void editClip();
    void requestProxy(bool doProxy);
    void deleteProxy();
    void enableProxy(bool enabled);

private:
    void reloadProperties();
    void applyProperties(const QMap<QString, QString> &changes, const QMap<QString, QString> &previous = {});
    void buildFields();
    void fillProperties();
    void fillMetadata();
    void addMetadata(const QMap<QString, QString> &metadata);
    QList<QStringList> getVideoProperties(int streamIndex);
    QList<QStringList> getAudioProperties(int streamIndex);
    QMap<QString, QString> getMetadataMagicLantern();
    QMap<QString, QString> getMetadataExif();
    QMap<QString, QString> producerMetadata(const char *prefix) const;
    QMap<QString, QString> durationProperties(int duration) const;
    QString proxyPath() const;
    QString analysisName(int row) const;
    bool validAudioStream(int stream) const;

    ClipController *const m_controller;
    const QString m_id;
    const QString m_clipName;
    const ClipType::ProducerType m_type;
    std::shared_ptr<Mlt::Properties> m_properties;
    std::shared_ptr<Mlt::Properties> m_sourceProperties;
    QFutureWatcher<QMap<QString, QString>> m_metadataWatcher;
    QList<int> m_videoStreams;
    QVariantList m_fields;
    QVariantList m_fileInfo;
    QVariantList m_metadata;
    QVariantList m_analyses;
    int m_page{0};
    int m_activeAudioStream{-1};
    int m_activeVideoStream{-1};
    bool m_proxyEnabled{false};
    bool m_metadataLoaded{false};
    bool m_extractorStarted{false};
    bool m_reloadScheduled{false};
};
