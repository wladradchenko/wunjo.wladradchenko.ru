/*
SPDX-FileCopyrightText: 2015 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-FileCopyrightText: 2025 Julius Künzel <julius.kuenzel@kde.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "clippropertiescontroller.h"
#include "bin/bin.h"
#include "bin/projectclip.h"
#include "clipcontroller.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "profiles/profilerepository.hpp"
#include "project/transcodeseek.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KFileMetaData/ExtractionResult>
#include <KFileMetaData/Extractor>
#include <KFileMetaData/ExtractorCollection>
#include <KFileMetaData/PropertyInfo>
#include <KIO/Global>
#include <KLocalizedString>
#include <KSharedConfig>

#include <QClipboard>
#include <QColor>
#include <QDesktopServices>
#include <QDrag>
#include <QFile>
#include <QFileInfo>
#include <QMimeData>
#include <QMimeDatabase>
#include <QProcess>
#include <QStandardPaths>
#include <QTimer>
#include <QUrl>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>

namespace {
class ExtractionResult : public KFileMetaData::ExtractionResult
{
public:
    ExtractionResult(const QString &filename, const QString &mimetype, QMap<QString, QString> *results)
        : KFileMetaData::ExtractionResult(filename, mimetype, KFileMetaData::ExtractionResult::ExtractMetaData)
        , m_results(results)
    {
    }

    void append(const QString & /*text*/) override {}

    void addType(KFileMetaData::Type::Type /*type*/) override {}

    void add(KFileMetaData::Property::Property property, const QVariant &value) override
    {
        bool decode = false;
        switch (property) {
        case KFileMetaData::Property::Manufacturer:
        case KFileMetaData::Property::Model:
        case KFileMetaData::Property::ImageDateTime:
        case KFileMetaData::Property::BitRate:
        case KFileMetaData::Property::TrackNumber:
        case KFileMetaData::Property::ReleaseYear:
        case KFileMetaData::Property::Composer:
        case KFileMetaData::Property::Genre:
        case KFileMetaData::Property::Artist:
        case KFileMetaData::Property::Album:
        case KFileMetaData::Property::Title:
        case KFileMetaData::Property::Comment:
        case KFileMetaData::Property::Copyright:
        case KFileMetaData::Property::PhotoFocalLength:
        case KFileMetaData::Property::PhotoExposureTime:
        case KFileMetaData::Property::PhotoFNumber:
        case KFileMetaData::Property::PhotoApertureValue:
        case KFileMetaData::Property::PhotoWhiteBalance:
        case KFileMetaData::Property::PhotoGpsLatitude:
        case KFileMetaData::Property::PhotoGpsLongitude:
            decode = true;
            break;
        default:
            break;
        }
        if (decode) {
            KFileMetaData::PropertyInfo info(property);
            QString stringValue;
            if (info.valueType() == QMetaType::Type::QDateTime) {
                QLocale locale;
                stringValue = locale.toDateTime(value.toString(), QLocale::ShortFormat).toString();
            } else if (info.valueType() == QMetaType::Type::Int) {
                int val = value.toInt();
                if (property == KFileMetaData::Property::BitRate) {
                    // Adjust unit for bitrate
                    stringValue = QString::number(val / 1000) + QLatin1Char(' ') + i18nc("Kilobytes per seconds", "kb/s");
                } else {
                    stringValue = QString::number(val);
                }
            } else if (info.valueType() == QMetaType::Type::Double) {
                stringValue = QString::number(value.toDouble());
            } else {
                stringValue = value.toString();
            }
            if (!stringValue.isEmpty()) {
                m_results->insert(info.displayName() + QLatin1Char(':'), stringValue);
            }
        }
    }

private:
    QMap<QString, QString> *m_results;
    Q_DISABLE_COPY(ExtractionResult)
};

QVariantMap propertyRow(const QString &label, const QString &value)
{
    return {{QStringLiteral("label"), label}, {QStringLiteral("value"), value}};
}

QVariantList propertyRows(const QMap<QString, QString> &properties)
{
    QVariantList rows;
    for (auto it = properties.cbegin(); it != properties.cend(); ++it) {
        rows.append(propertyRow(it.key(), it.value()));
    }
    return rows;
}

QMap<QString, QString> extractFileInfo(const QString &url)
{
    KFileMetaData::ExtractorCollection collection;
    const auto mimeType = QMimeDatabase().mimeTypeForFile(url).name();
    QMap<QString, QString> properties;
    for (auto *extractor : collection.fetchExtractors(mimeType)) {
        ExtractionResult result(url, mimeType, &properties);
        extractor->extract(&result);
    }
    return properties;
}
} // namespace

ClipPropertiesController::ClipPropertiesController(const QString &clipName, ClipController *controller, QWidget *parent)
    : QQuickWidget(Core::sharedQmlEngine(), parent)
    , m_controller(controller)
    , m_id(controller->binId())
    , m_clipName(clipName)
    , m_type(controller->clipType())
    , m_proxyEnabled(pCore->currentDoc()->useProxy())
{
    setResizeMode(SizeRootObjectToView);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Expanding);
    setFocusPolicy(Qt::StrongFocus);
    connect(this, &ClipPropertiesController::enableProxy, this, [this](bool enabled) {
        m_proxyEnabled = enabled;
        Q_EMIT clipChanged();
    });
    connect(&m_metadataWatcher, &QFutureWatcherBase::finished, this, [this] { addMetadata(m_metadataWatcher.result()); });
    connect(pCore.get(), &Core::updateProjectTimecode, this, &ClipPropertiesController::slotReloadProperties);

    m_page = qBound(m_type == ClipType::Color ? 1 : 0, WunjoSettings::properties_panel_page(), 4);
    reloadProperties();
    slotFillAnalysisData();
    if (m_page == 3) {
        fillMetadata();
    }
    setInitialProperties({{QStringLiteral("controller"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ClipProperties"));
}

void ClipPropertiesController::activatePage(int page)
{
    if (page < (m_type == ClipType::Color ? 1 : 0) || page > 4 || m_page == page) {
        return;
    }
    m_page = page;
    WunjoSettings::setProperties_panel_page(page);
    if (page == 3 && !m_metadataLoaded) {
        fillMetadata();
    }
    Q_EMIT pageChanged();
}

QVariantMap ClipPropertiesController::clip() const
{
    const QString path = m_type == ClipType::Color || m_type == ClipType::Timeline ? QString() : m_controller->clipUrl();
    const QString name = m_controller->getProducerProperty(QStringLiteral("wunjo:clipname"));
    const QString proxy = proxyPath();
    const bool proxyReady = !proxy.isEmpty() && QFileInfo(proxy).fileName() == QFileInfo(m_properties->get("resource")).fileName();
    QString proxyCodec;
    if (proxyReady) {
        proxyCodec = m_properties->property_exists("video_index")
            ? QString::fromUtf8(m_properties->get(QStringLiteral("meta.media.%1.codec.name").arg(m_properties->get_int("video_index")).toUtf8().constData()))
            : i18n("Image");
    }
    return {
        {QStringLiteral("name"), name.isEmpty() ? m_clipName : name},
        {QStringLiteral("path"), path},
        {QStringLiteral("fileInfoAvailable"), m_type != ClipType::Color},
        {QStringLiteral("editable"), m_type == ClipType::Text || m_type == ClipType::SlideShow || m_type == ClipType::TextTemplate},
        {QStringLiteral("variableRate"), (m_type == ClipType::AV || m_type == ClipType::Video) && m_properties->get_int("meta.media.variable_frame_rate") != 0},
        {QStringLiteral("proxyAvailable"), m_controller->supportsProxy()},
        {QStringLiteral("proxyEnabled"), m_proxyEnabled},
        {QStringLiteral("proxyState"), proxyReady ? Qt::Checked : proxy.isEmpty() ? Qt::Unchecked : Qt::PartiallyChecked},
        {QStringLiteral("proxyCodec"), proxyCodec},
        {QStringLiteral("proxyPath"), proxy},
        {QStringLiteral("analysisDirectory"), QUrl::fromLocalFile(QFileInfo(m_controller->clipUrl()).absolutePath())},
    };
}

void ClipPropertiesController::slotReloadProperties()
{
    if (!m_reloadScheduled) {
        m_reloadScheduled = true;
        QTimer::singleShot(0, this, &ClipPropertiesController::reloadProperties);
    }
}

void ClipPropertiesController::reloadProperties()
{
    m_reloadScheduled = false;
    m_properties = std::make_shared<Mlt::Properties>(m_controller->properties());
    m_sourceProperties = std::make_shared<Mlt::Properties>();
    m_controller->mirrorOriginalProperties(m_sourceProperties);
    fillProperties();
    buildFields();
    Q_EMIT clipChanged();
    Q_EMIT fieldsChanged();
    Q_EMIT audioChanged();
}

void ClipPropertiesController::applyProperties(const QMap<QString, QString> &changes, const QMap<QString, QString> &previous)
{
    QMap<QString, QString> before;
    QMap<QString, QString> after;
    for (auto it = changes.cbegin(); it != changes.cend(); ++it) {
        const QString value = previous.contains(it.key()) ? previous.value(it.key()) : QString::fromUtf8(m_properties->get(it.key().toUtf8().constData()));
        if (value != it.value()) {
            before.insert(it.key(), value);
            after.insert(it.key(), it.value());
        }
    }
    if (!after.isEmpty()) {
        slotReloadProperties();
        Q_EMIT updateClipProperties(m_id, before, after);
    }
}

void ClipPropertiesController::revealFile()
{
    const auto url = m_controller->clipUrl();
    if (!clip().value(QStringLiteral("path")).toString().isEmpty()) {
        pCore->highlightFileInExplorer({QUrl::fromLocalFile(url)});
    }
}

void ClipPropertiesController::transcode()
{
    QMetaObject::invokeMethod(pCore->bin(), "requestTranscoding", Qt::QueuedConnection, Q_ARG(QString, m_id),
                              Q_ARG(TranscodeSeek::TranscodeInfo, TranscodeSeek::TranscodeInfo()), Q_ARG(bool, false), Q_ARG(QString, QString()),
                              Q_ARG(QString, QString()));
}

void ClipPropertiesController::openClipEditor()
{
    Q_EMIT editClip();
}

QString ClipPropertiesController::formatTimecode(int frames) const
{
    return WunjoSettings::frametimecode() ? QString::number(frames) : pCore->timecode().getTimecodeFromFrames(frames);
}

int ClipPropertiesController::parseTimecode(const QString &text) const
{
    bool numeric;
    const auto frames = text.toInt(&numeric);
    return qMax(0, numeric ? frames : pCore->timecode().getFrameCount(text));
}

QString ClipPropertiesController::proxyPath() const
{
    const auto proxy = QString::fromUtf8(m_properties->get("wunjo:proxy"));
    return proxy.size() > 2 ? proxy : QString();
}

void ClipPropertiesController::toggleProxy()
{
    if (m_proxyEnabled && m_controller->supportsProxy()) {
        slotReloadProperties();
        Q_EMIT requestProxy(proxyPath().isEmpty());
    }
}

void ClipPropertiesController::removeProxy()
{
    if (!proxyPath().isEmpty()) {
        slotReloadProperties();
        Q_EMIT deleteProxy();
    }
}

void ClipPropertiesController::revealProxy()
{
    const auto path = proxyPath();
    if (!path.isEmpty()) {
        pCore->highlightFileInExplorer({QUrl::fromLocalFile(path)});
    }
}

void ClipPropertiesController::playProxy()
{
    const auto path = proxyPath();
    if (!path.isEmpty()) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(path));
    }
}

void ClipPropertiesController::copyProxyPath()
{
    QGuiApplication::clipboard()->setText(proxyPath());
}

void ClipPropertiesController::buildFields()
{
    m_fields.clear();
    const auto addField = [this](const QString &key, const QString &label, const QString &type, const QVariant &value, QVariantMap attributes = {}) {
        attributes.insert(QStringLiteral("key"), key);
        attributes.insert(QStringLiteral("label"), label);
        attributes.insert(QStringLiteral("type"), type);
        attributes.insert(QStringLiteral("value"), value);
        m_fields.append(attributes);
    };
    const auto overrideState = [this](const char *key) {
        return QVariantMap{{QStringLiteral("overridable"), true}, {QStringLiteral("checked"), m_properties->property_exists(key) != 0}};
    };
    const auto addChoice = [&](const char *key, const QString &label, const QMap<int, QString> &choices, int defaultValue) {
        QVariantList options;
        for (auto it = choices.cbegin(); it != choices.cend(); ++it) {
            options.append(QVariantMap{{QStringLiteral("label"), it.value()}, {QStringLiteral("value"), it.key()}});
        }
        auto attrs = overrideState(key);
        attrs.insert(QStringLiteral("options"), options);
        const int value = attrs.value(QStringLiteral("checked")).toBool() ? m_properties->get_int(key) : defaultValue;
        addField(QString::fromLatin1(key), label, QStringLiteral("choice"), choices.contains(value) ? value : choices.firstKey(), attrs);
    };

    if (m_type == ClipType::Timeline) {
        const QString key = QStringLiteral("wunjo:sequenceproperties.timecodeOffset");
        const QUuid uuid(m_properties->get("wunjo:uuid"));
        addField(key, i18n("Timecode Offset:"), QStringLiteral("timecode"), pCore->currentDoc()->getSequenceProperty(uuid, key).toInt());
    }

    if (m_type == ClipType::Color || m_type == ClipType::Image || m_type == ClipType::AV || m_type == ClipType::Video || m_type == ClipType::TextTemplate) {
        const int defaultDuration = m_properties->time_to_frames(m_properties->get("wunjo:duration"));
        const int duration = defaultDuration > 0 ? defaultDuration : m_properties->get_int("length");
        addField(QStringLiteral("force_duration"), i18n("Duration:"), QStringLiteral("timecode"), duration,
                 {{QStringLiteral("overridable"), true},
                  {QStringLiteral("checked"), m_properties->time_to_frames(m_properties->get("wunjo:original_length")) > 0}});
    }
    if (m_type == ClipType::Image) {
        addField(QStringLiteral("disable_exif"), i18n("Disable autorotate"), QStringLiteral("toggle"), m_properties->get_int("disable_exif") == 1);
    } else if (m_type == ClipType::TextTemplate) {
        addField(QStringLiteral("templatetext"), i18n("Enter template text here"), QStringLiteral("text"),
                 QString::fromUtf8(m_properties->get("templatetext")));
    } else if (m_type == ClipType::Color) {
        const auto color = m_properties->get_color("resource");
        addField(QStringLiteral("resource"), i18n("Color"), QStringLiteral("color"), QColor::fromRgb(color.r, color.g, color.b));
    }

    if (m_type == ClipType::AV || m_type == ClipType::Video || m_type == ClipType::Image) {
        const auto ratio = m_properties->get_double("force_aspect_ratio");
        int numerator = m_sourceProperties->get_int("meta.media.sample_aspect_num");
        int denominator = m_sourceProperties->get_int("meta.media.sample_aspect_den");
        if (ratio > 0.) {
            numerator = qRound(ratio * 1000);
            denominator = 1000;
            const int divisor = std::gcd(numerator, denominator);
            numerator /= divisor;
            denominator /= divisor;
        } else if (denominator <= 0) {
            numerator = denominator = 1;
        }
        addField(QStringLiteral("force_aspect_ratio"), i18n("Pixel aspect ratio:"), QStringLiteral("ratio"), QVariantList{numerator, denominator},
                 {{QStringLiteral("overridable"), true}, {QStringLiteral("checked"), ratio > 0.}});
    }
    if (m_controller->supportsProxy()) {
        addField(QStringLiteral("wunjo:proxy"), i18n("Proxy clip"), QStringLiteral("proxy"), {});
    }

    if (m_type != ClipType::AV && m_type != ClipType::Video) {
        return;
    }

    const double forcedFps = m_properties->get_double("force_fps");
    addField(QStringLiteral("force_fps"), i18n("Frame rate:"), QStringLiteral("decimal"),
             forcedFps > 0. ? forcedFps : m_controller->originalFps(), overrideState("force_fps"));
    addChoice("force_progressive", i18n("Scanning:"), {{0, i18n("Interlaced")}, {1, i18n("Progressive")}},
              m_sourceProperties->get_int("meta.media.progressive"));
    addChoice("force_tff", i18n("Field order:"), {{0, i18n("Bottom First")}, {1, i18n("Top First")}},
              m_sourceProperties->get_int("meta.media.top_field_first"));

    const int sourceVideo = m_sourceProperties->get_int("video_index");
    const QString rotateKey = QStringLiteral("meta.media.%1.codec.rotate").arg(sourceVideo);
    const int defaultRotation = m_sourceProperties->get_int(rotateKey.toUtf8().constData());
    QMap<int, QString> rotations;
    for (int degrees : {0, 90, 180, 270}) {
        const QString label = QStringLiteral("%1°").arg(degrees);
        rotations.insert(degrees, degrees == defaultRotation ? i18n("%1 (default)", label) : label);
    }
    addChoice("rotate", i18n("Rotate:"), rotations, defaultRotation);

    if (!m_videoStreams.isEmpty()) {
        const int videoStream = m_properties->get_int("video_index");
        if (m_videoStreams.contains(videoStream)) {
            m_activeVideoStream = videoStream;
        } else if (!m_videoStreams.contains(m_activeVideoStream)) {
            m_activeVideoStream = m_videoStreams.first();
        }
        QVariantList streams;
        for (int i = 0; i < m_videoStreams.size(); ++i) {
            streams.append(QVariantMap{{QStringLiteral("label"), i18n("Video stream %1", i + 1)}, {QStringLiteral("value"), m_videoStreams.at(i)}});
        }
        addField(QStringLiteral("video_index"), i18n("Video stream"), QStringLiteral("video"), m_activeVideoStream,
                 {{QStringLiteral("options"), streams}, {QStringLiteral("checked"), videoStream >= 0}});
    }
    QMap<int, QString> colorspaces;
    for (int code : {170, 240, 470, 601, 709, 2020}) {
        colorspaces.insert(code, ProfileRepository::getColorspaceDescription(code));
    }
    addChoice("force_colorspace", i18n("Color space:"), colorspaces, m_sourceProperties->get_int("meta.media.colorspace"));
    addChoice("color_range", i18n("Color range:"), {{1, i18n("Broadcast limited (MPEG)")}, {2, i18n("Full (JPEG)")}},
              m_controller->isFullRange() ? 2 : 1);
}

QMap<QString, QString> ClipPropertiesController::durationProperties(int duration) const
{
    const QString length = QString::fromUtf8(m_properties->frames_to_time(duration));
    QMap<QString, QString> changes;
    const bool hasDefaultDuration = m_properties->time_to_frames(m_properties->get("wunjo:duration")) > 0;
    if (hasDefaultDuration) {
        changes.insert(QStringLiteral("wunjo:duration"), length);
    }
    if (!hasDefaultDuration || duration > m_properties->get_int("length")) {
        changes.insert(QStringLiteral("length"), length);
        changes.insert(QStringLiteral("out"), QString::fromUtf8(m_properties->frames_to_time(duration - 1)));
    }
    return changes;
}

void ClipPropertiesController::editField(const QString &key, const QVariant &value, bool enabled)
{
    const auto item = std::find_if(m_fields.cbegin(), m_fields.cend(), [&key](const QVariant &field) {
        return field.toMap().value(QStringLiteral("key")).toString() == key;
    });
    if (item == m_fields.cend()) {
        return;
    }
    const auto field = item->toMap();
    const auto type = field.value(QStringLiteral("type")).toString();

    if (key == QLatin1String("force_duration")) {
        const QString originalKey = QStringLiteral("wunjo:original_length");
        const int original = m_properties->time_to_frames(m_properties->get("wunjo:original_length"));
        const int current = field.value(QStringLiteral("value")).toInt();
        if (!enabled && original > 0) {
            auto changes = original == current ? QMap<QString, QString>() : durationProperties(original);
            changes.insert(originalKey, QString());
            applyProperties(changes);
        } else if (enabled) {
            const int duration = qMax(1, value.toInt());
            auto changes = duration == current ? QMap<QString, QString>() : durationProperties(duration);
            if (original <= 0) {
                changes.insert(originalKey, QString::number(current));
            }
            applyProperties(changes);
        }
        return;
    }
    if (type == QLatin1String("video")) {
        const int stream = enabled ? value.toInt() : -1;
        if (stream >= 0 && !m_videoStreams.contains(stream)) {
            return;
        }
        QMap<QString, QString> changes{{key, QString::number(stream)},
                                       {QStringLiteral("set.test_image"), stream >= 0 ? QStringLiteral("0") : QStringLiteral("1")}};
        if (stream >= 0) {
            changes.insert(QStringLiteral("vstream"), QString::number(m_videoStreams.indexOf(stream)));
        }
        applyProperties(changes);
        return;
    }
    if (field.value(QStringLiteral("overridable")).toBool() && !enabled) {
        applyProperties({{key, QString()}});
        return;
    }

    QString data;
    QMap<QString, QString> previous;
    if (type == QLatin1String("ratio")) {
        const auto ratio = value.toList();
        if (ratio.size() != 2 || ratio.at(1).toInt() < 1) {
            return;
        }
        data = QString::number(ratio.at(0).toDouble() / ratio.at(1).toDouble(), 'f');
    } else if (type == QLatin1String("color")) {
        const auto color = value.value<QColor>();
        if (!color.isValid()) {
            return;
        }
        data = color.name(QColor::HexArgb);
    } else if (type == QLatin1String("decimal")) {
        data = QString::number(qBound(0., value.toDouble(), 1000.), 'f');
    } else if (type == QLatin1String("timecode")) {
        data = QString::number(qMax(0, value.toInt()));
        previous.insert(key, field.value(QStringLiteral("value")).toString());
    } else if (type == QLatin1String("toggle")) {
        data = value.toBool() ? QStringLiteral("1") : QString();
    } else if (type == QLatin1String("choice") || type == QLatin1String("text")) {
        data = value.toString();
    } else {
        return;
    }
    applyProperties({{key, data}}, previous);
}

QVariantList ClipPropertiesController::audioStreams() const
{
    const auto streams = m_controller->audioStreams();
    const auto active = m_controller->activeStreams();
    QVariantList rows;
    for (auto it = streams.cbegin(); it != streams.cend(); ++it) {
        const int id = it.key();
        rows.append(QVariantMap{{QStringLiteral("id"), id},
                                {QStringLiteral("title"), it.value()},
                                {QStringLiteral("checked"), active.contains(id)},
                                {QStringLiteral("hasEffects"), !m_controller->getAudioStreamEffect(id).isEmpty()},
                                {QStringLiteral("canRename"), true}});
    }
    if (streams.size() > 1) {
        rows.append(QVariantMap{{QStringLiteral("id"), INT_MAX},
                                {QStringLiteral("title"), i18n("Merge all streams")},
                                {QStringLiteral("checked"), active.contains(INT_MAX)},
                                {QStringLiteral("hasEffects"), !m_controller->getAudioStreamEffect(INT_MAX).isEmpty()},
                                {QStringLiteral("canRename"), false}});
    }
    return rows;
}

QVariantMap ClipPropertiesController::audioControls() const
{
    const auto effects = m_controller->getAudioStreamEffect(m_activeAudioStream);
    int copyChannel = 0;
    int gain = 0;
    for (const auto &effect : effects) {
        if (effect.startsWith(QLatin1String("volume "))) {
            gain = effect.section(QLatin1Char('='), 1).toInt();
        } else if (effect == QLatin1String("channelcopy from=0 to=1")) {
            copyChannel = 1;
        } else if (effect == QLatin1String("channelcopy from=1 to=0")) {
            copyChannel = 2;
        }
    }
    return {{QStringLiteral("enabled"), m_properties->get_int("audio_index") >= 0},
            {QStringLiteral("selected"), m_activeAudioStream},
            {QStringLiteral("normalize"), effects.contains(QStringLiteral("dynamic_loudness"))},
            {QStringLiteral("swap"), effects.contains(QStringLiteral("channelswap"))},
            {QStringLiteral("copy"), copyChannel},
            {QStringLiteral("gain"), gain},
            {QStringLiteral("sync"), qRound(1000 * m_properties->get_double("video_delay"))}};
}

bool ClipPropertiesController::validAudioStream(int stream) const
{
    const auto streams = m_controller->audioStreams();
    return streams.contains(stream) || (stream == INT_MAX && streams.size() > 1);
}

void ClipPropertiesController::selectAudioStream(int stream)
{
    if (stream != m_activeAudioStream && validAudioStream(stream)) {
        m_activeAudioStream = stream;
        Q_EMIT audioChanged();
    }
}

void ClipPropertiesController::setAudioEnabled(bool enabled)
{
    const auto streams = m_controller->audioStreams();
    if (streams.isEmpty()) {
        return;
    }
    QMap<QString, QString> changes{{QStringLiteral("wunjo:active_streams"), enabled ? QString() : QStringLiteral("-1")},
                                   {QStringLiteral("audio_index"), QString::number(enabled ? streams.firstKey() : -1)},
                                   {QStringLiteral("set.test_audio"), enabled ? QStringLiteral("0") : QStringLiteral("1")}};
    if (enabled) {
        changes.insert(QStringLiteral("astream"), QStringLiteral("0"));
    }
    applyProperties(changes);
}

void ClipPropertiesController::toggleAudioStream(int stream, bool checked)
{
    if (!validAudioStream(stream)) {
        return;
    }
    auto streams = m_controller->activeStreams().keys();
    streams.removeAll(stream);
    if (checked) {
        if (stream == INT_MAX) {
            streams.clear();
        } else {
            streams.removeAll(INT_MAX);
        }
        streams.append(stream);
    }
    std::sort(streams.begin(), streams.end());
    QStringList active;
    for (const int id : std::as_const(streams)) {
        active.append(QString::number(id));
    }
    applyProperties({{QStringLiteral("wunjo:active_streams"), active.isEmpty() ? QStringLiteral("-1") : active.join(QLatin1Char(';'))}});
}

void ClipPropertiesController::renameAudioStream(int stream, const QString &text)
{
    const auto streams = m_controller->audioStreams();
    if (!streams.contains(stream)) {
        return;
    }
    const QString prefix = QStringLiteral("%1|").arg(streams.keys().indexOf(stream) + 1);
    const QString name = text.startsWith(prefix) ? text : prefix + text;
    if (streams.value(stream) != name) {
        m_controller->renameAudioStream(stream, name);
        Q_EMIT audioChanged();
    }
}

void ClipPropertiesController::setAudioEffect(const QString &effect, int value)
{
    if (!validAudioStream(m_activeAudioStream)) {
        return;
    }
    QString filter;
    QString parameters;
    if (effect == QLatin1String("normalize")) {
        filter = QStringLiteral("dynamic_loudness");
    } else if (effect == QLatin1String("swap")) {
        filter = QStringLiteral("channelswap");
    } else if (effect == QLatin1String("copy")) {
        filter = QStringLiteral("channelcopy");
        parameters = value == 1 ? QStringLiteral(" from=0 to=1") : QStringLiteral(" from=1 to=0");
    } else if (effect == QLatin1String("gain")) {
        filter = QStringLiteral("volume");
        parameters = QStringLiteral(" level=%1").arg(qBound(-100, value, 60));
    } else {
        return;
    }
    if (value == 0) {
        m_controller->requestRemoveStreamEffect(m_activeAudioStream, filter);
    } else {
        m_controller->requestAddStreamEffect(m_activeAudioStream, filter + parameters);
    }
    Q_EMIT audioChanged();
}

void ClipPropertiesController::setAudioSync(int milliseconds)
{
    applyProperties({{QStringLiteral("video_delay"), QString::number(qBound(-1000, milliseconds, 1000) / 1000., 'f')}});
}

void ClipPropertiesController::updateStreamInfo(int streamIndex)
{
    Q_UNUSED(streamIndex)
    Q_EMIT audioChanged();
}

QMap<QString, QString> ClipPropertiesController::producerMetadata(const char *prefix) const
{
    Mlt::Properties values;
    values.pass_values(*m_properties, prefix);
    QMap<QString, QString> result;
    for (int i = 0; i < values.count(); ++i) {
        result.insert(QString::fromUtf8(values.get_name(i)), QString::fromUtf8(values.get(i)));
    }
    return result;
}

void ClipPropertiesController::slotFillAnalysisData()
{
    m_analyses = propertyRows(producerMetadata("wunjo:clipanalysis."));
    Q_EMIT analysesChanged();
}

QString ClipPropertiesController::analysisName(int row) const
{
    return m_analyses.value(row).toMap().value(QStringLiteral("label")).toString();
}

void ClipPropertiesController::removeAnalysis(int row)
{
    const auto name = analysisName(row);
    if (!name.isEmpty()) {
        Q_EMIT editAnalysis(m_id, QStringLiteral("wunjo:clipanalysis.") + name, QString());
    }
}

void ClipPropertiesController::exportAnalysis(int row, const QUrl &destination)
{
    const auto name = analysisName(row);
    if (name.isEmpty() || !destination.isLocalFile()) {
        return;
    }
    KConfigGroup config(KSharedConfig::openConfig(destination.toLocalFile(), KConfig::SimpleConfig), QStringLiteral("Analysis"));
    config.writeEntry(name, m_analyses.at(row).toMap().value(QStringLiteral("value")).toString());
    config.sync();
}

void ClipPropertiesController::importAnalysis(const QUrl &source)
{
    if (!source.isLocalFile()) {
        return;
    }
    const KConfigGroup config(KSharedConfig::openConfig(source.toLocalFile(), KConfig::SimpleConfig), QStringLiteral("Analysis"));
    const auto entries = config.entryMap();
    for (auto it = entries.cbegin(); it != entries.cend(); ++it) {
        Q_EMIT editAnalysis(m_id, QStringLiteral("wunjo:clipanalysis.") + it.key(), it.value());
    }
}

void ClipPropertiesController::dragAnalysis(int row)
{
    const auto entry = m_analyses.value(row).toMap();
    if (entry.isEmpty()) {
        return;
    }
    auto *mime = new QMimeData;
    mime->setData(QStringLiteral("wunjo/geometry"), entry.value(QStringLiteral("value")).toString().toUtf8());
    auto *drag = new QDrag(this);
    drag->setMimeData(mime);
    drag->exec(Qt::CopyAction);
}

QList<QStringList> ClipPropertiesController::getVideoProperties(int streamIndex)
{
    // We have a video stream
    const QString codecInfo = QStringLiteral("meta.media.%1.codec.").arg(streamIndex);
    const QString streamInfo = QStringLiteral("meta.media.%1.stream.").arg(streamIndex);

    QList<QStringList> propertyMap;

    // Frame size
    int width = m_sourceProperties->get_int("meta.media.width");
    int height = m_sourceProperties->get_int("meta.media.height");
    propertyMap.append({i18n("Frame size:"), QString::number(width) + QLatin1Char('x') + QString::number(height)});

    // Pixel aspect ratio
    QString property = codecInfo + QStringLiteral("sample_aspect_ratio");
    double par = m_sourceProperties->get_double(property.toUtf8().constData());
    if (qFuzzyIsNull(par)) {
        // Read media aspect ratio
        par = m_sourceProperties->get_double("meta.media.sample_aspect_num");
        double den = m_sourceProperties->get_double("meta.media.sample_aspect_den");
        if (den > 0) {
            par /= den;
        }
    }
    propertyMap.append({i18n("Pixel aspect ratio:"), QString::number(par, 'f', 3)});

    // Frame rate
    property = streamInfo + QStringLiteral("frame_rate");
    QString fpsValue = m_sourceProperties->get(property.toUtf8().constData());
    if (!fpsValue.isEmpty()) {
        propertyMap.append({i18n("Frame rate:"), fpsValue});
    } else {
        int rate_den = m_sourceProperties->get_int("meta.media.frame_rate_den");
        if (rate_den > 0) {
            double fps = double(m_sourceProperties->get_int("meta.media.frame_rate_num")) / rate_den;
            propertyMap.append({i18n("Frame rate:"), QString::number(fps, 'f', 2)});
        }
    }
    // Scanning
    int scan = m_sourceProperties->get_int("meta.media.progressive");
    propertyMap.append({i18n("Scanning:"), (scan == 1 ? i18n("Progressive") : i18n("Interlaced"))});

    // Video bitrate
    property = codecInfo + QStringLiteral("bit_rate");
    int bitrate = m_sourceProperties->get_int(property.toUtf8().constData()) / 1000;
    if (bitrate > 0) {
        propertyMap.append({i18n("Video bitrate:"), QString::number(bitrate) + QLatin1Char(' ') + i18nc("Kilobytes per seconds", "kb/s")});
    }

    // Video codec
    property = codecInfo + QStringLiteral("long_name");
    QString codec = m_sourceProperties->get(property.toUtf8().constData());
    if (!codec.isEmpty()) {
        propertyMap.append({i18n("Video codec:"), codec});
    }

    property = codecInfo + QStringLiteral("pix_fmt");

    // Pixel format
    propertyMap.append({i18n("Pixel format:"), m_sourceProperties->get(property.toUtf8().constData())});

    // Colorspace
    int colorspace = m_sourceProperties->get_int("meta.media.colorspace");
    propertyMap.append({i18n("Colorspace:"), ProfileRepository::getColorspaceDescription(colorspace)});

    // B frames
    int b_frames = m_sourceProperties->get_int("meta.media.has_b_frames");
    propertyMap.append({i18n("B frames:"), (b_frames == 1 ? i18n("Yes") : i18n("No"))});

    // Timecode
    auto *projectClip = dynamic_cast<ProjectClip *>(m_controller);
    if (projectClip) {
        int startFrame = projectClip->getStartTimecode(streamIndex);
        if (startFrame > 0) {
            QString timecode = pCore->timecode().getTimecode(GenTime(startFrame, pCore->getCurrentFps()));
            propertyMap.append({i18n("Timecode"), timecode});
        }
    }

    return propertyMap;
}

QList<QStringList> ClipPropertiesController::getAudioProperties(int streamIndex)
{
    const QString codecInfo = QStringLiteral("meta.media.%1.codec.").arg(streamIndex);
    QList<QStringList> propertyMap;

    // Audio channels
    QString property = codecInfo + QStringLiteral("channels");
    int channels = m_sourceProperties->get_int(property.toUtf8().constData());
    propertyMap.append({i18n("Audio channels:"), QString::number(channels)});

    // Audio frequency
    property = codecInfo + QStringLiteral("sample_rate");
    int srate = m_sourceProperties->get_int(property.toUtf8().constData());
    propertyMap.append({i18n("Audio frequency:"), QString::number(srate) + QLatin1Char(' ') + i18nc("Herz", "Hz")});

    // Audio codec
    property = codecInfo + QStringLiteral("long_name");
    QString codec = m_sourceProperties->get(property.toUtf8().constData());
    if (!codec.isEmpty()) {
        propertyMap.append({i18n("Audio codec:"), codec});
    }

    // Audio bitrate
    property = codecInfo + QStringLiteral("bit_rate");
    int bitrate = m_sourceProperties->get_int(property.toUtf8().constData()) / 1000;
    if (bitrate > 0) {
        propertyMap.append({i18n("Audio bitrate:"), QString::number(bitrate) + QLatin1Char(' ') + i18nc("Kilobytes per seconds", "kb/s")});
    }

    // Timecode
    auto *projectClip = dynamic_cast<ProjectClip *>(m_controller);
    if (projectClip) {
        int startFrame = projectClip->getStartTimecode(streamIndex);
        if (startFrame > 0) {
            QString timecode = pCore->timecode().getTimecode(GenTime(startFrame, pCore->getCurrentFps()));
            propertyMap.append({i18n("Timecode"), timecode});
        }
    }

    return propertyMap;
}

void ClipPropertiesController::fillProperties()
{
    QList<QStringList> propertyMap;
    qint64 filesize = m_sourceProperties->get_int64("wunjo:file_size");
    if (filesize > 0) {
        QLocale locale(QLocale::system()); // use the user's locale for getting proper separators!
        propertyMap.append({i18n("File size:"), KIO::convertSize(size_t(filesize)) + QStringLiteral(" (") + locale.toString(filesize) + QLatin1Char(')')});
        propertyMap.append({QString(), QString()});
    }

    // Get MLT's metadata
    if (m_type == ClipType::Image) {
        int width = m_sourceProperties->get_int("meta.media.width");
        int height = m_sourceProperties->get_int("meta.media.height");
        propertyMap.append({i18n("Image size:"), QString::number(width) + QLatin1Char('x') + QString::number(height)});
    } else if (m_type == ClipType::SlideShow) {
        int ttl = m_sourceProperties->get_int("ttl");
        propertyMap.append({i18n("Image duration:"), m_properties->frames_to_time(ttl)});
        if (ttl > 0) {
            int length = m_sourceProperties->get_int("length");
            if (length == 0) {
                length = m_properties->time_to_frames(m_sourceProperties->get("length"));
            }
            int cnt = qCeil(length / ttl);
            propertyMap.append({i18n("Image count:"), QString::number(cnt)});
        }
    } else if (m_type == ClipType::AV || m_type == ClipType::Video || m_type == ClipType::Audio) {
        int vindex = m_sourceProperties->get_int("video_index");
        int default_audio = m_sourceProperties->get_int("audio_index");

        // Find maximum stream index values
        m_videoStreams.clear();
        int aStreams = m_sourceProperties->get_int("meta.media.nb_streams");
        for (int ix = 0; ix < aStreams; ++ix) {
            const QString propertName = QStringLiteral("meta.media.%1.stream.type").arg(ix);
            QString type = m_sourceProperties->get(propertName.toUtf8().constData());
            if (type == QLatin1String("video")) {
                m_videoStreams << ix;
            }
        }
        // Video streams
        propertyMap.append({i18n("Video streams:"), QString::number(m_videoStreams.count())});

        if (vindex > -1) {
            propertyMap << getVideoProperties(vindex);
        }
        // Add separator
        propertyMap.append({QString(), QString()});
        // Audio streams
        propertyMap.append({i18n("Audio streams:"), QString::number(m_controller->audioStreamsCount())});

        // Subtitle streams
        int subtitleCount = m_controller->subtitleStreamsCount();
        if (subtitleCount > 0) {
            propertyMap.append({i18n("Subtitle streams:"), QString::number(subtitleCount)});
        }

        if (default_audio > -1) {
            propertyMap << getAudioProperties(default_audio);
        }
    } else if (m_type == ClipType::Timeline) {
        int tracks = m_sourceProperties->get_int("wunjo:sequenceproperties.tracksCount");
        propertyMap.append({i18n("Tracks:"), QString::number(tracks)});
    } else if (m_type == ClipType::Playlist) {
        // The sequence unique identifier
        QMap<QString, QString> extra = m_controller->m_extraProperties;
        QMapIterator<QString, QString> ix(extra);
        while (ix.hasNext()) {
            ix.next();
            propertyMap.append({ix.key(), ix.value()});
        }
    }

    m_fileInfo.clear();
    for (const auto &entry : std::as_const(propertyMap)) {
        m_fileInfo.append(propertyRow(entry.at(0), entry.at(1)));
    }
    const auto cached = producerMetadata("wunjo:meta.extractor.");
    if (!cached.isEmpty()) {
        m_fileInfo.append(propertyRow({}, {}));
        m_fileInfo.append(propertyRows(cached));
    }
    Q_EMIT fileInfoChanged();

    const bool extractable = m_type == ClipType::Image || m_type == ClipType::AV || m_type == ClipType::Audio || m_type == ClipType::Video;
    if (extractable && !m_extractorStarted && !m_controller->hasProducerProperty(QStringLiteral("wunjo:kextractor"))) {
        m_extractorStarted = true;
        m_metadataWatcher.setFuture(QtConcurrent::run(extractFileInfo, m_controller->clipUrl()));
    }
}

void ClipPropertiesController::addMetadata(const QMap<QString, QString> &metadata)
{
    m_controller->setProducerProperty(QStringLiteral("wunjo:kextractor"), 1);
    for (auto it = metadata.cbegin(); it != metadata.cend(); ++it) {
        m_controller->setProducerProperty(QStringLiteral("wunjo:meta.extractor.") + it.key(), it.value());
    }
    fillProperties();
}

QMap<QString, QString> ClipPropertiesController::getMetadataMagicLantern()
{
    QString url = m_controller->clipUrl();
    url = url.section(QLatin1Char('.'), 0, -2) + QStringLiteral(".LOG");
    if (!QFile::exists(url)) {
        return {};
    }

    QFile file(url);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return {};
    }

    QMap<QString, QString> metadata;

    m_controller->setProducerProperty(QStringLiteral("wunjo:magiclantern"), 1);

    while (!file.atEnd()) {
        QString line = file.readLine().simplified();
        if (line.startsWith('#') || line.isEmpty() || !line.contains(QLatin1Char(':'))) {
            continue;
        }
        if (line.startsWith(QLatin1String("CSV data"))) {
            break;
        }
        QString key = line.section(QLatin1Char(':'), 0, 0).simplified();
        QString value = line.section(QLatin1Char(':'), 1).simplified();
        m_controller->setProducerProperty("wunjo:meta.magiclantern." + key, value);

        metadata.insert(key, value);
    }
    return metadata;
}

QMap<QString, QString> ClipPropertiesController::getMetadataExif()
{
    QString exifToolBinary = QStandardPaths::findExecutable(QStringLiteral("exiftool"));
    if (exifToolBinary.isEmpty()) {
        return {};
    }

    QString url = m_controller->clipUrl();
    // Check for Canon THM file
    url = url.section(QLatin1Char('.'), 0, -2) + QStringLiteral(".THM");

    QMap<QString, QString> metadata;

    if (QFile::exists(url)) {
        // Read the exif metadata embedded in the THM file
        QProcess p;
        QStringList args = {QStringLiteral("-g"), QStringLiteral("-args"), url};
        p.start(exifToolBinary, args);
        p.waitForFinished();
        QString res = p.readAllStandardOutput();
        m_controller->setProducerProperty(QStringLiteral("wunjo:exiftool"), 1);
        QStringList list = res.split(QLatin1Char('\n'));
        for (const QString &tagline : std::as_const(list)) {
            if (tagline.startsWith(QLatin1String("-File")) || tagline.startsWith(QLatin1String("-ExifTool"))) {
                continue;
            }
            QString tag = tagline.section(QLatin1Char(':'), 1).simplified();
            if (tag.startsWith(QLatin1String("ImageWidth")) || tag.startsWith(QLatin1String("ImageHeight"))) {
                continue;
            }
            QString key = tag.section(QLatin1Char('='), 0, 0);
            QString value = tag.section(QLatin1Char('='), 1).simplified();

            if (!key.isEmpty() && !value.isEmpty()) {
                m_controller->setProducerProperty("wunjo:meta.exiftool." + key, value);
                metadata.insert(key, value);
            }
        }
        return metadata; // TODO: this copies the current behaviour but maybe we should continue below eg. if metadate is empty yet?
    }

    if (!(m_type == ClipType::Image || m_controller->codec(false) == QLatin1String("h264"))) {
        return {};
    }

    QProcess p;
    QStringList args = {QStringLiteral("-g"), QStringLiteral("-args"), m_controller->clipUrl()};
    p.start(exifToolBinary, args);
    p.waitForFinished();
    QString res = p.readAllStandardOutput();
    if (m_type != ClipType::Image) {
        m_controller->setProducerProperty(QStringLiteral("wunjo:exiftool"), 1);
    }
    QStringList list = res.split(QLatin1Char('\n'));
    for (const QString &tagline : std::as_const(list)) {
        if (m_type != ClipType::Image && !tagline.startsWith(QLatin1String("-H264"))) {
            continue;
        }
        QString tag = tagline.section(QLatin1Char(':'), 1);
        if (tag.startsWith(QLatin1String("ImageWidth")) || tag.startsWith(QLatin1String("ImageHeight"))) {
            continue;
        }
        QString key = tag.section(QLatin1Char('='), 0, 0);
        QString value = tag.section(QLatin1Char('='), 1).simplified();

        if (m_type != ClipType::Image) {
            // Do not store image exif metadata in project file, would be too much noise
            m_controller->setProducerProperty("wunjo:meta.exiftool." + key, value);
        }
        metadata.insert(key, value);
    }

    return metadata;
}

void ClipPropertiesController::fillMetadata()
{
    m_metadataLoaded = true;
    if (m_type != ClipType::AV && m_type != ClipType::Video && m_type != ClipType::Image) {
        return;
    }

    QMap<QString, QString> exif;
    if (m_controller->getProducerIntProperty(QStringLiteral("wunjo:exiftool")) == 1) {
        exif = producerMetadata("wunjo:meta.exiftool.");
    } else if (WunjoSettings::use_exiftool()) {
        exif = getMetadataExif();
    }
    if (!exif.isEmpty()) {
        m_metadata.append(QVariantMap{{QStringLiteral("title"), i18n("Exif")}, {QStringLiteral("rows"), propertyRows(exif)}});
    }

    QMap<QString, QString> magicLantern;
    if (m_controller->getProducerIntProperty(QStringLiteral("wunjo:magiclantern")) == 1) {
        magicLantern = producerMetadata("wunjo:meta.magiclantern.");
    } else if (m_type != ClipType::Image && WunjoSettings::use_magicLantern()) {
        magicLantern = getMetadataMagicLantern();
    }
    if (!magicLantern.isEmpty()) {
        m_metadata.append(QVariantMap{{QStringLiteral("title"), i18n("Magic Lantern")}, {QStringLiteral("rows"), propertyRows(magicLantern)}});
    }

    Q_EMIT metadataChanged();
}
