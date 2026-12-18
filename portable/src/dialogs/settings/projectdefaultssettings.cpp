// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "projectdefaultssettings.h"

#include "core.h"
#include "doc/wunjodoc.h"
#include "dialogs/encodingprofilesmanager.h"
#include "dialogs/wizard.h"
#include "effects/effectsrepository.hpp"
#include "encodingprofilesettings.h"
#include "profiles/profilemodel.hpp"
#include "profiles/profilerepository.hpp"
#include "profiles/tree/profilefilter.hpp"
#include "profiles/tree/profiletreemodel.hpp"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QDir>
#include <QFileInfo>
#include <QLocale>
#include <QStandardPaths>
#include <algorithm>
#include <numeric>

using namespace Qt::StringLiterals;

namespace
{
using Encoding = EncodingProfilesManager;

QStringList scanLabels()
{
    return {i18n("Any"), i18n("Interlaced"), i18n("Progressive")};
}

QVariantMap previewOption(const QString &name, const QString &value, bool available)
{
    return {{u"name"_s, name}, {u"value"_s, value}, {u"available"_s, available}};
}
}

ProjectDefaultsSettings::ProjectDefaultsSettings(EncodingProfileSettings *encodingProfiles, QObject *parent)
    : QObject(parent)
    , m_tree(ProfileTreeModel::construct(this))
    , m_filter(new ProfileFilter(this))
    , m_saved(loadValues(false))
    , m_draft(m_saved)
{
    m_filter->setSourceModel(m_tree.get());
    const auto initialFps = frameRateFilter();
    const auto initialScanning = scanningFilter();
    m_filter->setFilterFps(!initialFps.isEmpty(), QLocale().toDouble(initialFps));
    m_filter->setFilterInterlaced(initialScanning != 0, initialScanning == 1);
    updatePreview();
    connect(encodingProfiles, &EncodingProfileSettings::profilesChanged, this,
            [this](int category, const QString &previous, const QString &replacement) {
                if (category == Encoding::TimelinePreview) {
                    if (!previous.isEmpty() && m_draft.preview == previous) {
                        m_draft.preview = replacement;
                    }
                    updatePreview();
                    Q_EMIT changed();
                }
            });
}

QString ProjectDefaultsSettings::resolveProfile(const QString &id) const
{
    const auto &repository = ProfileRepository::get();
    if (!id.isEmpty() && repository->profileExists(id)) {
        return id;
    }
    const auto current = pCore->getCurrentProfilePath();
    if (repository->profileExists(current)) {
        return current;
    }
    const auto profiles = repository->getAllProfiles();
    return profiles.isEmpty() ? QString() : profiles.constFirst().second;
}

ProjectDefaultsSettings::Values ProjectDefaultsSettings::loadValues(bool defaults) const
{
    auto *settings = WunjoSettings::self();
    const QString profile = defaults ? settings->findItem(u"default_profile"_s)->getDefault().toString() : WunjoSettings::default_profile();
    const QString params = defaults ? settings->findItem(u"previewparams"_s)->getDefault().toString() : WunjoSettings::previewparams();
    const QString extension = defaults ? settings->findItem(u"previewextension"_s)->getDefault().toString() : WunjoSettings::previewextension();
    const bool custom = defaults ? settings->defaultCustomprojectfolderValue() : WunjoSettings::customprojectfolder();
    const bool parent = defaults ? settings->defaultSameprojectfolderValue() : WunjoSettings::sameprojectfolder();
    const int video = qBound(0, defaults ? settings->defaultVideotracksValue() : WunjoSettings::videotracks(), 99);
    const int audio = qBound(0, defaults ? settings->defaultAudiotracksValue() : WunjoSettings::audiotracks(), 99);
    return {resolveProfile(profile), defaults ? settings->findItem(u"defaultprojectfolder"_s)->getDefault().toString() : WunjoSettings::defaultprojectfolder(),
            params.isEmpty() && extension.isEmpty() ? QString() : params + u';' + extension,
            parent ? ProjectFileFolder : custom ? CustomFolder : DefaultFolder,
            video + audio == 0 ? 1 : video, audio,
            qBound(0, defaults ? settings->defaultAudio_channelsValue() : WunjoSettings::audio_channels(), 2)};
}

QVariantMap ProjectDefaultsSettings::values() const
{
    return {{u"profile"_s, m_draft.profile}, {u"folder"_s, m_draft.folder}, {u"folderMode"_s, m_draft.folderMode},
            {u"videoTracks"_s, m_draft.videoTracks}, {u"audioTracks"_s, m_draft.audioTracks}, {u"channels"_s, m_draft.channels},
            {u"preview"_s, m_draft.preview}, {u"previewParams"_s, m_draft.preview.section(u';', 0, 0)}};
}

QVariantMap ProjectDefaultsSettings::selectedProfile() const
{
    return profile(m_draft.profile);
}

QVariantList ProjectDefaultsSettings::previewProfiles() const
{
    return m_previewProfiles;
}

QString ProjectDefaultsSettings::previewNotice() const
{
    return m_previewNotice;
}

QUrl ProjectDefaultsSettings::folderUrl() const
{
    return QUrl::fromLocalFile(m_draft.folder.isEmpty() ? defaultFolder() : m_draft.folder);
}

QString ProjectDefaultsSettings::defaultFolder() const
{
    return QStandardPaths::writableLocation(QStandardPaths::MoviesLocation);
}

QVariantList ProjectDefaultsSettings::frameRates() const
{
    QLocale locale;
    locale.setNumberOptions(QLocale::OmitGroupSeparator);
    QVariantList rates{QVariantMap{{u"label"_s, i18n("Any")}, {u"value"_s, QString()}}};
    for (double rate : ProfileRepository::get()->getAllFps()) {
        const auto label = locale.toString(rate);
        rates.append(QVariantMap{{u"label"_s, label}, {u"value"_s, label}});
    }
    return rates;
}

QString ProjectDefaultsSettings::frameRateFilter() const
{
    const auto value = WunjoSettings::profile_fps_filter();
    return QLocale().toDouble(value) > 0 ? value : QString();
}

int ProjectDefaultsSettings::scanningFilter() const
{
    return qMax(0, int(scanLabels().indexOf(WunjoSettings::profile_scanning_filter())));
}

void ProjectDefaultsSettings::setFolderMode(int mode)
{
    if (mode >= DefaultFolder && mode <= CustomFolder && mode != m_draft.folderMode) {
        m_draft.folderMode = mode;
        Q_EMIT changed();
    }
}

void ProjectDefaultsSettings::setFolder(const QString &path)
{
    const auto url = QUrl(path);
    const QString folder = url.isLocalFile() ? url.toLocalFile() : QDir::fromNativeSeparators(path);
    if (folder != m_draft.folder) {
        m_draft.folder = folder;
        Q_EMIT changed();
    }
}

void ProjectDefaultsSettings::pickFolder(const QUrl &url)
{
    if (url.isLocalFile()) {
        setFolder(url.toLocalFile());
    }
}

void ProjectDefaultsSettings::setTracks(int video, int audio)
{
    video = qBound(0, video, 99);
    audio = qBound(0, audio, 99);
    if (video + audio == 0) {
        video = 1;
    }
    // Reapply the constraint to a spin box even when it restores the previous value.
    m_draft.videoTracks = video;
    m_draft.audioTracks = audio;
    Q_EMIT changed();
}

void ProjectDefaultsSettings::setAudioChannels(int channels)
{
    if (channels >= 0 && channels <= 2 && channels != m_draft.channels) {
        m_draft.channels = channels;
        Q_EMIT changed();
    }
}

void ProjectDefaultsSettings::selectProfile(const QString &id)
{
    if (id != m_draft.profile && ProfileRepository::get()->profileExists(id)) {
        m_draft.profile = id;
        updatePreview();
        Q_EMIT changed();
    }
}

void ProjectDefaultsSettings::selectPreview(const QString &value)
{
    const bool available = std::any_of(m_previewProfiles.cbegin(), m_previewProfiles.cend(), [&value](const QVariant &option) {
        const auto data = option.toMap();
        return data.value(u"value"_s).toString() == value && data.value(u"available"_s).toBool();
    });
    if (available) {
        m_draft.preview = value;
        m_previewNotice.clear();
        Q_EMIT changed();
    }
}

void ProjectDefaultsSettings::updatePreview()
{
    const QString automatic = WunjoSettings::supportedHWCodecs().isEmpty() ? i18n("Automatic") : i18n("Automatic (%1)", Wizard::getHWCodecFriendlyName());
    m_previewProfiles = {previewOption(automatic, {}, true)};
    m_previewNotice.clear();
    const auto configured = Encoding::profiles(Encoding::TimelinePreview);
    double fps = validProfile() ? ProfileRepository::get()->getProfile(m_draft.profile)->fps() : 0.0;
    bool found = false;
    for (auto entry = configured.cbegin(); entry != configured.cend(); ++entry) {
        const auto codec = Encoding::hardwareCodec(entry.value());
        if (entry.key().isEmpty() || (!codec.isEmpty() && !WunjoSettings::supportedHWCodecs().contains(codec))) {
            continue;
        }
        m_previewProfiles.append(previewOption(entry.key(), entry.value(), Encoding::matchesFrameRate(entry.value(), fps)));
        found |= m_draft.preview == entry.value();
    }
    if (!m_draft.preview.isEmpty() && !Encoding::matchesFrameRate(m_draft.preview, fps)) {
        m_previewNotice = i18n("The preview profile does not match the project frame rate. Automatic is selected.");
        m_draft.preview.clear();
    } else if (!m_draft.preview.isEmpty() && !found) {
        const auto codec = Encoding::hardwareCodec(m_draft.preview);
        if (codec.isEmpty() || WunjoSettings::supportedHWCodecs().contains(codec)) {
            m_previewProfiles.append(previewOption(i18n("Current Settings"), m_draft.preview, true));
        } else {
            m_previewNotice = i18n("The preview profile needs an unavailable encoder. Automatic is selected.");
            m_draft.preview.clear();
        }
    }
}

void ProjectDefaultsSettings::setFilters(const QString &frameRate, int scanning)
{
    const auto labels = scanLabels();
    if (scanning < 0 || scanning >= labels.size()) {
        return;
    }
    const auto fps = QLocale().toDouble(frameRate);
    WunjoSettings::setProfile_fps_filter(fps > 0 ? frameRate : QString());
    WunjoSettings::setProfile_scanning_filter(labels[scanning]);
    m_filter->setFilterFps(fps > 0, fps);
    m_filter->setFilterInterlaced(scanning != 0, scanning == 1);
    Q_EMIT filtersChanged();
}

QVariantList ProjectDefaultsSettings::profileGroups(const QString &search)
{
    m_filter->slotSetSearchString(search.trimmed());
    QVariantList groups;
    for (int group = 0; group < m_filter->rowCount(); ++group) {
        const auto category = m_filter->index(group, 0);
        QVariantList profiles;
        const auto count = m_filter->rowCount(category);
        profiles.reserve(count);
        for (int row = 0; row < count; ++row) {
            const auto index = m_filter->index(row, 0, category);
            profiles.append(QVariantMap{{u"name"_s, index.data()}, {u"id"_s, m_tree->getProfile(m_filter->mapToSource(index))}});
        }
        groups.append(QVariantMap{{u"name"_s, category.data()}, {u"items"_s, profiles}});
    }
    return groups;
}

bool ProjectDefaultsSettings::canEditProfile(const QString &id) const
{
    const auto folder = QDir(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation)).absoluteFilePath(u"profiles"_s);
    return !id.isEmpty() && id != pCore->getCurrentProfilePath() && QFileInfo(id).absolutePath() == folder &&
           ProfileRepository::get()->profileExists(id);
}

QVariantMap ProjectDefaultsSettings::profile(const QString &id) const
{
    if (!ProfileRepository::get()->profileExists(id)) {
        return {};
    }
    const auto &format = ProfileRepository::get()->getProfile(id);
    return {{u"id"_s, id}, {u"name"_s, format->description()}, {u"width"_s, format->width()}, {u"height"_s, format->height()},
            {u"fps"_s, format->fps()}, {u"frameNumerator"_s, format->frame_rate_num()}, {u"frameDenominator"_s, format->frame_rate_den()},
            {u"displayNumerator"_s, format->display_aspect_num()}, {u"displayDenominator"_s, format->display_aspect_den()},
            {u"pixelAspect"_s, format->sar()}, {u"progressive"_s, format->progressive()},
            {u"bottomFirst"_s, format->bottom_field_first()}, {u"colorSpace"_s, format->colorspace()},
            {u"colorName"_s, ProfileRepository::getColorspaceDescription(format->colorspace())},
            {u"editable"_s, canEditProfile(id)}, {u"inUse"_s, id == pCore->getCurrentProfilePath()}};
}

bool ProjectDefaultsSettings::fieldOrderSupported() const
{
    return EffectsRepository::get()->hasInternalEffect(u"avfilter.fieldorder"_s);
}

QVariantList ProjectDefaultsSettings::colorSpaces() const
{
    QVariantList options;
    for (int code : {601, 709, 240, 2020, 0}) {
        options.append(QVariantMap{{u"label"_s, ProfileRepository::getColorspaceDescription(code)}, {u"value"_s, code}});
    }
    return options;
}

QVariantMap ProjectDefaultsSettings::saveProfile(const QString &id, const QVariantMap &fields)
{
    if (!id.isEmpty() && !canEditProfile(id)) {
        return {{u"error"_s, i18n("This profile cannot be edited.")}};
    }
    const auto name = fields.value(u"name"_s).toString().trimmed();
    if (name.isEmpty() || name.contains(u'\n') || name.contains(u'\r')) {
        return {{u"error"_s, i18n("Enter a profile name.")}};
    }
    const auto profiles = ProfileRepository::get()->getAllProfiles();
    if (std::any_of(profiles.cbegin(), profiles.cend(), [&](const auto &format) { return format.first == name && format.second != id; })) {
        return {{u"error"_s, i18n("A profile already uses this name.")}};
    }
    ProfileParam format(pCore->getCurrentProfile().get());
    format.m_description = name;
    format.m_width = qBound(2, fields.value(u"width"_s).toInt(), 16384);
    format.m_width += format.m_width % 2;
    format.m_height = qBound(2, fields.value(u"height"_s).toInt(), 16384);
    format.m_height += format.m_height % 2;
    format.m_frame_rate_num = qBound(1, fields.value(u"frameNumerator"_s).toInt(), 1000000);
    format.m_frame_rate_den = qBound(1, fields.value(u"frameDenominator"_s).toInt(), 1000000);
    format.m_display_aspect_num = qBound(1, fields.value(u"displayNumerator"_s).toInt(), 10000);
    format.m_display_aspect_den = qBound(1, fields.value(u"displayDenominator"_s).toInt(), 10000);
    format.m_progressive = fields.value(u"progressive"_s).toBool();
    format.m_bottom_field_first = !format.m_progressive && fields.value(u"bottomFirst"_s).toBool();
    const int aspectNum = format.m_display_aspect_num * format.m_height;
    const int aspectDen = format.m_display_aspect_den * format.m_width;
    const int divisor = std::gcd(aspectNum, aspectDen);
    format.m_sample_aspect_num = aspectNum / divisor;
    format.m_sample_aspect_den = aspectDen / divisor;
    const int color = fields.value(u"colorSpace"_s).toInt();
    format.m_colorspace = color == 0 ? 709 : color;
    QString error;
    const auto saved = ProfileRepository::get()->saveProfile(&format, id, &error);
    if (saved.isEmpty()) {
        return {{u"error"_s, error}};
    }
    reloadProfiles();
    return {{u"id"_s, saved}};
}

QString ProjectDefaultsSettings::deleteProfile(const QString &id)
{
    if (!canEditProfile(id) || !ProfileRepository::get()->deleteProfile(id)) {
        return i18n("Unable to delete this profile.");
    }
    reloadProfiles();
    return {};
}

bool ProjectDefaultsSettings::validProfile() const
{
    return !m_draft.profile.isEmpty() && ProfileRepository::get()->profileExists(m_draft.profile);
}

bool ProjectDefaultsSettings::hasChanges() const
{
    return m_draft != m_saved;
}

bool ProjectDefaultsSettings::isDefault() const
{
    return m_draft == loadValues(true);
}

void ProjectDefaultsSettings::reset(bool defaults)
{
    m_saved = loadValues(false);
    m_draft = defaults ? loadValues(true) : m_saved;
    updatePreview();
    Q_EMIT changed();
}

void ProjectDefaultsSettings::apply()
{
    if (!hasChanges()) {
        return;
    }
    WunjoSettings::setDefault_profile(m_draft.profile);
    WunjoSettings::setDefaultprojectfolder(m_draft.folder);
    WunjoSettings::setCustomprojectfolder(m_draft.folderMode == CustomFolder);
    WunjoSettings::setSameprojectfolder(m_draft.folderMode == ProjectFileFolder);
    WunjoSettings::setVideotracks(m_draft.videoTracks);
    WunjoSettings::setAudiotracks(m_draft.audioTracks);
    WunjoSettings::setAudio_channels(m_draft.channels);
    WunjoSettings::setPreviewparams(m_draft.preview.section(u';', 0, 0));
    WunjoSettings::setPreviewextension(m_draft.preview.section(u';', 1, 1));
    WunjoSettings::self()->save();
    m_saved = loadValues(false);
    m_draft = m_saved;
    updatePreview();
    Q_EMIT changed();
}

void ProjectDefaultsSettings::reloadProfiles()
{
    auto tree = ProfileTreeModel::construct(this);
    m_filter->setSourceModel(tree.get());
    m_tree = std::move(tree);
    const bool staged = m_saved.profile != m_draft.profile;
    m_saved.profile = resolveProfile(WunjoSettings::default_profile());
    m_draft.profile = staged ? resolveProfile(m_draft.profile) : m_saved.profile;
    updatePreview();
    Q_EMIT profilesChanged();
    Q_EMIT changed();
}

void ProjectDefaultsSettings::loadProject(WunjoDoc *doc, int video, int audio, int channels)
{
    if (doc) {
        m_draft.profile = resolveProfile(pCore->getCurrentProfilePath());
        m_draft.folder = doc->projectTempFolder();
        const auto adjacent = QFileInfo(doc->url().toLocalFile()).absoluteDir().filePath(u"cachefiles"_s);
        m_draft.folderMode = m_draft.folder == adjacent ? ProjectFileFolder
            : doc->getDocumentProperty(u"storagefolder"_s).isEmpty() ? DefaultFolder : CustomFolder;
        const auto params = doc->getDocumentProperty(u"previewparameters"_s);
        const auto extension = doc->getDocumentProperty(u"previewextension"_s);
        m_draft.preview = params.isEmpty() && extension.isEmpty() ? QString() : params + u';' + extension;
    } else if (m_draft.folder.isEmpty()) {
        m_draft.folder = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    }
    m_draft.videoTracks = video;
    m_draft.audioTracks = audio;
    m_draft.channels = channels == 6 ? 2 : channels == 4 ? 1 : 0;
    updatePreview();
    Q_EMIT changed();
}
