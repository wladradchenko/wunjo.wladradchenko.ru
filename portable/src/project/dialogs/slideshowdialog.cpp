// SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "slideshowdialog.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <QDir>
#include <QImageReader>
#include <QStandardPaths>
#include <QtMath>
#include <limits>

using namespace Qt::StringLiterals;

namespace {
QVariantMap choice(const QString &name, const QString &value)
{
    return {{u"name"_s, name}, {u"value"_s, value}};
}

QVariantList imageFormats()
{
    QVariantList formats;
    for (const auto &ext : {u"jpg"_s, u"jpeg"_s, u"png"_s, u"svg"_s, u"bmp"_s, u"gif"_s, u"tga"_s, u"tif"_s, u"tiff"_s}) {
        formats.append(choice(u"%1 (*.%2)"_s.arg(ext.toUpper(), ext), ext));
    }
    formats.append(choice(u"Open EXR (*.exr)"_s, u"exr"_s));
    formats.append(choice(u"WebP (*.webp)"_s, u"webp"_s));
    formats.append(choice(i18n("Preview from CR2 (*.cr2)"), u"cr2"_s));
    formats.append(choice(i18n("Preview from ARW (*.arw)"), u"arw"_s));
    return formats;
}

QVariantList animationChoices(const QString &saved)
{
    KConfig config(u"slideanimations.rc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    const KConfigGroup group(&config, "slides");
    const QMap<QString, QString> labels{{u"Pan"_s, i18nc("Image Pan", "Pan")}, {u"Pan and zoom"_s, i18n("Pan and zoom")}, {u"Zoom"_s, i18n("Zoom")}};
    QStringList keys = group.keyList();
    if (!saved.isEmpty() && !keys.contains(saved)) {
        keys.append(saved);
    }
    QVariantList choices{choice(i18n("None"), {})};
    for (const auto &key : std::as_const(keys)) {
        choices.append(choice(labels.value(key, key), key));
    }
    return choices;
}

QVariantList wipeChoices(const QStringList &paths, const QString &saved)
{
    QVariantList choices;
    auto add = [&choices](const QString &path, bool available) {
        auto item = choice(QFileInfo(path).fileName(), path);
        item.insert(u"preview"_s, available ? QUrl::fromLocalFile(path) : QUrl());
        choices.append(item);
    };
    bool found = false;
    for (const auto &path : paths) {
        if ((path.endsWith(u".png") || path.endsWith(u".pgm")) && QImageReader(path).canRead()) {
            add(path, true);
            found |= path == saved;
        }
    }
    // Retain a custom wipe even when the current profile no longer lists it.
    if (!found && !saved.isEmpty()) {
        add(saved, QImageReader(saved).canRead());
    }
    return choices;
}
}

SlideshowDialog::SlideshowDialog(const Timecode &timecode, const QString &source, const QStringList &lumas, const QMap<QString, QString> &properties)
    : ClipDuration(timecode)
    , m_formats(imageFormats())
    , m_animations(animationChoices(properties.value(u"animation"_s)))
    , m_wipes(wipeChoices(lumas, properties.value(u"luma_file"_s)))
{
    const bool edit = !properties.isEmpty();
    const QFileInfo file(source.isEmpty() ? QDir::homePath() : source);
    const bool byType = edit ? file.fileName().startsWith(u".all.") : WunjoSettings::slideshowbymime();
    const QString folder = file.isDir() ? file.absoluteFilePath() : file.absolutePath();
    const QString extension = (edit || file.isFile()) ? file.suffix().toLower() : WunjoSettings::slideshowmimeextension();
    const int imageFrames = parseFrame(timecode.reformatSeparators(WunjoSettings::image_duration()), 0);
    const int sequenceFrames = parseFrame(timecode.reformatSeparators(WunjoSettings::sequence_duration()), 0);
    const bool thumbs = WunjoSettings::showslideshowthumbs();
    m_initial = {{u"editing"_s, edit},
                 {u"name"_s, properties.value(u"wunjo:clipname"_s, i18n("Image Sequence"))},
                 {u"folder"_s, folder},
                 {u"firstFrame"_s, file.isDir() ? QString() : source},
                 {u"byType"_s, byType},
                 {u"extension"_s, extension},
                 {u"thumbnails"_s, thumbs},
                 {u"imageFrames"_s, imageFrames},
                 {u"sequenceFrames"_s, sequenceFrames},
                 {u"ttl"_s, edit ? properties.value(u"ttl"_s).toInt() : (byType ? imageFrames : sequenceFrames)},
                 {u"loop"_s, properties.value(u"loop"_s).toInt() != 0},
                 {u"crop"_s, properties.value(u"crop"_s).toInt() != 0},
                 {u"fade"_s, properties.value(u"fade"_s).toInt() != 0},
                 {u"transition"_s, edit ? properties.value(u"luma_duration"_s).toInt() : qCeil(timecode.fps())},
                 {u"wipe"_s, properties.value(u"luma_file"_s)},
                 {u"softness"_s, properties.value(u"softness"_s).toInt()},
                 {u"animation"_s, properties.value(u"animation"_s)},
                 {u"lowPass"_s, properties.value(u"low-pass"_s) == u"1"}};
    m_images.setThumbnails(thumbs);
}

QUrl SlideshowDialog::folderUrl(const QString &path) const
{
    const QFileInfo file(path);
    return QUrl::fromLocalFile(file.isDir() ? file.absoluteFilePath() : file.absolutePath());
}

QString SlideshowDialog::localPath(const QUrl &url) const
{
    return url.toLocalFile();
}

void SlideshowDialog::selectMethod(bool byType)
{
    WunjoSettings::setSlideshowbymime(byType);
}

void SlideshowDialog::showThumbnails(bool enabled)
{
    WunjoSettings::setShowslideshowthumbs(enabled);
    m_images.setThumbnails(enabled);
}

bool SlideshowDialog::accept(const QVariantMap &values)
{
    const int ttl = values.value(u"ttl"_s).toInt();
    const qint64 duration = qint64(ttl) * m_images.rowCount();
    if (m_images.busy() || duration <= 0 || duration > std::numeric_limits<int>::max()) {
        return false;
    }
    m_name = values.value(u"name"_s).toString();
    m_extension = values.value(u"extension"_s).toString();
    m_duration = int(duration);
    const bool fade = values.value(u"fade"_s).toBool();
    const QString animation = values.value(u"animation"_s).toString();
    m_properties = {{u"ttl"_s, QString::number(ttl)},
                    {u"loop"_s, QString::number(values.value(u"loop"_s).toBool())},
                    {u"crop"_s, QString::number(values.value(u"crop"_s).toBool())},
                    {u"fade"_s, QString::number(fade)},
                    {u"luma_duration"_s, QString::number(values.value(u"transition"_s).toInt())},
                    {u"luma_file"_s, fade ? values.value(u"wipe"_s).toString() : QString()},
                    {u"softness"_s, QString::number(qBound(0, values.value(u"softness"_s).toInt(), 100))},
                    {u"animation"_s, animation},
                    {u"low-pass"_s, QString::number(!animation.isEmpty() && values.value(u"lowPass"_s).toBool())}};
    return true;
}
