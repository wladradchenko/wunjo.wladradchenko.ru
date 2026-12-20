// SPDX-License-Identifier: GPL-3.0-only
#include "motionassets.h"

#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include <KLocalizedString>
#include <QFileInfo>
#include <QRegularExpression>

using namespace Qt::StringLiterals;

namespace {
using Clip = std::shared_ptr<ProjectClip>;

bool validAlias(const QString &key)
{
    static const QRegularExpression alias(uR"(^[A-Za-z][A-Za-z0-9_-]{0,63}\z)"_s);
    return alias.match(key).hasMatch();
}

QString kind(const Clip &clip)
{
    if (!clip || !clip->statusReady() || QUuid(clip->getControlUuid()).isNull()) {
        return {};
    }
    const auto type = clip->clipType();
    if (type != ClipType::Image && type != ClipType::AV && type != ClipType::Video) {
        return {};
    }
    const QFileInfo file(clip->getOriginalUrl());
    if (!file.isAbsolute() || !file.isFile() || !file.isReadable()) {
        return {};
    }
    const auto ext = file.suffix().toLower();
    if (type == ClipType::Image) {
        if (ext == u"png" || ext == u"jpg" || ext == u"jpeg") {
            return u"image"_s;
        }
    } else if ((ext == u"mp4" || ext == u"mov" || ext == u"m4v") && !file.fileName().endsWith(u".motion.mov"_s)
               && clip->originalFps() >= 1 && clip->originalFps() <= 120) {
        return u"video"_s;
    }
    return {};
}

QVariantMap describe(const Clip &clip, const QString &type)
{
    const auto size = clip->frameSize();
    QVariantMap result{{u"bin_id"_s, clip->clipId()}, {u"uuid"_s, clip->getControlUuid()}, {u"name"_s, clip->name()},
                       {u"kind"_s, type}, {u"width"_s, size.width()}, {u"height"_s, size.height()}};
    if (type == u"video") {
        result.insert(u"seconds"_s, clip->duration().seconds());
        result.insert(u"fps"_s, clip->originalFps());
    }
    return result;
}

// The bin's numeric IDs can change on reopen. Only resolve UUIDs against the
// current document, even if the project contains extra fields such as a path.
QHash<QString, Clip> linkedClips(const QJsonObject &assets)
{
    QHash<QString, Clip> result;
    if (!assets.isEmpty()) {
        const auto model = pCore->projectItemModel();
        for (const auto &id : model->getAllClipIds()) {
            const auto clip = model->getClipByBinID(id);
            if (clip) {
                result.insert(clip->getControlUuid(), clip);
            }
        }
    }
    return result;
}

QVariantMap error(const QString &message)
{
    return {{u"error"_s, message}};
}
}

QVariantList MotionAssets::candidates()
{
    QVariantList result;
    const auto model = pCore->projectItemModel();
    for (const auto &id : model->getAllClipIds()) {
        const auto clip = model->getClipByBinID(id);
        const auto type = kind(clip);
        if (!type.isEmpty()) {
            result.append(describe(clip, type));
        }
    }
    return result;
}

QVariantList MotionAssets::list(const QJsonObject &scene)
{
    const auto assets = scene.value(u"assets"_s).toObject();
    const auto clips = linkedClips(assets);
    QVariantList rows;
    for (auto it = assets.begin(); it != assets.end(); ++it) {
        const auto binding = it.value().toObject();
        const auto uuid = binding.value(u"uuid"_s).toString();
        const auto clip = clips.value(uuid);
        const auto type = binding.value(u"kind"_s).toString();
        const bool missing = !validAlias(it.key()) || type.isEmpty() || kind(clip) != type;
        auto row = missing ? QVariantMap{{u"kind"_s, type}, {u"name"_s, binding.value(u"name"_s).toString()}, {u"uuid"_s, uuid}}
                           : describe(clip, type);
        row.insert(u"missing"_s, missing);
        row.insert(u"alias"_s, it.key());
        row.insert(u"src"_s, QString(u"asset://"_s + it.key()));
        rows.append(row);
    }
    return rows;
}

QVariantMap MotionAssets::change(QJsonObject &scene, const QVariantMap &args)
{
    auto assets = scene.value(u"assets"_s).toObject();
    const auto action = args.value(u"action"_s).toString();
    const bool attach = action == u"attach_asset";
    auto key = args.value(u"alias"_s).toString();
    const auto old = assets.value(key).toObject();
    const auto expected = args.value(u"expected_uuid"_s).toString();
    if (!attach && (old.isEmpty() || old.value(u"uuid"_s).toString() != expected)) {
        return error(i18n("This media link changed. Refresh the list and try again."));
    }
    if (action == u"detach_asset") {
        assets.remove(key);
        scene.insert(u"assets"_s, assets);
        return {{u"removed"_s, key}};
    }
    const auto id = args.value(u"bin_id"_s).toString();
    const auto clip = pCore->projectItemModel()->getClipByBinID(id);
    const auto type = kind(clip);
    if (type.isEmpty() || clip->clipId() != id) {
        return error(i18n("Choose an available PNG, JPEG, MP4, MOV or M4V clip in the Project Bin."));
    }
    if (!attach && old.value(u"kind"_s).toString() != type) {
        return error(i18n("Replace an image with an image or a video with a video."));
    }
    if (attach && key.isEmpty()) {
        int number = 1;
        do {
            key = type + QString::number(number++);
        } while (assets.contains(key));
    }
    if (!validAlias(key) || (attach && assets.contains(key))) {
        return error(i18n("Choose a unique media alias starting with a letter. Use up to 64 Latin letters, digits, underscores or dashes."));
    }
    assets.insert(key, QJsonObject{{u"uuid"_s, clip->getControlUuid()}, {u"kind"_s, type}, {u"name"_s, clip->name()}});
    scene.insert(u"assets"_s, assets);
    auto result = describe(clip, type);
    result.insert(u"alias"_s, key);
    result.insert(u"src"_s, QString(u"asset://"_s + key));
    return result;
}

QJsonObject MotionAssets::resolve(const QJsonObject &scene)
{
    const auto assets = scene.value(u"assets"_s).toObject();
    const auto clips = linkedClips(assets);
    QJsonObject inputs;
    for (auto it = assets.begin(); it != assets.end(); ++it) {
        const auto binding = it.value().toObject();
        const auto clip = clips.value(binding.value(u"uuid"_s).toString());
        const auto type = kind(clip);
        if (validAlias(it.key()) && !type.isEmpty() && type == binding.value(u"kind"_s).toString()) {
            inputs.insert(u"asset://"_s + it.key(), QJsonObject{{u"path"_s, clip->getOriginalUrl()}, {u"kind"_s, type},
                                                               {u"fps"_s, type == u"video" ? clip->originalFps() : 0.},
                                                               {u"seconds"_s, type == u"video" ? clip->duration().seconds() : 0.}});
        }
    }
    return inputs;
}
