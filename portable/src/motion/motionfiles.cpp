// SPDX-License-Identifier: GPL-3.0-only
#include "motionfiles.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QUuid>
#include <QTemporaryDir>
#include <QSet>
#include <algorithm>

using namespace Qt::StringLiterals;

namespace MotionFiles {
bool validName(const QString &name)
{
    static const QRegularExpression pattern(uR"(^[\p{L}\p{N}_-][\p{L}\p{N}_ -]{0,63}\z)"_s);
    static const QRegularExpression reserved(uR"(^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]|node_modules)$)"_s, QRegularExpression::CaseInsensitiveOption);
    return pattern.match(name).hasMatch() && !name.endsWith(u' ') && !reserved.match(name).hasMatch();
}

bool validPath(const QString &path)
{
    auto parts = path.split(u'/');
    const QFileInfo file(parts.last());
    if (parts.size() > 9 || !QStringList{u"jsx"_s, u"js"_s, u"json"_s}.contains(file.suffix()) || path.contains(u'\\')) {
        return false;
    }
    parts.last() = file.completeBaseName();
    return std::all_of(parts.cbegin(), parts.cend(), validName);
}

bool validScene(const QJsonObject &files)
{
    if (!files.contains(u"Scene.jsx"_s) || files.size() > 100) {
        return false;
    }
    qsizetype bytes = 0;
    QSet<QString> paths;
    for (auto it = files.begin(); it != files.end(); ++it) {
        const auto size = it.value().toString().toUtf8().size();
        const auto path = it.key().normalized(QString::NormalizationForm_C).toCaseFolded();
        const auto maxSize = path.endsWith(u".json") ? 4 * 1024 * 1024 : 128 * 1024;
        bytes += size;
        if (!validPath(it.key()) || !it.value().isString() || size > maxSize || bytes > 6 * 1024 * 1024 || paths.contains(path)) {
            return false;
        }
        paths.insert(path);
    }
    return true;
}

QString revision(const QString &source)
{
    return QString::fromLatin1(QCryptographicHash::hash(source.toUtf8(), QCryptographicHash::Sha256).toHex());
}

QVariantMap guidance(const QString &runtime, const QString &name)
{
    // Separate from project skills. A request may only name a shipped document.
    const QDir folder(runtime + u"/guidance/skills"_s);
    QVariantList skills;
    if (!runtime.isEmpty()) {
        for (const auto &file : folder.entryInfoList({u"*.md"_s}, QDir::Files | QDir::NoSymLinks, QDir::Name)) {
            const auto key = file.completeBaseName();
            if (!name.isEmpty() && name != key) {
                continue;
            }
            QFile source(file.absoluteFilePath());
            if (!source.open(QIODevice::ReadOnly | QIODevice::Text)) {
                continue;
            }
            const auto text = QString::fromUtf8(source.readAll());
            if (!name.isEmpty()) {
                return {{u"name"_s, key}, {u"source"_s, text}};
            }
            const auto hint = text.section(u"description: "_s, 1, 1).section(u'\n', 0, 0);
            skills.append(QVariantMap{{u"name"_s, key}, {u"hint"_s, hint}});
        }
    }
    if (!name.isEmpty() || skills.isEmpty()) {
        return {{u"error"_s, u"Motion skill unavailable"_s}};
    }
    return {{u"skills"_s, skills}};
}

QJsonObject example(const QString &runtime)
{
    if (runtime.isEmpty()) {
        return {};
    }
    const QDir dir(runtime + u"/example"_s);
    QJsonObject files;
    // Older installations may still have chart assets beside the blank template.
    for (const auto &name : {u"Scene.jsx"_s, u"motion.json"_s}) {
        QFile file(dir.filePath(name));
        if (QFileInfo(file).isSymLink() || !file.open(QIODevice::ReadOnly)) {
            return {};
        }
        files.insert(name, QString::fromUtf8(file.readAll()));
    }
    return files;
}

bool validId(const QString &id)
{
    const QUuid uuid(id);
    return !uuid.isNull() && uuid.toString(QUuid::WithoutBraces) == id;
}

static QString legacyId(const QString &name)
{
    // Projects from the first prototype stored file maps directly under their titles.
    static const QUuid ns(u"8d332ac7-38fc-4512-b220-014beccbec25"_s);
    return QUuid::createUuidV5(ns, name.toUtf8()).toString(QUuid::WithoutBraces);
}

QJsonObject decodeScenes(const QString &json)
{
    const auto stored = QJsonDocument::fromJson(json.toUtf8()).object();
    auto scenes = stored;
    for (auto it = stored.begin(); it != stored.end(); ++it) {
        const auto files = it.value().toObject();
        if (files.contains(u"Scene.jsx"_s) && validName(it.key()) && validScene(files)) {
            const auto id = legacyId(it.key());
            if (!scenes.contains(id)) {
                scenes.remove(it.key());
                scenes.insert(id, QJsonObject{{u"name"_s, it.key()}, {u"files"_s, files}, {u"legacy"_s, true}});
            }
        }
    }
    return scenes;
}

QString addScene(QJsonObject &scenes, const QString &name, const QJsonObject &files)
{
    const auto id = QUuid::createUuid().toString(QUuid::WithoutBraces);
    scenes.insert(id, QJsonObject{{u"name"_s, name}, {u"files"_s, files}});
    return id;
}

bool exportScene(const QString &parent, const QString &sceneId, const QJsonObject &files, const QJsonObject &assets)
{
    const QDir dir(parent);
    if (parent.isEmpty() || !dir.exists() || !validId(sceneId) || !validScene(files) || dir.exists(sceneId)) {
        return false;
    }
    QTemporaryDir staging(dir.filePath(u".motion-XXXXXX"_s));
    if (!staging.isValid()) {
        return false;
    }
    for (auto it = files.begin(); it != files.end(); ++it) {
        QFile file(staging.filePath(it.key()));
        const auto bytes = it.value().toString().toUtf8();
        if (!QDir().mkpath(QFileInfo(file).absolutePath()) || !file.open(QIODevice::WriteOnly | QIODevice::NewOnly) || file.write(bytes) != bytes.size()) {
            return false;
        }
    }
    if (!assets.isEmpty()) {
        QFile links(staging.filePath(u".motion-assets.json"_s));
        const auto bytes = QJsonDocument(assets).toJson();
        if (!links.open(QIODevice::WriteOnly | QIODevice::NewOnly) || links.write(bytes) != bytes.size()) {
            return false;
        }
    }
    if (!QDir().rename(staging.path(), dir.filePath(sceneId))) {
        return false;
    }
    staging.setAutoRemove(false);
    return true;
}

QString idFromMedia(QString path, const QJsonObject &scenes)
{
    const auto suffix = u".motion.mov"_s;
    if (!path.endsWith(suffix)) {
        return {};
    }
    path.replace(u'\\', u'/');
    const auto stem = path.section(u'/', -1).chopped(suffix.size());
    const auto id = stem.right(36);
    if (stem.chopped(id.size()).endsWith(u"--") && validId(id) && scenes.contains(id)) {
        return id;
    }
    // Only recognize title-based renders in the old app-managed directory layout.
    if (path.section(u'/', -5, -5) == u"motion-workspaces" && validId(path.section(u'/', -4, -4))
        && path.section(u'/', -3, -3) == u"renders" && validId(path.section(u'/', -2, -2))) {
        const auto oldId = legacyId(stem);
        if (scenes.value(oldId).toObject().value(u"legacy"_s).toBool()) {
            return oldId;
        }
    }
    return {};
}
}
