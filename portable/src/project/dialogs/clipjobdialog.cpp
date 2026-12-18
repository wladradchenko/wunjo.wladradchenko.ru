// SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "clipjobdialog.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QDir>
#include <QFileInfo>
#include <utility>

using namespace Qt::StringLiterals;

ClipJobDialog::ClipJobDialog(QVariantMap initial)
    : m_initial(std::move(initial))
{
}

QUrl ClipJobDialog::directory(const QString &path) const
{
    const QFileInfo info(path);
    return fileUrl(path.isEmpty() ? QDir::homePath() : info.isDir() ? info.absoluteFilePath() : info.absolutePath());
}

QUrl ClipJobDialog::fileUrl(const QString &path) const
{
    return QUrl::fromLocalFile(path);
}

QString ClipJobDialog::localPath(const QUrl &url) const
{
    return url.toLocalFile();
}

void ClipJobDialog::accept(const QVariantMap &values)
{
    m_result = values;
}

CutClipDialog::CutClipDialog(const QString &path, const QString &info, const QString &video, const QString &audio, bool videoCopy, bool audioCopy,
                             const QString &source)
    : m_source(source)
    , m_suffix(QFileInfo(path).suffix())
{
    QStringList warnings;
    if (!videoCopy && !video.isEmpty()) {
        warnings << i18n("Cannot copy video codec %1, will re-encode.", video);
    }
    if (!audioCopy && !audio.isEmpty()) {
        warnings << i18n("Cannot copy audio codec %1, will re-encode.", audio);
    }
    m_initial = {{u"path"_s, path}, {u"info"_s, info}, {u"video"_s, video}, {u"audio"_s, audio}, {u"videoCopy"_s, videoCopy},
                 {u"audioCopy"_s, audioCopy}, {u"warning"_s, warnings.join(u'\n')}, {u"add"_s, WunjoSettings::add_new_clip()}};
}

QString CutClipDialog::outputError(const QString &path) const
{
    const QFileInfo output(path);
    if (!m_source.isEmpty() && output == QFileInfo(m_source)) {
        return i18n("You cannot overwrite original clip.");
    }
    if (path.trimmed().isEmpty() || output.isDir() || !output.dir().exists()) {
        return i18n("Check the destination file and folder.");
    }
    return {};
}

bool CutClipDialog::exists(const QString &path) const
{
    return QFileInfo::exists(path);
}

QString CutClipDialog::destination(const QString &path, const QString &video, const QString &audio) const
{
    if (path.isEmpty()) {
        return {};
    }
    const QFileInfo info(path);
    const auto suffix = video == u"copy" && audio == u"copy" ? m_suffix : u"mov"_s;
    const auto stem = info.suffix().isEmpty() ? path : path.left(path.size() - info.suffix().size() - 1);
    return suffix.isEmpty() ? stem : QString(stem + u'.' + suffix);
}

QString CutClipDialog::parameters(const QString &video, const QString &audio) const
{
    if (audio.isEmpty()) {
        return video.isEmpty() ? QString() : u"-an -c:v %1"_s.arg(video);
    }
    return video.isEmpty() ? u"-vn -c:a %1"_s.arg(audio) : u"-c:a %1 -c:v %2"_s.arg(audio, video);
}

SceneDetectionDialog::SceneDetectionDialog(const QVariantList &categories)
    : ClipJobDialog({{u"categories"_s, categories}, {u"threshold"_s, WunjoSettings::scenesplitthreshold()},
                     {u"markers"_s, WunjoSettings::scenesplitmarkers()}, {u"ranges"_s, WunjoSettings::scenesplitrangemarkers()},
                     {u"subclips"_s, WunjoSettings::scenesplitsubclips()}})
{
}

CustomJobDialog::CustomJobDialog(const QMap<QString, QString> &job)
{
    QVariantList fields;
    for (int i = 1; i <= 2; ++i) {
        const auto key = u"param%1"_s.arg(i);
        if (!job.value(u"parameters"_s).contains(u"{%1}"_s.arg(key))) {
            continue;
        }
        const auto type = job.value(key + u"type"_s);
        fields.append(QVariantMap{{u"key"_s, QString(key + u"value"_s)}, {u"type"_s, type}, {u"name"_s, job.value(key + u"name"_s)},
                                  {u"choices"_s, job.value(key + u"list"_s).split(u"  "_s)}});
    }
    m_initial = {{u"name"_s, job.value(u"description"_s)}, {u"details"_s, job.value(u"details"_s)}, {u"fields"_s, fields}};
}

bool CustomJobDialog::hasParameters() const
{
    return !m_initial.value(u"fields"_s).toList().isEmpty();
}

QMap<QString, QString> CustomJobDialog::parameters() const
{
    QMap<QString, QString> values;
    if (result()) {
        const auto fields = m_initial.value(u"fields"_s).toList();
        for (const auto &entry : fields) {
            const auto field = entry.toMap();
            const QString key = field.value(u"key"_s).toString();
            values.insert(key, field.value(u"type"_s).toString() == u"frame" ? u"%tmpfile"_s : result()->value(key).toString());
        }
    }
    return values;
}
