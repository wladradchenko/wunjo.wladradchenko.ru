/*
SPDX-FileCopyrightText: 2015 Jean-Baptiste Mardelle <jb@kdenlive.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "project/dialogs/filepicker.h"
#include "clipcreationdialog.h"
#include "dialogs/userprompt.h"
#include "bin/bin.h"
#include "bin/bincommands.h"
#include "bin/clipcreator.hpp"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "filefilter.h"
#include "glaxnimatelauncher.h"
#include "wunjo_debug.h"
#include "wunjosettings.h"
#include "project/dialogs/projectdialog.h"
#include "project/dialogs/slideshowdialog.h"
#include "titler/titleeditor.h"
#include "titler/textclip.h"
#include "utils/qcolorutils.h"
#include "project/dialogs/clipduration.h"
#include "project/dialogs/clipjobdialog.h"
#include "xml/xml.hpp"

#include "project/dialogs/mediapicker.h"
#include <KFileItem>
#include <KLocalizedString>
#include <KRecentDirs>

#include <QDir>
#include <QGuiApplication>
#include <QSaveFile>
#include <QStandardPaths>
#include <QWindow>

#include <limits>
#include <utility>


// static
void ClipCreationDialog::createColorClip(WunjoDoc *doc, const QString &parentFolder, std::shared_ptr<ProjectItemModel> model,
                                         const std::function<void(const QString &)> &readyCallBack, int suggestedDuration)
{
    const int defaultDuration = pCore->getDurationFromString(WunjoSettings::color_duration());
    ColorClipDialog dialog(doc->timecode(), WunjoSettings::frametimecode(), WunjoSettings::colorclipcolor(), defaultDuration, suggestedDuration);
    ProjectDialog::exec(Core::sharedQmlEngine(), pCore->bin()->ownerWindow(), QStringLiteral("ColorClipWindow"), &dialog);
    if (dialog.accepted()) {
        WunjoSettings::setColorclipcolor(dialog.color());
        ClipCreator::createColorClip(dialog.resource(), dialog.duration(), dialog.name(), parentFolder, std::move(model), readyCallBack);
    }
}

void ClipCreationDialog::createAnimationClip(WunjoDoc *doc, const QString &parentId, const std::function<void(const QString &)> &readyCallBack,
                                             int suggestedDuration)
{
    if (!GlaxnimateLauncher::instance().checkInstalled()) {
        return;
    }
    QDir dir;
    QString path = KRecentDirs::dir(QStringLiteral(":WunjoAnimationFolder"));
    if (path.isEmpty()) {
        dir = QDir(doc->projectDataFolder());
        if (!dir.cd("animations")) {
            dir.mkpath("animations");
            dir.cd("animations");
        }
    } else {
        dir = QDir(path);
    }
    QString fileName("animation-0001.rawr");
    int ix = 2;
    while (dir.exists(fileName) && ix < 9999) {
        QString number = QString::number(ix).rightJustified(4, '0');
        number.prepend(QStringLiteral("animation-"));
        number.append(QStringLiteral(".rawr"));
        fileName = number;
        ix++;
    }
    const int defaultDuration = doc->getFramePos(doc->timecode().getTimecode(GenTime(5, doc->timecode().fps())));
    const int duration = suggestedDuration > 0 ? qMin(suggestedDuration, defaultDuration) : defaultDuration;
    ClipDuration clock(doc->timecode(), WunjoSettings::frametimecode());
    ClipJobDialog dialog({{QStringLiteral("clock"), QVariant::fromValue(&clock)},
                          {QStringLiteral("path"), dir.absoluteFilePath(fileName)},
                          {QStringLiteral("duration"), duration}});
    ProjectDialog::exec(Core::sharedQmlEngine(), QGuiApplication::focusWindow(), QStringLiteral("AnimationClipWindow"), &dialog);
    if (!dialog.result()) {
        return;
    }
    fileName = dialog.result()->value(QStringLiteral("path")).toString();
    fileName = FilePicker::resolveConflict(fileName);
    if (fileName.isEmpty()) {
        return;
    }
    KRecentDirs::add(QStringLiteral(":WunjoAnimationFolder"), QFileInfo(fileName).absolutePath());
    const int frameLength = dialog.result()->value(QStringLiteral("duration")).toInt() - 1;
    // Params: duration, framerate, width, height
    const QString templateRawr =
        QString(
            "{ \"animation\": { \"__type__\": \"MainComposition\", \"animation\": { \"__type__\": \"AnimationContainer\", \"first_frame\": 0, \"last_frame\": "
            "%1 }, \"fps\": %2, \"group_color\": \"#00000000\", \"height\": %4, \"locked\": false, \"name\": \"Animation\", \"shapes\": [ { \"__type__\": "
            "\"Layer\", \"animation\": { \"__type__\": \"AnimationContainer\", \"first_frame\": 0, \"last_frame\": %1 }, \"group_color\": \"#00000000\", "
            "\"locked\": false, \"mask\": { \"__type__\": \"MaskSettings\", \"inverted\": false, \"mask\": \"NoMask\" }, \"name\": \"Layer\", \"opacity\": { "
            "\"value\": 1 }, \"parent\": null, \"render\": true, \"shapes\": [ ], \"transform\": { \"__type__\": \"Transform\", \"anchor_point\": { \"value\": "
            "{ \"x\": 160, \"y\": 160 } }, \"position\": { \"value\": { \"x\": 160, \"y\": 160 } }, \"rotation\": { \"value\": 0 }, \"scale\": { \"value\": { "
            "\"x\": 1, \"y\": 1 } } }, \"uuid\": \"39cd3d4c-2a87-4af9-b52c-704f2c320aa3\", \"visible\": true } ], \"uuid\": "
            "\"b85ac6be-7935-45b9-9a62-7347d1cdf972\", \"visible\": true, \"width\": %3 }, \"assets\": { \"__type__\": \"Assets\", \"colors\": { \"__type__\": "
            "\"NamedColorList\", \"name\": \"\", \"uuid\": \"af0a82b1-daff-404d-9c91-aecdf1a7b1ba\", \"values\": [ ] }, \"fonts\": { \"__type__\": "
            "\"FontList\", \"name\": \"\", \"uuid\": \"af90956d-af34-4a81-9ab5-fa6d0520f96c\", \"values\": [ ] }, \"gradient_colors\": { \"__type__\": "
            "\"GradientColorsList\", \"name\": \"\", \"uuid\": \"eb84adf9-92de-44c5-a7c6-52e9390473c1\", \"values\": [ ] }, \"gradients\": { \"__type__\": "
            "\"GradientList\", \"name\": \"\", \"uuid\": \"096ffcf6-60a0-46e5-964e-752cb64a7607\", \"values\": [ ] }, \"images\": { \"__type__\": "
            "\"BitmapList\", \"name\": \"\", \"uuid\": \"333b9e0c-4825-4108-9de4-2a64f2dbb523\", \"values\": [ ] }, \"name\": \"\", \"precompositions\": { "
            "\"__type__\": \"PrecompositionList\", \"name\": \"\", \"uuid\": \"cca2c63d-5295-4ab2-ae32-72e58af6f3e0\", \"values\": [ ] }, \"uuid\": "
            "\"d7ac670a-6dc6-4ad9-8e3a-26348903a7e1\" }, \"format\": { \"format_version\": 7, \"generator\": \"Glaxnimate\", \"generator_version\": "
            "\"0.5.3-51-g110a1d77\" }, \"info\": { \"author\": \"\", \"description\": \"\", \"keywords\": [ ] }, \"metadata\": { } }")
            .arg(frameLength)
            .arg(QString::number(doc->timecode().fps()))
            .arg(pCore->getCurrentFrameSize().width())
            .arg(pCore->getCurrentFrameSize().height());
    QSaveFile file(fileName);
    const auto data = templateRawr.toUtf8();
    if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit()) {
        Prompt::error(QGuiApplication::focusWindow(), i18n("Could not write %1.", fileName), {}, file.errorString());
        return;
    }
    GlaxnimateLauncher::instance().openFile(fileName);
    // Add clip to project
    QDomDocument xml;
    QDomElement prod = xml.createElement(QStringLiteral("producer"));
    xml.appendChild(prod);
    prod.setAttribute(QStringLiteral("type"), int(ClipType::Animation));
    int id = pCore->projectItemModel()->getFreeClipId();
    prod.setAttribute(QStringLiteral("id"), QString::number(id));
    QMap<QString, QString> properties;
    if (!parentId.isEmpty()) {
        properties.insert(QStringLiteral("wunjo:folderid"), parentId);
    }
    properties.insert(QStringLiteral("mlt_service"), QStringLiteral("glaxnimate"));
    properties.insert(QStringLiteral("resource"), fileName);
    Xml::addXmlProperties(prod, properties);
    QString clipId = QString::number(id);
    pCore->projectItemModel()->requestAddBinClip(clipId, xml.documentElement(), parentId, i18n("Create Animation clip"), readyCallBack);
}

const QString ClipCreationDialog::createPlaylistClip(const QString &name, std::pair<int, int> tracks, const QString &parentFolder,
                                                     std::shared_ptr<ProjectItemModel> model, const std::function<void(const QString &)> &readyCallBack,
                                                     int suggestedDuration)
{
    return ClipCreator::createPlaylistClip(name, tracks, parentFolder, model, readyCallBack);
}

void ClipCreationDialog::createQTextClip(const QString &parentId, Bin *bin, ProjectClip *clip, const std::function<void(const QString &)> &readyCallBack,
                                         int suggestedDuration)
{
    TitleEditor editor(pCore->currentDoc()->projectDataFolder() + QStringLiteral("/titles"));
    const int frames = qRound(5 * pCore->getCurrentFps());
    QVariantMap fields{{"name", clip ? clip->clipName() : i18n("Text Clip")},
                       {"duration", clip                    ? int(clip->frameDuration())
                                    : suggestedDuration > 0 ? qMin(frames, suggestedDuration)
                                                            : frames}};
    if (clip) {
        for (const auto &key : TextClip::properties) {
            const auto value = clip->getProducerProperty(key);
            fields[key] = key.endsWith("colour") ? QColorUtils::stringToColor(value).name(QColor::HexArgb) : value;
        }
    }
    const auto result = editor.clipDialog(bin->ownerWindow(), false, fields);
    if (!result.isEmpty()) {
        QMap<QString, QString> properties;
        for (const auto &key : TextClip::properties)
            properties.insert(key, result[key].toString());
        properties.insert(QStringLiteral("wunjo:clipname"), result["name"].toString());
        if (!parentId.isEmpty()) {
            properties.insert(QStringLiteral("wunjo:folderid"), parentId);
        }
        int newDuration = result["duration"].toInt();
        if (clip && (newDuration != clip->getFramePlaytime())) {
            // duration changed, we need to update duration
            properties.insert(QStringLiteral("out"), clip->framesToTime(newDuration - 1));
            int currentLength = clip->getProducerDuration();
            if (currentLength != newDuration) {
                properties.insert(QStringLiteral("wunjo:duration"), clip->framesToTime(newDuration));
                properties.insert(QStringLiteral("length"), QString::number(newDuration));
            }
        }

        properties.insert(QStringLiteral("mlt_service"), QStringLiteral("qtext"));
        if (clip) {
            bin->slotEditClipCommand(clip->AbstractProjectItem::clipId(), clip->currentProperties(properties), properties);
        } else {
            QDomDocument xml;
            QDomElement prod = xml.createElement(QStringLiteral("producer"));
            xml.appendChild(prod);
            prod.setAttribute(QStringLiteral("type"), int(ClipType::QText));
            int id = pCore->projectItemModel()->getFreeClipId();
            prod.setAttribute(QStringLiteral("id"), QString::number(id));

            prod.setAttribute(QStringLiteral("in"), QStringLiteral("0"));
            prod.setAttribute(QStringLiteral("out"), newDuration - 1);
            Xml::addXmlProperties(prod, properties);
            QString clipId = QString::number(id);
            pCore->projectItemModel()->requestAddBinClip(clipId, xml.documentElement(), parentId, i18n("Create Text clip"), readyCallBack);
        }
    }
}

// static
void ClipCreationDialog::createSlideshowClip(const Timecode &timecode, const QString &parentId, const std::shared_ptr<ProjectItemModel> &model,
                                             const QString &source, const std::function<void(const QString &)> &readyCallBack)
{
    const QString recentKey = QStringLiteral(":WunjoSlideShowFolder");
    SlideshowDialog dialog(timecode, source.isEmpty() ? KRecentDirs::dir(recentKey) : source, pCore->getLumasForProfile());
    ProjectDialog::exec(Core::sharedQmlEngine(), pCore->bin()->ownerWindow(), QStringLiteral("SlideshowWindow"), &dialog);
    if (!dialog.accepted()) {
        return;
    }
    if (source.isEmpty()) {
        KRecentDirs::add(recentKey, QFileInfo(dialog.resource()).absolutePath());
        WunjoSettings::setSlideshowmimeextension(dialog.extension());
    }
    ClipCreator::createSlideshowClip(dialog.resource(), dialog.duration(), dialog.name(), parentId, dialog.properties(), model, readyCallBack);
}

void ClipCreationDialog::createTitleClip(WunjoDoc *doc, const QString &parentFolder, const QString &templatePath, std::shared_ptr<ProjectItemModel> model,
                                         const std::function<void(const QString &)> &readyCallBack, int suggestedDuration)
{
    TitleEditor editor(doc->projectDataFolder() + QStringLiteral("/titles"), pCore->getMonitor(Wunjo::ProjectMonitor));
    if (!templatePath.isEmpty() && !editor.load(templatePath)) {
        pCore->displayMessage(i18n("Cannot open title template"), ErrorMessage);
        return;
    }
    if (suggestedDuration > 0) editor.setDuration(qMin(suggestedDuration, editor.duration()));
    if (editor.exec(pCore->bin()->ownerWindow()) == TitleEditor::Accepted) {
        const auto name = editor.titleSuggest();
        ClipCreator::createTitleClip({{QStringLiteral("xmldata"), editor.xml().toString()}}, editor.duration(), name.isEmpty() ? i18n("Title clip") : name,
                                     parentFolder, std::move(model), readyCallBack);
    }
}

void ClipCreationDialog::createTitleTemplateClip(WunjoDoc *doc, const QString &parentFolder, std::shared_ptr<ProjectItemModel> model,
                                                 const std::function<void(const QString &)> &readyCallBack, int suggestedDuration)
{

    TitleEditor editor(doc->projectDataFolder() + QStringLiteral("/titles"));
    const auto result = editor.clipDialog(pCore->bin()->ownerWindow(), true, {});
    if (!result.isEmpty()) {
        const QString text = result["text"].toString();
        QString templateClipName = text.simplified();
        while (templateClipName.length() > 28 && templateClipName.contains(QLatin1Char(' '))) {
            templateClipName = templateClipName.section(QLatin1Char(' '), 0, -2);
        }
        if (templateClipName.length() > 28) {
            templateClipName.resize(25);
            templateClipName.append(QStringLiteral("…"));
        }
        if (templateClipName.isEmpty()) {
            templateClipName = i18n("Template title clip");
        }
        ClipCreator::createTitleTemplate(result["path"].toString(), text, templateClipName, parentFolder, std::move(model), readyCallBack, suggestedDuration);
    }
}


void ClipCreationDialog::createClipsCommand(WunjoDoc *doc, const QString &parentFolder, const std::shared_ptr<ProjectItemModel> &model,
                                            const std::function<void(const QString &)> &readyCallBack, int suggestedDuration)
{
    QString clipFolder = KRecentDirs::dir(QStringLiteral(":WunjoClipFolder"));
    if (!QFileInfo::exists(clipFolder)) {
        clipFolder = QStandardPaths::writableLocation(QStandardPaths::MoviesLocation);
    }
    const auto filters = FileFilter::Builder().defaultCategories().toQFilter().split(QStringLiteral(";;"));
    MediaPicker picker({{QStringLiteral("title"), i18nc("@title:window", "Add Clip or Folder")},
                        {QStringLiteral("folder"), clipFolder}, {QStringLiteral("filters"), filters}, {QStringLiteral("saving"), false},
                        {QStringLiteral("sequence"), WunjoSettings::autoimagesequence()}, {QStringLiteral("flatten"), WunjoSettings::ignoresubdirstructure()}});
    if (!picker.run(pCore->bin()->ownerWindow())) {
        return;
    }
    const auto &result = *picker.result();
    WunjoSettings::setAutoimagesequence(result.value(QStringLiteral("sequence")).toBool());
    WunjoSettings::setIgnoresubdirstructure(result.value(QStringLiteral("flatten")).toBool());
    auto list = result.value(QStringLiteral("urls")).value<QList<QUrl>>();
    if (!list.isEmpty()) {
        KRecentDirs::add(QStringLiteral(":WunjoClipFolder"), list.constFirst().adjusted(QUrl::RemoveFilename).toLocalFile());
    }
    if (WunjoSettings::autoimagesequence() && list.count() >= 1) {
        // Check for image sequence
        const QUrl &url = list.at(0);
        QString fileName = url.fileName().section(QLatin1Char('.'), 0, -2);
        if (!fileName.isEmpty() && fileName.at(fileName.size() - 1).isDigit()) {
            KFileItem item(url);
            if (item.mimetype().startsWith(QLatin1String("image"))) {
                // import as sequence if we found more than one image in the sequence
                const auto sequence = ImageSequence::scan(url.toLocalFile(), {});
                const auto count = sequence.files.size();
                if (count > 1) {
                    // get image sequence base name
                    while (fileName.size() > 0 && fileName.at(fileName.size() - 1).isDigit()) {
                        fileName.chop(1);
                    }

                    const int ttl = doc->getFramePos(doc->timecode().reformatSeparators(WunjoSettings::sequence_duration()));
                    if (ttl <= 0 || count > std::numeric_limits<int>::max() / ttl) {
                        Prompt::error(nullptr, i18n("Invalid image sequence duration."));
                        return;
                    }
                    QMap<QString, QString> properties;
                    properties[QStringLiteral("ttl")] = QString::number(ttl);
                    properties[QStringLiteral("loop")] = QString::number(0);
                    properties[QStringLiteral("crop")] = QString::number(0);
                    properties[QStringLiteral("fade")] = QString::number(0);
                    properties[QStringLiteral("luma_duration")] =
                        QString::number(doc->getFramePos(doc->timecode().getTimecodeFromFrames(int(ceil(doc->timecode().fps())))));
                    ClipCreator::createSlideshowClip(sequence.resource, ttl * int(count), fileName, parentFolder, properties, model, readyCallBack);
                    return;
                }
            }
        }
    }
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    const QString id = ClipCreator::createClipsFromList(list, true, parentFolder, model, undo, redo, readyCallBack);

    // We reset the state of the "don't ask again" for the question about removable devices
    Prompt::forget(QStringLiteral("removable"));
    if (!id.isEmpty()) {
        pCore->pushUndo(undo, redo, i18np("Add clip", "Add clips", list.size()));
    }
}
