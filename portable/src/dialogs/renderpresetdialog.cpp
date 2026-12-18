/*
    SPDX-FileCopyrightText: 2022 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#include "renderpresetdialog.h"
#include "core.h"
#include "profiles/profilemodel.hpp"
#include "renderpresets/renderpresetmodel.hpp"
#include "renderpresets/renderpresetrepository.hpp"
#include "utils/uiutils.h"
#include "wunjosettings.h"
#include <KLocalizedString>
#include <numeric>

namespace {
const QStringList managedKeys{
    "f", "acodec", "vcodec", "width", "height", "s", "r", "frame_rate_num", "frame_rate_den", "crf", "vb", "vminrate", "vmaxrate",
    "vglobal_quality", "vq", "vqp", "rc", "cbr", "g", "bf", "progressive", "top_field_first", "qscale", "vbufsize", "qmin", "qp_i",
    "qp_p", "qp_b", "ab", "aq", "compression_level", "vbr", "ar", "display_aspect_num", "display_aspect_den", "sample_aspect_num",
    "sample_aspect_den", "aspect", "sc_threshold", "strict_gop", "keyint_min", "channels"};

int kilobits(QString value, const QString &fallback)
{
    if (value.startsWith('%') || value.isEmpty()) {
        return fallback.toInt();
    }
    return value.replace('k', "").replace('M', "000").toInt();
}

double audioQuality(const QString &codec, double value, bool toPercent = false)
{
    if (codec == "aac") {
        return toPercent ? (value - 0.1) * 100 / 1.9 : 0.1 + 1.9 * value / 100;
    }
    if (codec == "vorbis" || codec == "libvorbis") {
        return toPercent ? value * 10 : qRound(value / 10);
    }
    if (codec == "libmp3lame") {
        return toPercent ? (9 - value) / 0.09 : qRound(9 - value * 0.09);
    }
    return value;
}

void readFrameRate(QVariantMap &v, const RenderPresetParams &params)
{
    const auto &project = pCore->getCurrentProfile();
    int num = params.value("frame_rate_num").toInt();
    int den = params.value("frame_rate_den").toInt();
    const QString rate = params.value("r");
    if (rate.contains('/')) {
        num = rate.section('/', 0, 0).toInt();
        den = rate.section('/', 1, 1).toInt();
    } else if (rate.toDouble() > 0) {
        const double fps = rate.toDouble();
        den = 1000;
        num = qRound(fps * den);
        for (int base : {24000, 30000, 48000, 60000}) {
            if (qAbs(fps - base / 1001.0) < 0.005) {
                num = base;
                den = 1001;
                break;
            }
        }
    }
    const bool fixed = num > 0 && den > 0;
    v["withFps"] = fixed;
    v["fpsNum"] = fixed ? num : project->frame_rate_num();
    v["fpsDen"] = fixed ? den : project->frame_rate_den();
}

QStringList videoEncoding(const QString &codec, int rate, int buffer, int gop, bool fixed)
{
    using Rate = RenderPresetParams;
    const bool nvenc = codec.contains("nvenc");
    const bool amf = codec.endsWith("_amf");
    const bool vp = codec.startsWith("libvpx") || codec.startsWith("libaom-");
    const bool crf = codec == "libx265" || codec.startsWith("libx264") || codec.startsWith("libsvtav1") || vp;
    const bool vaapi = codec.endsWith("_vaapi");
    QStringList params;
    switch (rate) {
    case Rate::Average:
        params << "vb=%bitrate+'k'";
        break;
    case Rate::Constant:
        if (nvenc) {
            params << "cbr=1";
        } else if (amf) {
            params << "rc=cbr";
        }
        if (codec == "libx265") {
            params << "vb=%bitrate";
        } else {
            params << "vb=%bitrate+'k'" << "vminrate=%bitrate+'k'" << "vmaxrate=%bitrate+'k'";
        }
        break;
    case Rate::Quality:
        if (nvenc) {
            params << "rc=constqp" << "vqp=%quality" << "vq=%quality";
        } else if (amf) {
            params << "rc=cqp" << "qp_i=%quality" << "qp_p=%quality" << "qp_b=%quality" << "vq=%quality";
        } else if (crf) {
            params << "crf=%quality";
            if (vp) {
                params << "vb=0";
            }
        } else if (vaapi) {
            params << "vglobal_quality=%quality" << "vq=%quality";
        } else {
            params << "qscale=%quality";
        }
        break;
    case Rate::Constrained:
        if (nvenc || amf) {
            if (amf) {
                params << "rc=vbr_peak";
            }
            params << "qmin=%quality" << "vb=%cvbr";
        } else if (crf) {
            params << "crf=%quality";
        } else if (codec.endsWith("_qsv") || codec.endsWith("_videotoolbox")) {
            params << "vb=%cvbr";
        } else if (vaapi) {
            params << "vb=%bitrate+'k'" << "vglobal_quality=%quality" << "vq=%quality";
        } else {
            params << "qscale=%quality";
        }
        params << "vmaxrate=%bitrate+'k'";
        break;
    }
    if (rate == Rate::Constant || rate == Rate::Constrained) {
        params << QStringLiteral("vbufsize=%1").arg(buffer * 8192);
    }
    if (gop > 0) {
        params << QStringLiteral("g=%1").arg(gop);
    }
    if (gop > 1 && fixed) {
        params << (vp ? QStringLiteral("keyint_min=%1").arg(gop) : QStringLiteral("sc_threshold=0"));
        if (nvenc || amf) {
            params << "strict_gop=1";
        }
    }
    return params;
}

QStringList audioEncoding(const QString &codec, int rate)
{
    QStringList params;
    if (codec.startsWith("pcm_")) {
        return params;
    }
    if (rate == RenderPresetParams::Average || rate == RenderPresetParams::Constant) {
        params << "ab=%audiobitrate+'k'";
        if (codec == "libopus") {
            params << (rate == RenderPresetParams::Constant ? "vbr=off" : "vbr=constrained");
        }
    } else if (rate == RenderPresetParams::Quality) {
        if (codec == "libopus") {
            params << "vbr=on" << "compression_level=%audioquality";
        } else {
            params << "aq=%audioquality";
        }
    }
    return params;
}
}

QVariantMap RenderPresetEditor::draft(const QString &source, bool edit) const
{
    const auto &repo = RenderPresetRepository::get();
    const auto *preset = repo->presetExists(source) ? repo->getPreset(source).get() : nullptr;
    auto p = preset ? preset->params() : RenderPresetParams{};
    const auto &project = pCore->getCurrentProfile();
    const auto groups = repo->getAllCategories();
    const QString group = preset && groups.contains(preset->groupId()) ? preset->groupId() : QStringLiteral("custom");
    const QString format = p.value("f", "mp4");
    const QString audio = p.value("acodec", preset ? "" : "aac");
    const QString video = p.value("vcodec", preset ? "" : "libx264");
    QVariantMap v{{"name", source}, {"oldName", edit && preset && preset->editable() ? source : QString()},
                  {"groups", QStringList(groups.values())}, {"groupIds", QStringList(groups.keys())}, {"group", group},
                  {"formats", repo->supportedFormats()}, {"audioCodecs", repo->acodecs()}, {"videoCodecs", repo->vcodecs()},
                  {"format", format}, {"extension", preset ? preset->extension() : format}, {"video", video}, {"audio", audio},
                  {"manual", preset && preset->isManual()}, {"showParameters", WunjoSettings::showRenderTextParameters()},
                  {"parameters", p.toString()}, {"speeds", preset ? preset->speeds().join('\n') : QString()},
                  {"extra", preset ? preset->params(managedKeys).toString() : QString()},
                  {"qualities", preset ? preset->videoQualities().join(',') : QString()}};
    const auto size = p.value("s").split('x');
    const int width = p.value("width", size.value(0)).toInt();
    const int height = p.value("height", size.value(1)).toInt();
    v["withSize"] = width > 0 && height > 0;
    v["width"] = width > 0 ? width : project->width();
    v["height"] = height > 0 ? height : project->height();
    v["withDar"] = p.contains("display_aspect_num") && p.contains("display_aspect_den");
    v["darNum"] = p.value("display_aspect_num", QString::number(project->display_aspect_num())).toInt();
    v["darDen"] = p.value("display_aspect_den", QString::number(project->display_aspect_den())).toInt();
    const auto aspect = p.value("aspect").split('/');
    int parNum = p.value("sample_aspect_num", aspect.value(0)).toInt();
    int parDen = p.value("sample_aspect_den", aspect.value(1)).toInt();
    v["withPar"] = parNum > 0 && parDen > 0;
    if (!v["withPar"].toBool()) {
        parNum = qMax(1, project->sample_aspect_num());
        parDen = qMax(1, project->sample_aspect_den());
    }
    const auto divisor = std::gcd(parNum, parDen);
    v["par"] = QStringLiteral("%1:%2").arg(parNum / divisor).arg(parDen / divisor);
    readFrameRate(v, p);
    v["withScan"] = p.contains("progressive");
    v["scan"] = p.value("progressive", project->progressive() ? "1" : "0").toInt();
    v["withOrder"] = p.contains("top_field_first");
    v["order"] = p.value("top_field_first").toInt();
    const int gop = p.value("g").toInt();
    v["gop"] = gop;
    v["fixed"] = gop > 1 && (p.value("sc_threshold") == "0" || p.value("strict_gop") == "1" || p.value("keyint_min") == p.value("g"));
    v["bFrames"] = gop > 1 ? qBound(-1, p.value("bf", "-1").toInt(), gop - 1) : -1;
    v["buffer"] = p.value("vbufsize").toInt() / 8192;
    v["videoRate"] = int(preset ? p.videoRateControl() : RenderPresetParams::Quality);
    v["audioRate"] = int(preset ? preset->audioRateControl() : RenderPresetParams::Average);
    v["vBitrate"] = preset ? kilobits(p.value("vb", p.value("vmaxrate")), preset->defaultVBitrate()) : 0;
    v["aBitrate"] = preset ? kilobits(p.value("ab"), preset->defaultABitrate()) : 192;
    int vq = preset ? preset->defaultVQuality().toInt() : 23;
    for (const auto &key : {"vq", "vqp", "vglobal_quality", "qscale", "crf", "qmin"}) {
        if (p.contains(key) && !p.value(key).startsWith('%')) {
            vq = p.value(key).toInt();
            break;
        }
    }
    v["vQuality"] = vq;
    QString aq = p.value("aq", p.value("compression_level"));
    if (aq.startsWith('%') && preset) {
        aq = preset->defaultAQuality();
    }
    v["aQuality"] = aq.isEmpty() ? 50 : qBound(0, qRound(audioQuality(audio, aq.toDouble(), true)), 100);
    v["withChannels"] = p.contains("channels");
    v["channels"] = p.value("channels", "2").toInt();
    v["withSample"] = p.contains("ar");
    v["sample"] = p.value("ar", "44100").toInt();
    return v;
}

QVariantMap RenderPresetEditor::preview(const QVariantMap &draft) const
{
    if (draft.value("manual").toBool()) {
        return {{"parameters", draft.value("parameters")}, {"warning", QString()}};
    }
    const auto text = [&](const QString &key) { return draft.value(key).toString(); };
    const auto enabled = [&](const QString &key) { return draft.value(key).toBool(); };
    const auto number = [&](const QString &key) { return draft.value(key).toInt(); };
    QStringList params;
    auto add = [&params](const QString &key, const QString &value) {
        if (!value.isEmpty()) {
            params << key + '=' + value;
        }
    };
    add("f", text("format"));
    add("vcodec", text("video"));
    if (enabled("withSize")) {
        add("width", text("width"));
        add("height", text("height"));
    }
    if (enabled("withPar")) {
        add("sample_aspect_num", text("par").section(':', 0, 0));
        add("sample_aspect_den", text("par").section(':', 1, 1));
    }
    if (enabled("withDar")) {
        add("display_aspect_num", text("darNum"));
        add("display_aspect_den", text("darDen"));
    }
    if (enabled("withFps")) {
        add("frame_rate_num", text("fpsNum"));
        add("frame_rate_den", text("fpsDen"));
    }
    if (enabled("withScan")) {
        add("progressive", text("scan"));
    }
    if (enabled("withOrder") && number("scan") == 0) {
        add("top_field_first", text("order"));
    }
    params << videoEncoding(text("video"), number("videoRate"), number("buffer"), number("gop"), enabled("fixed"));
    if (number("gop") > 1 && number("bFrames") >= 0) {
        add("bf", QString::number(qMin(number("bFrames"), number("gop") - 1)));
    }
    add("acodec", text("audio"));
    if (enabled("withChannels")) {
        add("channels", text("channels"));
    }
    if (enabled("withSample")) {
        add("ar", text("sample"));
    }
    params << audioEncoding(text("audio"), number("audioRate"));
    QStringList removed;
    const auto extras = text("extra").simplified().split(' ', Qt::SkipEmptyParts);
    for (const auto &token : extras) {
        const auto key = token.section('=', 0, 0);
        if (managedKeys.contains(key)) {
            removed << key;
        } else {
            params << token;
        }
    }
    const auto warning = removed.isEmpty() ? QString() : i18n("These parameters are controlled by the form and will be ignored: %1", removed.join(", "));
    return {{"parameters", params.join(' ')}, {"warning", warning}, {"audioQuality", audioQuality(text("audio"), number("aQuality"))}};
}

QVariantMap RenderPresetEditor::save(const QVariantMap &draft, bool overwrite)
{
    const auto name = draft.value("name").toString().simplified();
    const auto old = draft.value("oldName").toString();
    const auto &repo = RenderPresetRepository::get();
    if (name.isEmpty()) {
        return {{"error", i18n("The preset name can't be empty")}};
    }
    if (name != old && repo->presetExists(name)) {
        if (!repo->getPreset(name)->editable()) {
            return {{"error", i18n("Choose a different name to save a copy of this preset.")}};
        }
        if (!overwrite) {
            return {{"confirm", true}};
        }
    }
    const auto params = preview(draft).value("parameters").toString().simplified();
    if (params.isEmpty()) {
        return {{"error", i18n("Enter render parameters.")}};
    }
    const auto aq = audioQuality(draft.value("audio").toString(), draft.value("aQuality").toDouble());
    RenderPresetModel model(name, draft.value("group").toString(), params, draft.value("extension").toString().simplified(),
                            draft.value("vBitrate").toString(), draft.value("vQuality").toString(), draft.value("qualities").toString(),
                            draft.value("aBitrate").toString(), QString::number(aq), draft.value("speeds").toString().replace('\n', ';').simplified(),
                            draft.value("manual").toBool());
    if (!model.isValid()) {
        return {{"error", i18n("The render profile contains unsupported parameters, like %1. Please remove them.", UiUtils::getRenderForbiddenParams().join(", "))}};
    }
    QString error;
    const auto savedName = repo->savePreset(&model, old, error);
    if (savedName.isEmpty()) {
        return {{"error", error}};
    }
    Q_EMIT saved(savedName);
    return {{"saved", true}};
}

void RenderPresetEditor::showParameters(bool visible)
{
    WunjoSettings::setShowRenderTextParameters(visible);
}
