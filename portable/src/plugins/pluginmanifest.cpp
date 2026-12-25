/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "pluginmanifest.h"

#include "xml/xml.hpp"

#include <config-wunjo.h>

#include <KLocalizedString>

#include <algorithm>
#include <QDir>
#include <QUrl>
#include <QDomDocument>
#include <QFile>
#include <QFileInfo>
#include <QSvgRenderer>
#include <QPixmap>
#include <QPalette>
#include <QPainter>
#include <QApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>
#include <QSysInfo>

#include <algorithm>
#include <utility>

namespace {
const QStringList kKinds = {QStringLiteral("api"), QStringLiteral("local")};
// "shared" is gone: a plugin used to be able to install into the application's
// own venv, which put unrelated stacks in one place and made whichever plugin
// pinned hardest the one everybody else had to live with. uv builds a private
// environment fast enough, and from a cache, that sharing bought nothing but
// the coupling. Every plugin owns its own now.
const QStringList kVenvs = {QStringLiteral("private")};
const QStringList kTargets = {QStringLiteral("video"), QStringLiteral("audio"), QStringLiteral("face"), QStringLiteral("generator"),
                              QStringLiteral("prompt"), QStringLiteral("agent")};
const QStringList kKnownOs = {QStringLiteral("linux"), QStringLiteral("windows"), QStringLiteral("macos")};
} // namespace

bool PluginGenerator::requiresMedia() const
{
    return std::any_of(fields.cbegin(), fields.cend(), [](const PluginField &field) {
        return field.required && (field.type == QLatin1String("media") || field.type == QLatin1String("media_list"));
    });
}

QVariantMap PluginManifest::preview(const QString &action) const
{
    using namespace Qt::StringLiterals;
    const auto entry = m_previews.value(action).toObject();
    if (entry.isEmpty()) {
        return {};
    }
    const auto base = QDir(m_rootDir).canonicalPath();
    const auto asset = [&base](const QString &name, const QString &kind) -> QUrl {
        if (base.isEmpty() || name.isEmpty() || QDir::isAbsolutePath(name)) {
            return {};
        }
        const QFileInfo file(QDir(base), name);
        const auto path = file.canonicalFilePath();
        const auto suffix = QFileInfo(path).suffix().toLower();
        const bool supported = kind == u"video" ? suffix == u"webm" || suffix == u"mp4"
                               : kind == u"audio" ? suffix == u"wav" : suffix == u"webp" || suffix == u"jpg" || suffix == u"png";
        if (supported && path.startsWith(base + u'/') && file.isFile() && file.size() <= 4 * 1024 * 1024) {
            return QUrl::fromLocalFile(path);
        }
        return {};
    };
    const auto picture = [&asset](const QJsonObject &item) {
        QVariantMap values;
        const auto image = asset(item[u"image"_s].toString(), u"image"_s);
        if (image.isEmpty()) {
            return values;
        }
        values.insert(u"image"_s, image);
        const auto before = asset(item[u"before"_s].toString(), u"image"_s);
        if (!before.isEmpty()) {
            values.insert(u"before"_s, before);
            const auto comparison = asset(item[u"comparison"_s].toString(), u"video"_s);
            if (!comparison.isEmpty()) {
                values.insert(u"comparison"_s, comparison);
            }
        } else {
            const auto video = asset(item[u"video"_s].toString(), u"video"_s);
            if (!video.isEmpty()) {
                values.insert(u"video"_s, video);
            }
        }
        QVariantList references;
        const auto inputs = item[u"inputs"_s].toArray();
        for (int i = 0; i < inputs.size() && i < 4; ++i) {
            const auto url = asset(inputs[i].toString(), u"image"_s);
            if (!url.isEmpty()) {
                references.append(url);
            }
        }
        if (!references.isEmpty()) {
            values.insert(u"inputs"_s, references);
        }
        return values;
    };
    auto result = picture(entry);
    if (!result.isEmpty()) {
        QVariantList alternatives;
        const auto more = entry[u"more"_s].toArray();
        for (int i = 0; i < more.size() && i < 5; ++i) {
            const auto slide = picture(more[i].toObject());
            if (!slide.isEmpty()) {
                alternatives.append(slide);
            }
        }
        if (!alternatives.isEmpty()) {
            result.insert(u"more"_s, alternatives);
        }
    }
    const auto audio = asset(entry[u"audio"_s].toString(), u"audio"_s);
    if (!audio.isEmpty()) {
        result.insert(u"audio"_s, audio);
    }
    return result;
}

PluginManifest PluginManifest::fromDir(const QString &dir, bool checkFolderName)
{
    PluginManifest m;
    m.m_rootDir = dir;
    const QString manifestPath = dir + QStringLiteral("/plugin.json");
    QFile file(manifestPath);
    if (!file.open(QIODevice::ReadOnly)) {
        m.m_errors << i18n("plugin.json is missing");
        return m;
    }
    QJsonParseError parseError;
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !doc.isObject()) {
        m.m_errors << i18n("plugin.json is not valid JSON: %1", parseError.errorString());
        return m;
    }
    const QJsonObject root = doc.object();

    m.m_id = root.value(QStringLiteral("id")).toString();
    m.m_name = root.value(QStringLiteral("name")).toString();
    m.m_version = root.value(QStringLiteral("version")).toString();
    m.m_author = root.value(QStringLiteral("author")).toString();
    m.m_authorEmail = root.value(QStringLiteral("author_email")).toString();
    m.m_description = root.value(QStringLiteral("description")).toString();
    m.m_license = root.value(QStringLiteral("license")).toString();
    m.m_homepage = root.value(QStringLiteral("homepage")).toString();
    m.m_kind = root.value(QStringLiteral("kind")).toString();
    m.m_venv = root.value(QStringLiteral("venv")).toString(QStringLiteral("private"));
    m.m_icon = root.value(QStringLiteral("icon")).toString();
    // "target": "video", or "target": ["video", "audio"] when it is both
    const QJsonValue targetValue = root.value(QStringLiteral("target"));
    if (targetValue.isArray()) {
        const QJsonArray entries = targetValue.toArray();
        for (const QJsonValue &entry : entries) {
            const QString name = entry.toString();
            if (!name.isEmpty() && !m.m_targets.contains(name)) {
                m.m_targets << name;
            }
        }
    } else if (!targetValue.toString().isEmpty()) {
        m.m_targets << targetValue.toString();
    }
    m.m_entry = root.value(QStringLiteral("entry")).toString();
    m.m_library = root.value(QStringLiteral("library")).toString();
    m.m_requirements = root.value(QStringLiteral("requirements")).toString();
    const QJsonArray variants = root.value(QStringLiteral("requirements_cuda")).toArray();
    for (const QJsonValue &value : variants) {
        const QJsonObject obj = value.toObject();
        PluginRequirements variant;
        variant.file = obj.value(QStringLiteral("file")).toString();
        variant.minDriverCuda = obj.value(QStringLiteral("min_driver_cuda")).toDouble();
        if (variant.file.isEmpty()) {
            m.m_errors << i18n("every 'requirements_cuda' entry needs a 'file'");
            continue;
        }
        if (!QFileInfo::exists(dir + QLatin1Char('/') + variant.file)) {
            m.m_errors << i18n("requirements file '%1' was not found", variant.file);
            continue;
        }
        m.m_requirementsVariants.append(variant);
    }
    std::sort(m.m_requirementsVariants.begin(), m.m_requirementsVariants.end(),
              [](const PluginRequirements &a, const PluginRequirements &b) { return a.minDriverCuda > b.minDriverCuda; });
    const QJsonValue provider = root.value(QStringLiteral("provider"));
    if (provider.isObject()) {
        const QJsonObject providerObj = provider.toObject();
        m.m_providerName = providerObj.value(QStringLiteral("name")).toString();
        m.m_providerKeySetting = providerObj.value(QStringLiteral("key_setting")).toString();
        m.m_providerSignupUrl = providerObj.value(QStringLiteral("signup_url")).toString();
    }
    if (m.m_kind == QLatin1String("api") && !m.m_providerName.isEmpty()) {
        const QUrl page(provider.toObject().value(QStringLiteral("device_page")).toString(), QUrl::StrictMode);
        if (page.scheme() == QLatin1String("https") && !page.host().isEmpty() && page.userInfo().isEmpty()
            && !page.hasQuery() && !page.hasFragment() && !page.path().isEmpty()) {
            m.m_devicePage = page.toString();
        }
    }
    m.m_previews = root.value(QStringLiteral("previews")).toObject();
    const QJsonArray modelsArray = root.value(QStringLiteral("models")).toArray();
    for (const QJsonValue &value : modelsArray) {
        const QJsonObject obj = value.toObject();
        PluginModel model;
        model.name = obj.value(QStringLiteral("name")).toString();
        model.url = obj.value(QStringLiteral("url")).toString();
        model.sha256 = obj.value(QStringLiteral("sha256")).toString();
        model.sizeMb = qint64(obj.value(QStringLiteral("size_mb")).toDouble());
        model.autoDownload = obj.value(QStringLiteral("auto_download")).toBool();
        model.group = obj.value(QStringLiteral("group")).toString();
        model.unpack = obj.value(QStringLiteral("unpack")).toString();
        model.platform = obj.value(QStringLiteral("platform")).toString();
        model.backend = obj.value(QStringLiteral("backend")).toString();
        model.minVramGb = obj.value(QStringLiteral("min_vram_gb")).toDouble();
        model.maxVramGb = obj.value(QStringLiteral("max_vram_gb")).toDouble();
        model.variant = obj.value(QStringLiteral("variant")).toString();
        model.optional = obj.value(QStringLiteral("optional")).toBool();
        if (!model.unpack.isEmpty() && model.unpack != QLatin1String("zip") && model.unpack != QLatin1String("tar.gz")) {
            m.m_errors << i18n("model '%1': 'unpack' only understands \"zip\" or \"tar.gz\"", model.name);
        }
        if (!model.name.isEmpty()) {
            m.m_models.append(model);
        }
    }
    // The sizes the model comes in, for the user to choose between. A weight
    // that names one belongs to it alone; a weight that names none is needed
    // whichever size is chosen.
    const QJsonArray variantsArray = root.value(QStringLiteral("variants")).toArray();
    for (const QJsonValue &value : variantsArray) {
        const QJsonObject obj = value.toObject();
        PluginVariant variant;
        variant.id = obj.value(QStringLiteral("id")).toString();
        variant.label = obj.value(QStringLiteral("label")).toString(variant.id);
        variant.note = obj.value(QStringLiteral("note")).toString();
        variant.minVramGb = obj.value(QStringLiteral("min_vram_gb")).toDouble();
        variant.cpuOk = obj.value(QStringLiteral("cpu_ok")).toBool(true);
        if (variant.id.isEmpty()) {
            m.m_errors << i18n("every 'variants' entry needs an 'id'");
            continue;
        }
        const bool known = std::any_of(m.m_variants.cbegin(), m.m_variants.cend(), [&variant](const PluginVariant &v) { return v.id == variant.id; });
        if (known) {
            m.m_errors << i18n("variant '%1' is declared twice", variant.id);
            continue;
        }
        m.m_variants.append(variant);
    }
    for (const PluginModel &model : std::as_const(m.m_models)) {
        const bool declared = std::any_of(m.m_variants.cbegin(), m.m_variants.cend(), [&model](const PluginVariant &v) { return v.id == model.variant; });
        if (!model.variant.isEmpty() && !declared) {
            m.m_errors << i18n("model '%1' names the variant '%2', which is not declared", model.name, model.variant);
        }
    }
    const QJsonArray osArray = root.value(QStringLiteral("os")).toArray();
    for (const QJsonValue &value : osArray) {
        m.m_os << value.toString();
    }
    m.m_minAppVersion = root.value(QStringLiteral("min_app_version")).toString();
    m.m_maxAppVersion = root.value(QStringLiteral("max_app_version")).toString();
    const QJsonArray paramsArray = root.value(QStringLiteral("params")).toArray();
    for (const QJsonValue &value : paramsArray) {
        const QJsonObject obj = value.toObject();
        PluginParam param;
        param.key = obj.value(QStringLiteral("key")).toString();
        param.label = obj.value(QStringLiteral("label")).toString();
        param.type = obj.value(QStringLiteral("type")).toString();
        param.defaultValue = obj.value(QStringLiteral("default")).toVariant();
        const QJsonArray options = obj.value(QStringLiteral("options")).toArray();
        for (const QJsonValue &option : options) {
            param.options << option.toString();
        }
        param.filter = obj.value(QStringLiteral("filter")).toString();
        param.group = obj.value(QStringLiteral("group")).toString();
        param.min = obj.value(QStringLiteral("min")).toDouble(0);
        param.max = obj.value(QStringLiteral("max")).toDouble(100);
        param.step = obj.value(QStringLiteral("step")).toDouble(1);
        if (!param.key.isEmpty()) {
            m.m_params.append(param);
        }
    }
    // The cards a generator puts in the chat, one per thing it makes. A
    // generator without one would have nothing to ask, and no card to be run
    // from.
    const QJsonValue generateValue = root.value(QStringLiteral("generate"));
    if (!generateValue.isUndefined() && !generateValue.isArray()) {
        m.m_errors << i18n("'generate' must be a list of cards");
    }
    QSet<QString> generatorIds;
    static const QRegularExpression commandIdRx(QStringLiteral("^[a-z0-9][a-z0-9-]*$"));
    for (const QJsonValue &cardValue : generateValue.toArray()) {
        const QJsonObject card = cardValue.toObject();
        PluginGenerator generator;
        generator.id = card.value(QStringLiteral("id")).toString();
        generator.title = card.value(QStringLiteral("title")).toString();
        generator.binOnly = card.value(QStringLiteral("place")).toString() == QLatin1String("bin");
        const QJsonArray fieldsArray = card.value(QStringLiteral("fields")).toArray();
        for (const QJsonValue &value : fieldsArray) {
            const QJsonObject obj = value.toObject();
            PluginField field;
            field.key = obj.value(QStringLiteral("key")).toString();
            field.label = obj.value(QStringLiteral("label")).toString();
            field.type = obj.value(QStringLiteral("type")).toString(QStringLiteral("string"));
            field.defaultValue = obj.value(QStringLiteral("default")).toVariant();
            for (const QJsonValue &option : obj.value(QStringLiteral("options")).toArray()) {
                field.options << option.toString();
            }
            for (const QJsonValue &label : obj.value(QStringLiteral("labels")).toArray()) {
                field.labels << label.toString();
            }
            field.placeholder = obj.value(QStringLiteral("placeholder")).toString();
            field.compact = obj.value(QStringLiteral("compact")).toBool();
            field.kind = obj.value(QStringLiteral("kind")).toString();
            field.hideIfMatch = obj.contains(QStringLiteral("hide_if"));
            const QJsonObject showIf = obj.value(field.hideIfMatch ? QStringLiteral("hide_if") : QStringLiteral("show_if")).toObject();
            if (!showIf.isEmpty()) {
                field.showIfKey = showIf.constBegin().key();
                field.showIfValue = showIf.constBegin().value().toVariant().toString();
            }
            field.min = obj.value(QStringLiteral("min")).toDouble(0);
            field.max = obj.value(QStringLiteral("max")).toDouble(0);
            field.step = obj.value(QStringLiteral("step")).toDouble(1);
            field.accept = obj.value(QStringLiteral("accept")).toString(QStringLiteral("image"));
            for (const QJsonValue &item : obj.value(QStringLiteral("items")).toArray()) {
                const QJsonObject kindObj = item.toObject();
                PluginMediaKind kind;
                kind.key = kindObj.value(QStringLiteral("key")).toString();
                kind.accept = kindObj.value(QStringLiteral("accept")).toString(QStringLiteral("image"));
                kind.label = kindObj.value(QStringLiteral("label")).toString(kind.key);
                kind.max = qMax(1, kindObj.value(QStringLiteral("max")).toInt(1));
                const QJsonObject maxBy = kindObj.value(QStringLiteral("max_by")).toObject();
                if (!maxBy.isEmpty()) {
                    kind.maxByKey = maxBy.constBegin().key();
                    const QJsonObject table = maxBy.constBegin().value().toObject();
                    for (auto it = table.constBegin(); it != table.constEnd(); ++it) {
                        kind.maxBy.insert(it.key(), qBound(0, it.value().toInt(kind.max), kind.max));
                    }
                }
                if (!kind.key.isEmpty()) {
                    field.kinds.append(kind);
                }
            }
            const bool fillable = field.type == QLatin1String("text") || field.type == QLatin1String("set");
            field.required = obj.value(QStringLiteral("required")).toBool(fillable);
            if (!field.key.isEmpty()) {
                generator.fields.append(field);
            }
        }
        for (const QJsonValue &value : card.value(QStringLiteral("actions")).toArray()) {
            const QJsonObject obj = value.toObject();
            PluginAction action;
            action.id = obj.value(QStringLiteral("id")).toString();
            action.label = obj.value(QStringLiteral("label")).toString(action.id);
            action.gate = obj.value(QStringLiteral("gate")).toBool();
            if (!action.id.isEmpty() && action.id != QLatin1String("generate")) {
                generator.actions.append(action);
            }
        }
        if (!commandIdRx.match(generator.id).hasMatch()) {
            m.m_errors << i18n("every 'generate' card needs an 'id' of lowercase letters, digits and dashes");
            continue;
        }
        if (generatorIds.contains(generator.id)) {
            m.m_errors << i18n("the 'generate' card '%1' is declared twice", generator.id);
            continue;
        }
        if (generator.fields.isEmpty()) {
            m.m_errors << i18n("the 'generate' card '%1' has no fields", generator.id);
            continue;
        }
        if (generator.title.isEmpty()) {
            generator.title = m.m_name;
        }
        generatorIds.insert(generator.id);
        m.m_generators.append(generator);
    }

    if (root.contains(QStringLiteral("scene3d"))) {
        const auto provider = root.value(QStringLiteral("scene3d")).toObject();
        const auto extensions = provider.value(QStringLiteral("extensions")).toArray();
        static const QRegularExpression extensionRx(QStringLiteral("^[a-z0-9]{1,24}$"));
        if (m.m_kind != QLatin1String("local") || m.isAgent() || extensions.isEmpty()
            || (provider.contains(QStringLiteral("import")) && !provider.value(QStringLiteral("import")).isBool())
            || (provider.contains(QStringLiteral("receive_glb")) && !provider.value(QStringLiteral("receive_glb")).isBool())
            || (provider.contains(QStringLiteral("open")) && !provider.value(QStringLiteral("open")).isBool())
            || std::any_of(extensions.cbegin(), extensions.cend(), [](const QJsonValue &ext) {
                   return !extensionRx.match(ext.toString()).hasMatch() || ext.toString() == QLatin1String("glb");
               })) {
            m.m_errors << i18n("Invalid local 3D scene provider or file extensions.");
        } else {
            m.m_scene3d = provider;
        }
    }

    const auto prompts = root.value(QStringLiteral("prompts"));
    if (!prompts.isUndefined() && !prompts.isArray()) {
        m.m_errors << i18n("'prompts' must be a list");
    }
    if (!prompts.toArray().isEmpty() && !m.hasTarget(QStringLiteral("prompt"))) {
        m.m_errors << i18n("'prompts' requires the 'prompt' target");
    }
    QSet<QString> promptIds;
    for (const auto &value : prompts.toArray()) {
        const auto command = value.toObject();
        const auto id = command.value(QStringLiteral("id")).toString();
        if (!commandIdRx.match(id).hasMatch() || promptIds.contains(id)) {
            m.m_errors << i18n("Every prompt needs a unique id of lowercase letters, digits and dashes.");
            continue;
        }
        promptIds.insert(id);
        const auto translated = [&command](const QString &key) {
            const auto fallback = command.value(key).toString().trimmed();
            if (!fallback.isEmpty()) {
                const auto languages = KLocalizedString::languages();
                for (const auto &language : languages) {
                    const auto code = language.section(QLatin1Char('_'), 0, 0).section(QLatin1Char('-'), 0, 0);
                    const auto text = command.value(key + QLatin1Char('[') + code + QLatin1Char(']')).toString().trimmed();
                    if (!text.isEmpty()) {
                        return text;
                    }
                }
            }
            return fallback;
        };
        PluginPrompt prompt{id, translated(QStringLiteral("title")), translated(QStringLiteral("text")), translated(QStringLiteral("hint"))};
        if (prompt.title.isEmpty() || prompt.text.isEmpty()) {
            m.m_errors << i18n("Prompt '%1' needs a title and text.", id);
            continue;
        }
        m.m_prompts.append(prompt);
    }
    if (m.hasTarget(QStringLiteral("prompt")) && m.m_prompts.isEmpty()) {
        m.m_errors << i18n("A prompt plugin needs at least one command in 'prompts'.");
    }

    // Effects the plugin brings along. They are read here rather than at install
    // time so a broken XML shows up as a manifest error in the importer, next to
    // the other format violations.
    const QString cleanRoot = QDir::cleanPath(dir);
    const QJsonArray effectsArray = root.value(QStringLiteral("effects")).toArray();
    for (const QJsonValue &value : effectsArray) {
        PluginEffect effect;
        effect.file = value.toString();
        if (effect.file.isEmpty()) {
            m.m_errors << i18n("every 'effects' entry must be the path of an effect XML");
            continue;
        }
        const QString path = QDir::cleanPath(cleanRoot + QLatin1Char('/') + effect.file);
        if (!path.startsWith(cleanRoot + QLatin1Char('/'))) {
            m.m_errors << i18n("effect '%1' must live inside the plugin folder", effect.file);
            continue;
        }
        QDomDocument doc;
        if (!Xml::docContentFromFile(doc, path, false)) {
            m.m_errors << i18n("effect '%1' is missing or is not valid XML", effect.file);
            continue;
        }
        const QDomElement base = doc.documentElement();
        if (base.tagName() != QLatin1String("effect")) {
            m.m_errors << i18n("effect '%1' must have a single <effect> root", effect.file);
            continue;
        }
        effect.id = base.attribute(QStringLiteral("id"));
        effect.tag = base.attribute(QStringLiteral("tag"));
        effect.name = Xml::getSubTagContent(base, QStringLiteral("name"));
        effect.requiresEffect = base.attribute(QStringLiteral("wunjo_requires"));
        if (effect.tag.isEmpty()) {
            m.m_errors << i18n("effect '%1' does not name the MLT service it is built on", effect.file);
        }
        if (effect.id.isEmpty()) {
            m.m_errors << i18n("effect '%1' has no id", effect.file);
            continue;
        }
        // Namespacing the id keeps a plugin from shadowing a built-in effect and
        // makes the owner obvious in a project file that outlived the plugin.
        if (!m.m_id.isEmpty() && effect.id != m.m_id && !effect.id.startsWith(m.m_id + QLatin1Char('.'))) {
            m.m_errors << i18n("effect id '%1' must be '%2' or start with '%2.'", effect.id, m.m_id);
        }
        if (effect.name.isEmpty()) {
            effect.name = effect.id;
        }
        const QDomNodeList parameters = base.elementsByTagName(QStringLiteral("parameter"));
        for (int i = 0; i < parameters.count(); ++i) {
            const QDomElement parameter = parameters.item(i).toElement();
            const QString fill = parameter.attribute(QStringLiteral("wunjo_fill"));
            if (fill == QLatin1String("face")) {
                effect.faceParams << parameter.attribute(QStringLiteral("name"));
            } else if (fill == QLatin1String("region")) {
                effect.regionParams << parameter.attribute(QStringLiteral("name"));
            }
        }
        m.m_effects.append(effect);
    }

    for (const PluginEffect &effect : std::as_const(m.m_effects)) {
        if (effect.requiresEffect.isEmpty()) {
            continue;
        }
        const auto shipped = std::find_if(m.m_effects.cbegin(), m.m_effects.cend(),
                                          [&effect](const PluginEffect &other) { return other.id == effect.requiresEffect; });
        if (shipped == m.m_effects.cend()) {
            m.m_errors << i18n("effect '%1' requires '%2', which this plugin does not ship", effect.id, effect.requiresEffect);
        }
    }

    m.m_effectsTogether = root.value(QStringLiteral("effects_apply")).toString() == QLatin1String("together");

    // Skills and loops for the assistant. Checked here for the same reason as the
    // effects: a document the library could not list should stop the import, not
    // go missing silently after it.
    const QJsonValue guidanceValue = root.value(QStringLiteral("guidance"));
    const QJsonObject guidance = guidanceValue.toObject();
    if (!guidanceValue.isUndefined() && !guidanceValue.isObject()) {
        m.m_errors << i18n("'guidance' must be an object with 'skills' and/or 'loops'");
    }
    const auto readGuidance = [&m, &guidance, &cleanRoot](const QString &kind, QStringList &into) {
        const QJsonArray entries = guidance.value(kind).toArray();
        for (const QJsonValue &value : entries) {
            const QString entry = value.toString();
            if (!entry.endsWith(QLatin1String(".md"))) {
                m.m_errors << i18n("every 'guidance.%1' entry must be the path of a .md file", kind);
                continue;
            }
            const QString path = QDir::cleanPath(cleanRoot + QLatin1Char('/') + entry);
            if (!path.startsWith(cleanRoot + QLatin1Char('/'))) {
                m.m_errors << i18n("guidance '%1' must live inside the plugin folder", entry);
                continue;
            }
            QFile file(path);
            if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
                m.m_errors << i18n("guidance '%1' was not found", entry);
                continue;
            }
            const QString name = QFileInfo(path).completeBaseName();
            if (name.isEmpty() || name.startsWith(QLatin1Char('.'))) {
                m.m_errors << i18n("guidance '%1' needs a file name", entry);
                continue;
            }
            // The header the library listing reads: name and description
            // between two "---" lines.
            const QStringList lines = QString::fromUtf8(file.readAll()).split(QLatin1Char('\n'));
            QString headerName;
            bool described = false;
            if (!lines.isEmpty() && lines.first().trimmed() == QLatin1String("---")) {
                for (int i = 1; i < lines.size() && lines.at(i).trimmed() != QLatin1String("---"); ++i) {
                    const QString line = lines.at(i);
                    const int colon = line.indexOf(QLatin1Char(':'));
                    const QString key = line.left(colon).trimmed().toLower();
                    if (colon > 0 && key == QLatin1String("name")) {
                        headerName = line.mid(colon + 1).trimmed();
                    } else if (colon > 0 && key == QLatin1String("description")) {
                        described = !line.mid(colon + 1).trimmed().isEmpty();
                    }
                }
            }
            if (headerName != name || !described) {
                m.m_errors << i18n("guidance '%1' must open with a header giving name: %2 and a description", entry, name);
                continue;
            }
            const bool twice = std::any_of(into.cbegin(), into.cend(), [&name](const QString &other) { return QFileInfo(other).completeBaseName() == name; });
            if (twice) {
                m.m_errors << i18n("guidance.%1 names '%2' twice", kind, name);
                continue;
            }
            into << entry;
        }
    };
    readGuidance(QStringLiteral("skills"), m.m_guidanceSkills);
    readGuidance(QStringLiteral("loops"), m.m_guidanceLoops);

    const QJsonObject setsUi = root.value(QStringLiteral("sets")).toObject();
    const auto readSetsUi = [](const QJsonObject &source) {
        PluginSetsUi ui;
        ui.label = source.value(QStringLiteral("label")).toString();
        ui.action = source.value(QStringLiteral("action")).toString();
        ui.filter = source.value(QStringLiteral("filter")).toString();
        ui.detail = source.value(QStringLiteral("detail")).toString();
        return ui;
    };
    for (auto it = setsUi.constBegin(); it != setsUi.constEnd(); ++it) {
        if (it.value().isObject()) {
            // "sets": { "face": {…}, "audio": {…} } — one block per kind
            m.m_setsUi.insert(it.key(), readSetsUi(it.value().toObject()));
        }
    }
    if (m.m_setsUi.isEmpty() && !setsUi.isEmpty()) {
        // "sets": { "label": …, "action": … } — a plugin with a single kind
        m.m_setsUi.insert(QString(), readSetsUi(setsUi));
    }

    const QJsonObject input = root.value(QStringLiteral("input")).toObject();
    m.m_inputClip = input.value(QStringLiteral("clip")).toString();
    m.m_inputMultiple = input.value(QStringLiteral("multiple")).toBool(false);

    // ---- validation (mirror of plugins/pack.py) ----
    if (root.value(QStringLiteral("manifest_version")).toInt() != 1) {
        m.m_errors << i18n("manifest_version must be 1");
    }
    // Bad bounds are worse than none: a typo that parses as 0 would quietly
    // block every version, so say so at import time instead.
    static const QRegularExpression versionRe(QStringLiteral("^\\d+(\\.\\d+)*$"));
    for (const auto &[field, value] : {std::pair{QStringLiteral("min_app_version"), m.m_minAppVersion},
                                       std::pair{QStringLiteral("max_app_version"), m.m_maxAppVersion}}) {
        if (!value.isEmpty() && !versionRe.match(value).hasMatch()) {
            m.m_errors << i18n("'%1' must look like \"3\", \"3.1\" or \"3.1.2\", not '%2'", field, value);
        }
    }
    if (!m.m_minAppVersion.isEmpty() && !m.m_maxAppVersion.isEmpty()
        && compareVersions(m.m_minAppVersion, m.m_maxAppVersion) > 0) {
        m.m_errors << i18n("'min_app_version' (%1) is newer than 'max_app_version' (%2)", m.m_minAppVersion, m.m_maxAppVersion);
    }
    static const QRegularExpression idRe(QStringLiteral("^[a-z0-9][a-z0-9-]{1,63}$"));
    if (m.m_id.isEmpty()) {
        m.m_errors << i18n("missing required field 'id'");
    } else if (!idRe.match(m.m_id).hasMatch()) {
        m.m_errors << i18n("id '%1' may only contain lowercase letters, digits and hyphens", m.m_id);
    } else if (checkFolderName) {
        const QString folder = QDir(dir).dirName();
        if (m.m_id != folder) {
            m.m_errors << i18n("id '%1' must match the folder name '%2'", m.m_id, folder);
        }
    }
    if (m.m_name.isEmpty()) {
        m.m_errors << i18n("missing required field 'name'");
    }
    if (m.m_version.isEmpty()) {
        m.m_errors << i18n("missing required field 'version'");
    }
    if (m.m_kind.isEmpty()) {
        m.m_errors << i18n("missing required field 'kind'");
    } else if (!kKinds.contains(m.m_kind)) {
        m.m_errors << i18n("kind must be 'api' or 'local'");
    }
    if (!kVenvs.contains(m.m_venv)) {
        m.m_errors << i18n("venv must be 'private'");
    }
    if (m.m_targets.isEmpty()) {
        m.m_errors << i18n("missing required field 'target'");
    } else {
        for (const QString &target : std::as_const(m.m_targets)) {
            if (!kTargets.contains(target)) {
                m.m_errors << i18n("target must be one of video, audio, face, generator, prompt, agent");
                break;
            }
        }
        // An agent drives the whole editor from the chat; it has no clip to work
        // on, so pairing it with a clip target would put it in menus where it
        // cannot do anything.
        if (m.m_targets.contains(QLatin1String("agent")) && m.m_targets.count() > 1) {
            m.m_errors << i18n("target 'agent' cannot be combined with another target");
        }
        if (m.m_targets.contains(QLatin1String("generator")) && m.m_generators.isEmpty()) {
            m.m_errors << i18n("a generator needs at least one card in 'generate'");
        }
    }
    if (m.m_entry.isEmpty()) {
        m.m_errors << i18n("missing required field 'entry'");
    } else if (!QFileInfo::exists(dir + QLatin1Char('/') + m.m_entry)) {
        m.m_errors << i18n("entry script '%1' was not found", m.m_entry);
    }
    if (!m.m_library.isEmpty()) {
        // The Online Resources tab lists what this file describes; one it cannot
        // read would leave the plugin's files out of reach without a word.
        QFile library(dir + QLatin1Char('/') + m.m_library);
        QJsonParseError parseError;
        const QJsonObject described =
            library.open(QIODevice::ReadOnly) ? QJsonDocument::fromJson(library.readAll(), &parseError).object() : QJsonObject();
        if (!library.exists()) {
            m.m_errors << i18n("library file '%1' was not found", m.m_library);
        } else if (described.value(QStringLiteral("name")).toString().isEmpty() ||
                   !described.value(QStringLiteral("api")).toObject().value(QStringLiteral("search")).isObject()) {
            m.m_errors << i18n("library file '%1' needs 'name' and 'api.search'", m.m_library);
        }
    }
    if (m.m_kind == QLatin1String("api") && m.m_providerName.isEmpty()) {
        m.m_errors << i18n("an 'api' plugin must declare provider.name");
    }
    for (const QString &os : std::as_const(m.m_os)) {
        if (!kKnownOs.contains(os)) {
            m.m_errors << i18n("unknown os '%1'", os);
        }
    }
    return m;
}

QList<PluginModel> PluginManifest::modelsFor(double vramGb, const QString &backend, const QString &variant) const
{
    const QString os = currentOs();
    // How well a variant suits this machine. Lower is better; anything built
    // for hardware that is not here scores worst and is dropped.
    //
    // The backend is a preference, not a requirement, and that matters: the
    // machine may want CUDA while the project publishes no CUDA build for this
    // platform, and a plain filter would then offer no runtime at all. Vulkan
    // runs on any card, the CPU build runs anywhere, so there is always an
    // answer — slower, but present.
    const auto rank = [&backend](const PluginModel &model) {
        if (model.backend.isEmpty() || model.backend == backend) {
            return 0; // not a runtime at all, or exactly the one wanted
        }
        if (model.backend == QLatin1String("vulkan")) {
            return 1;
        }
        if (model.backend == QLatin1String("cpu")) {
            return 2;
        }
        return 3; // built for somebody else's hardware
    };

    const QString platform = currentPlatform();
    QList<PluginModel> selected;
    for (const PluginModel &model : m_models) {
        // Either the exact machine ("macos-arm64") or just the system
        // ("linux") when one build covers every processor it runs on.
        if (!model.platform.isEmpty() && model.platform != platform && model.platform != os) {
            continue;
        }
        // another size of the model than the one chosen
        if (!model.variant.isEmpty() && model.variant != variant) {
            continue;
        }
        if (model.minVramGb > 0 && vramGb < model.minVramGb) {
            continue;
        }
        if (model.maxVramGb > 0 && vramGb >= model.maxVramGb) {
            continue;
        }
        if (rank(model) > 2) {
            continue;
        }
        // One weight per name: the variants of a runtime are the same weight
        // built differently, and offering the user two "llama-server" rows to
        // choose between is offering them a decision they cannot make.
        auto existing = std::find_if(selected.begin(), selected.end(), [&model](const PluginModel &kept) { return kept.name == model.name; });
        if (existing == selected.end()) {
            selected.append(model);
        } else if (rank(model) < rank(*existing)) {
            *existing = model;
        }
    }
    return selected;
}

PluginVariant PluginManifest::variant(const QString &id) const
{
    for (const PluginVariant &candidate : m_variants) {
        if (candidate.id == id) {
            return candidate;
        }
    }
    return {};
}

QString PluginManifest::defaultVariant(double vramGb) const
{
    // The largest this machine can run. The manifest lists the sizes smallest
    // first, so the last one that fits is the answer; when none fits — no card,
    // and every size wants one — the smallest is still the least wrong.
    QString chosen;
    for (const PluginVariant &candidate : m_variants) {
        if (variantBlocker(candidate, vramGb).isEmpty()) {
            chosen = candidate.id;
        }
    }
    if (chosen.isEmpty() && !m_variants.isEmpty()) {
        chosen = m_variants.first().id;
    }
    return chosen;
}

QString PluginManifest::variantBlocker(const PluginVariant &variant, double vramGb)
{
    if (vramGb <= 0) {
        return variant.cpuOk ? QString() : i18n("needs a graphics card");
    }
    if (variant.minVramGb > vramGb) {
        return i18n("needs %1 GB of video memory, this card has %2 GB", QString::number(variant.minVramGb, 'g', 3), QString::number(vramGb, 'f', 1));
    }
    return {};
}

QString PluginManifest::requirementsFor(double driverCuda) const
{
    for (const PluginRequirements &variant : m_requirementsVariants) {
        if (driverCuda >= variant.minDriverCuda) {
            return variant.file;
        }
    }
    return m_requirements;
}

PluginGenerator PluginManifest::generator(const QString &id) const
{
    if (id.isEmpty()) {
        return m_generators.isEmpty() ? PluginGenerator() : m_generators.first();
    }
    for (const PluginGenerator &generator : m_generators) {
        if (generator.id == id) {
            return generator;
        }
    }
    return {};
}

QJsonObject PluginGenerator::withDefaults(const QJsonObject &values) const
{
    // Fill only omitted fields. An explicit null clears an optional value.
    QJsonObject filled = values;
    for (const PluginField &field : fields) {
        if (filled.contains(field.key)) {
            continue;
        }
        const QJsonValue value = QJsonValue::fromVariant(field.defaultValue);
        if (!value.isNull() && !value.isUndefined()) {
            filled.insert(field.key, value);
        }
    }
    return filled;
}

PluginSetsUi PluginManifest::setsUi(const QString &kind) const
{
    if (m_setsUi.contains(kind)) {
        return m_setsUi.value(kind);
    }
    return m_setsUi.value(QString());
}

bool PluginManifest::hasDependencies() const
{
    if (m_requirements.isEmpty()) {
        return false;
    }
    QFile file(m_rootDir + QLatin1Char('/') + m_requirements);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return false;
    }
    while (!file.atEnd()) {
        const QString line = QString::fromUtf8(file.readLine()).trimmed();
        if (!line.isEmpty() && !line.startsWith(QLatin1Char('#'))) {
            return true;
        }
    }
    return false;
}

QString PluginManifest::venvName() const
{
    if (!hasDependencies()) {
        return {};
    }
    return QStringLiteral("venv-") + m_id;
}

QString PluginManifest::currentOs()
{
#if defined(Q_OS_WIN)
    return QStringLiteral("windows");
#elif defined(Q_OS_MACOS)
    return QStringLiteral("macos");
#else
    return QStringLiteral("linux");
#endif
}

QString PluginManifest::currentPlatform()
{
    QString arch = QSysInfo::currentCpuArchitecture();
    if (arch == QLatin1String("x86_64") || arch == QLatin1String("i386")) {
        arch = QStringLiteral("x64");
    } else if (arch.startsWith(QLatin1String("arm"))) {
        arch = QStringLiteral("arm64");
    }
    return currentOs() + QLatin1Char('-') + arch;
}

bool PluginManifest::osSupported() const
{
    return m_os.isEmpty() || m_os.contains(currentOs());
}

int PluginManifest::compareVersions(const QString &left, const QString &right)
{
    const QStringList a = left.split(QLatin1Char('.'));
    const QStringList b = right.split(QLatin1Char('.'));
    for (int i = 0; i < qMax(a.size(), b.size()); ++i) {
        // A missing component is a zero, so "3.1" and "3.1.0" are the same
        // release and a manifest may write either.
        const int lhs = i < a.size() ? a.at(i).toInt() : 0;
        const int rhs = i < b.size() ? b.at(i).toInt() : 0;
        if (lhs != rhs) {
            return lhs < rhs ? -1 : 1;
        }
    }
    return 0;
}

QString PluginManifest::appVersionBlocker() const
{
    const QString app = QStringLiteral(WUNJO_VERSION);
    if (!m_minAppVersion.isEmpty() && compareVersions(app, m_minAppVersion) < 0) {
        return i18n("%1 needs Wunjo Make %2 or newer; this is %3.", m_name, m_minAppVersion, app);
    }
    if (!m_maxAppVersion.isEmpty() && compareVersions(app, m_maxAppVersion) > 0) {
        return i18n("%1 was built for Wunjo Make %2 and older; this is %3.", m_name, m_maxAppVersion, app);
    }
    return {};
}

namespace {
/** @brief An SVG drawn in the colour the rest of the interface writes in.
 *
 * Loading the file straight into a QIcon paints whatever colour the file names,
 * which is a picture that stays black on a dark theme. The built-in icons avoid
 * this by being part of an icon theme that recolours them; a file a plugin
 * brought along is not. So the colour is substituted here, before rendering:
 * `currentColor` becomes the palette's text colour, and the icon is white on
 * dark and dark on light without the plugin author having to think about it.
 */
QIcon recoloured(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return {};
    }
    QString svg = QString::fromUtf8(file.readAll());
    const QString ink = qApp->palette().color(QPalette::WindowText).name();
    svg.replace(QLatin1String("currentColor"), ink);
    QSvgRenderer renderer(svg.toUtf8());
    if (!renderer.isValid()) {
        return {};
    }
    QIcon icon;
    for (int size : {16, 22, 32, 48}) {
        QPixmap pixmap(size, size);
        pixmap.fill(Qt::transparent);
        QPainter painter(&pixmap);
        renderer.render(&painter);
        painter.end();
        icon.addPixmap(pixmap);
    }
    return icon;
}
} // namespace

QIcon PluginManifest::icon() const
{
    if (!m_icon.isEmpty() && !m_rootDir.isEmpty()) {
        const QIcon drawn = recoloured(m_rootDir + QLatin1Char('/') + m_icon);
        if (!drawn.isNull()) {
            return drawn;
        }
    }
    return QIcon::fromTheme(QStringLiteral("tools-wizard"));
}


QVariantList PluginManifest::summaryFields() const
{
    QVariantList fields;
    const auto addField = [&fields](const QString &label, const QString &value) {
        fields.append(QVariantMap{{QStringLiteral("label"), label}, {QStringLiteral("value"), value}});
    };
    QStringList targetLabels;
    for (const QString &target : std::as_const(m_targets)) {
        if (target == QLatin1String("video")) {
            targetLabels << i18n("Video clips");
        } else if (target == QLatin1String("audio")) {
            targetLabels << i18n("Audio clips");
        } else if (target == QLatin1String("face")) {
            targetLabels << i18n("Detected faces");
        } else if (target == QLatin1String("generator")) {
            targetLabels << i18n("Media generation");
        } else if (target == QLatin1String("prompt")) {
            targetLabels << i18n("Chat prompts");
        } else if (target == QLatin1String("agent")) {
            targetLabels << i18n("The chat assistant");
        }
    }
    QString targetLabel = targetLabels.join(i18nc("separator between the kinds of clip a plugin works on", " and "));
    if (targetLabel.isEmpty()) {
        targetLabel = m_targets.join(QLatin1String(", "));
    }

    addField(i18n("Acts on"), targetLabel);
    if (!m_effects.isEmpty()) {
        QStringList names;
        for (const PluginEffect &effect : m_effects) {
            names << effect.name;
        }
        addField(m_effects.count() > 1 ? i18n("Adds effects") : i18n("Adds effect"), names.join(QStringLiteral(", ")));
    }
    const auto guidanceNames = [](const QStringList &paths) {
        QStringList names;
        for (const QString &path : paths) {
            names << QFileInfo(path).completeBaseName();
        }
        return names.join(QStringLiteral(", "));
    };
    if (!m_guidanceSkills.isEmpty()) {
        addField(i18n("Skills"), guidanceNames(m_guidanceSkills));
    }
    if (!m_guidanceLoops.isEmpty()) {
        addField(i18n("Loops"), guidanceNames(m_guidanceLoops));
    }
    addField(i18n("Type"), m_kind == QLatin1String("api") ? i18n("Online API (%1)", m_providerName) : i18n("Local model"));
    if (!m_author.isEmpty()) {
        addField(i18n("Author"), m_author);
    }
    addField(i18n("License"), m_license.isEmpty() ? i18n("not specified") : m_license);
    return fields;
}
