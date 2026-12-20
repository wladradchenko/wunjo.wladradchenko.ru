// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#include "quickparamwidget.hpp"
#include "assets/keyframes/model/keyframemodel.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "assets/stackitem.hpp"
#include "core.h"

#include "dialogs/userprompt.h"
#include <KIO/OpenUrlJob>
#include <KLocalizedString>
#include <QGuiApplication>
#include <QClipboard>
#include <QDir>
#include <QDomDocument>
#include <QStandardPaths>

using Model = AssetParameterModel;

namespace {
const QString methods = QStringLiteral(" gphq");

QString switchValue(QString value, int method, const QString &end)
{
    const QChar marker = methods.at(method);
    const QString separator = method == 0 ? QStringLiteral("=") : marker + QLatin1Char('=');
    auto segments = value.split(QLatin1Char('='));
    for (int i = 0; i + 1 < segments.size(); ++i) {
        auto &segment = segments[i];
        if (!segment.isEmpty() && methods.indexOf(segment.back()) > 0) {
            segment.chop(1);
        }
        if (segment.endsWith(QLatin1String(";-1")) && !end.isEmpty()) {
            segment.chop(2);
            segment += end;
        }
    }
    return segments.join(separator);
}
}

QuickParamWidget::QuickParamWidget(std::shared_ptr<Model> model, const QModelIndex &index, QObject *parent)
    : AbstractParamWidget(std::move(model), index, parent)
{
    const auto type = index.data(Model::TypeRole).value<ParamType>();
    QVariantMap properties;
    QString kind;
    switch (type) {
    case ParamType::UrlList:
    case ParamType::Position:
    case ParamType::Filterjob:
    case ParamType::PluginJob:
        return; // These editors need additional model-specific initial properties.
    case ParamType::Readonly:
        kind = QStringLiteral("copy");
        break;
    case ParamType::ListWithDependency:
        readDependencies();
        [[fallthrough]];
    case ParamType::List:
        kind = QStringLiteral("choice");
        break;
    case ParamType::Fontfamily:
        kind = QStringLiteral("font");
        break;
    case ParamType::Keywords: {
        const auto values = index.data(Model::ListValuesRole).toStringList();
        kind = QStringLiteral("text");
        // Splitting a missing paramlist yields a single empty string.
        if (values.size() > 1 || !values.value(0).isEmpty()) {
            const auto names = index.data(Model::ListNamesRole).toStringList();
            properties.insert(QStringLiteral("names"), names.size() == values.size() && !names.value(0).isEmpty() ? names : values);
            properties.insert(QStringLiteral("tokens"), values);
        }
        properties.insert(QStringLiteral("compact"), index.data(Model::CompactRole).toBool());
        break;
    }
    case ParamType::Wipe:
        kind = QStringLiteral("wipe");
        break;
    case ParamType::Url:
        kind = QStringLiteral("path");
        break;
    case ParamType::MultiSwitch: {
        const auto labels = KeyframeModel::getKeyframeTypes();
        QStringList choices;
        for (auto mode : {KeyframeType::Linear, KeyframeType::CubicIn, KeyframeType::ExponentialIn, KeyframeType::CubicOut, KeyframeType::ExponentialOut}) {
            choices << labels.value(mode);
        }
        properties.insert(QStringLiteral("names"), choices);
        kind = QStringLiteral("method");
        break;
    }
    case ParamType::EffectButtons: {
        const auto comments = index.data(Model::CommentRole).toString().split(QLatin1Char(';'));
        const auto icons = index.data(Model::ListValuesRole).toStringList();
        const auto names = index.data(Model::NameRole).toString().split(QLatin1Char(';'));
        QVariantList buttons;
        for (int i = 0; i < names.size(); ++i) {
            const auto hint = comments.value(i, names.at(i));
            buttons << QVariantMap{{"label", i18n(hint.toUtf8().constData())}, {"icon", icons.value(i, QStringLiteral("adjustlevels"))}};
        }
        properties.insert("choices", buttons);
        kind = QStringLiteral("buttons");
        break;
    }
    case ParamType::Bool:
    case ParamType::Switch:
        kind = QStringLiteral("check");
        break;
    default:
        kind = QStringLiteral("unsupported");
        properties.insert("value", index.data(Model::NameRole));
    }
    loadEditor(kind, properties);
    if (kind != "unsupported") {
        slotRefresh();
    }
}

void QuickParamWidget::loadEditor(const QString &kind, QVariantMap properties)
{
    properties.insert(QStringLiteral("kind"), kind);
    properties.insert(QStringLiteral("label"), m_index.data(Qt::DisplayRole));
    properties.insert(QStringLiteral("comment"), m_index.data(Model::CommentRole).toString());
    load(QStringLiteral("EffectParameter"), properties);
    connect(this, &StackItem::command, this, [this](const QString &action, const QVariant &data) {
        if (action == QLatin1String("value")) {
            const QString value = data.toString();
            if (value != m_index.data(Model::ValueRole).toString()) {
                setField("value", value);
                Q_EMIT valueChanged(m_index, value, true);
            }
        } else if (action == QLatin1String("select")) {
            selectChoice(data.toInt());
        } else if (action == QLatin1String("switch")) {
            const auto state = data.toMap();
            changeSwitch(state.value(QStringLiteral("checked")).toBool(), state.value(QStringLiteral("method")).toInt());
        } else if (action == QLatin1String("browse")) {
            browse(m_index.data(Model::ValueRole).toString(), m_index.data(Model::ModeRole) == QStringLiteral("save"));
        } else if (action == "fileSelected") {
            fileSelected(data.toUrl().toLocalFile());
        } else if (action == QLatin1String("path")) {
            const QFileInfo file(data.toString());
            if (file.isFile() || (m_index.data(Model::ModeRole) == QStringLiteral("save") && !file.fileName().isEmpty() && file.dir().exists())) {
                setField("value", file.absoluteFilePath());
                Q_EMIT valueChanged(m_index, file.absoluteFilePath(), true);
            } else {
                slotRefresh();
            }
        } else if (action == QLatin1String("copy")) {
            QGuiApplication::clipboard()->setText(m_index.data(Model::ValueRole).toString());
        } else if (action == QLatin1String("link")) {
            const QUrl link(data.toString());
            if (link.isLocalFile() && !QFileInfo::exists(link.toLocalFile())) {
                QDir().mkpath(link.toLocalFile());
            }
            auto *job = new KIO::OpenUrlJob(link);
            job->setUiDelegate(nullptr);
            connect(job, &KJob::result, this, [job] {
                if (job->error() && job->error() != KJob::KilledJobError) Prompt::error(nullptr, job->errorString());
            });
            job->start();
        }
    });
}

void QuickParamWidget::browse(const QString &path, bool save)
{
    const QFileInfo file(path);
    const auto filter = m_index.data(Model::FilterRole).toString();
    setField("filters", filter.split(QStringLiteral(";;"), Qt::SkipEmptyParts));
    setField("saveFile", save);
    setField("folder", QUrl::fromLocalFile(file.isDir() ? path : file.absolutePath()));
    setField("initialFile", path.isEmpty() || file.isDir() ? QUrl() : QUrl::fromLocalFile(path));
    setField("choosingFile", true);
}

void QuickParamWidget::fileSelected(const QString &path)
{
    if (!path.isEmpty()) {
        setField("value", path);
        Q_EMIT valueChanged(m_index, path, true);
    }
}

void QuickParamWidget::slotRefresh()
{
    const auto value = m_index.data(Model::ValueRole).toString();
    switch (m_index.data(Model::TypeRole).value<ParamType>()) {
    case ParamType::Readonly:
        setVisible(!value.isEmpty());
        break;
    case ParamType::List:
    case ParamType::ListWithDependency:
        refreshList(value);
        break;
    case ParamType::Bool:
    case ParamType::Switch:
    case ParamType::MultiSwitch:
        refreshSwitch(value);
        break;
    default:
        setField("value", value);
        break;
    }
}

void QuickParamWidget::slotShowComment(bool show)
{
    setField("showComment", show);
}

void QuickParamWidget::addChoice(const QString &label, const QString &value, const QUrl &image, const QString &hint)
{
    m_choices.append(QVariantMap{{QStringLiteral("text"), label}, {QStringLiteral("value"), value},
                                 {QStringLiteral("image"), image}, {QStringLiteral("hint"), hint}});
}

void QuickParamWidget::showChoices(const QString &value)
{
    int selected = m_choices.isEmpty() ? -1 : 0;
    const bool portable = value.startsWith(QLatin1String("/tmp/.mount_"));
    const QString tail = portable ? value.section(QLatin1Char('/'), -2) : QString();
    for (int i = 0; i < m_choices.size(); ++i) {
        const auto path = m_choices.at(i).toMap().value(QStringLiteral("value")).toString();
        if (path == value || (portable && path.endsWith(tail))) {
            selected = i;
            break;
        }
    }
    setField("choices", m_choices);
    setField("selected", selected);
}

void QuickParamWidget::refreshList(const QString &value)
{
    const auto names = m_index.data(Model::ListNamesRole).toStringList();
    const auto values = m_index.data(Model::ListValuesRole).toStringList();
    m_choices.clear();
    if (values.value(0) == QLatin1String("%lumaPaths")) {
        addChoice(i18n("None (Dissolve)"));
        const auto paths = pCore->getLumasForProfile();
        for (const auto &path : paths) {
            addChoice(pCore->nameForLumaFile(QFileInfo(path).fileName()), path, QFileInfo::exists(path) ? QUrl::fromLocalFile(path) : QUrl());
        }
    } else {
        for (int i = 0; i < values.size(); ++i) {
            addChoice(names.size() == values.size() ? names.at(i) : values.at(i), values.at(i));
        }
    }
    showChoices(value);
    checkDependencies(value);
}

void QuickParamWidget::selectChoice(int row)
{
    if (row >= 0 && row < m_choices.size()) {
        const auto value = m_choices.at(row).toMap().value(QStringLiteral("value")).toString();
        setField("selected", row);
        Q_EMIT valueChanged(m_index, value, true);
        checkDependencies(value);
    }
}

void QuickParamWidget::readDependencies()
{
    QDomDocument doc;
    doc.setContent(m_index.data(Model::ListDependenciesRole).toString());
    const auto nodes = doc.elementsByTagName(QStringLiteral("paramdependencies"));
    for (int i = 0; i < nodes.count(); ++i) {
        const auto node = nodes.at(i).toElement();
        const auto folder = node.attribute(QStringLiteral("folder"));
        if (folder.isEmpty()) {
            continue;
        }
        const auto files = node.attribute(QStringLiteral("files")).split(QLatin1Char(';'), Qt::SkipEmptyParts);
        const auto relative = folder.startsWith(QLatin1Char('/')) ? folder.mid(1) : folder;
        QString path = QDir(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation)).filePath(relative);
        // One tracker uses one directory. Never mix a partial user installation with the packaged models.
        const auto candidates = QStandardPaths::locateAll(QStandardPaths::AppDataLocation, relative, QStandardPaths::LocateDirectory);
        for (const auto &candidate : candidates) {
            const QDir dir(candidate);
            if (std::all_of(files.cbegin(), files.cend(), [&dir](const QString &name) { return QFileInfo(dir.filePath(name)).isFile(); })) {
                path = candidate;
                break;
            }
        }
        auto text = node.text();
        text.replace(QLatin1String("file://%folder"), QUrl::fromLocalFile(path).toString(QUrl::FullyEncoded).toHtmlEscaped());
        m_dependencies.insert(node.attribute(QStringLiteral("value")), {path, files, text});
    }
}

void QuickParamWidget::checkDependencies(const QString &value)
{
    if (m_dependencies.isEmpty()) {
        return;
    }
    const auto settings = m_dependencies.value(value);
    QDir folder(settings.folder);
    if (settings.folder.endsWith(QLatin1String("/opencvmodels")) && m_model->getParamFromName(QStringLiteral("modelsfolder")).toString() != folder.absolutePath()) {
        m_model->setParameter(QStringLiteral("modelsfolder"), folder.absolutePath(), false);
    }
    const bool missing = std::any_of(settings.files.cbegin(), settings.files.cend(), [&folder](const QString &file) { return !QFileInfo(folder.filePath(file)).isFile(); });
    setField("warning", missing ? settings.message : QString());
}

void QuickParamWidget::refreshSwitch(const QString &value)
{
    const auto type = m_index.data(Model::TypeRole).value<ParamType>();
    QString max = m_index.data(Model::MaxRole).toString();
    bool checked = value == max;
    if (type == ParamType::Bool) {
        checked = value.toInt() != 0;
    } else if (type == ParamType::MultiSwitch) {
        const auto pos = value.indexOf(QLatin1Char('='));
        const int method = pos > 0 ? qMax(0, int(methods.indexOf(value.at(pos - 1)))) : 0;
        setField("method", method);
        const int out = m_index.data(Model::OutRole).toInt() - m_index.data(Model::InRole).toInt();
        const bool timed = value.contains(QLatin1Char(':'));
        if (timed) {
            max.replace(QLatin1String("0="), QLatin1String("00:00:00.000="));
        }
        const auto end = value.contains(QLatin1String(";-1")) ? QString() : timed ? m_model->framesToTime(out) : QString::number(out);
        checked = switchValue(value, 0, {}) == switchValue(max, 0, end);
    } else if (!checked && value != m_index.data(Model::MinRole).toString() && value.contains(QLatin1Char(';'))) {
        checked = value.section(QLatin1Char(';'), 0, 0).endsWith(max.section(QLatin1Char(';'), 0, 0).section(QLatin1Char(' '), -1));
    }
    setField("checked", checked);
}

void QuickParamWidget::changeSwitch(bool checked, int method)
{
    const auto type = m_index.data(Model::TypeRole).value<ParamType>();
    QString value = m_index.data(checked ? Model::MaxRole : Model::MinRole).toString();
    if (type == ParamType::Bool) {
        value = QString::number(int(checked));
    } else if (type == ParamType::MultiSwitch && method >= 0 && method < methods.size()) {
        QString end;
        if (value.count(QLatin1Char('=')) >= 3) {
            const int out = m_index.data(Model::OutRole).toInt() - m_index.data(Model::InRole).toInt();
            end = m_model->framesToTime(out);
            if (value.startsWith(QLatin1String("0="))) {
                value.replace(0, 1, QStringLiteral("00:00:00.000"));
            }
        }
        value = switchValue(value, method, end);
    }
    setField("checked", checked);
    setField("method", method);
    Q_EMIT valueChanged(m_index, value, true);
}
