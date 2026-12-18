// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "chatgeneratorrules.h"
#include "plugins/pluginmanifest.h"

#include <KLocalizedString>
#include <QFileInfo>
#include <QRegularExpression>
#include <algorithm>

static QString tr8(const QString &text)
{
    return text.isEmpty() ? text : i18n(text.toUtf8().constData());
}

QStringList ChatGeneratorRules::kindNames(const QJsonObject &entries, const PluginMediaKind &kind)
{
    // by number, not as text: image2 before image10
    static const QRegularExpression numbered(QStringLiteral("^(\\D+)(\\d+)$"));
    QList<QPair<int, QString>> found;
    for (auto it = entries.constBegin(); it != entries.constEnd(); ++it) {
        const QRegularExpressionMatch match = numbered.match(it.key());
        if (match.hasMatch() && match.captured(1) == kind.key) {
            found.append({match.captured(2).toInt(), it.key()});
        }
    }
    std::sort(found.begin(), found.end());
    QStringList names;
    for (const auto &one : std::as_const(found)) {
        names << one.second;
    }
    return names;
}

int ChatGeneratorRules::allowed(const PluginMediaKind &kind, const QJsonObject &values)
{
    if (kind.maxByKey.isEmpty()) {
        return kind.max;
    }
    return kind.maxBy.value(values.value(kind.maxByKey).toVariant().toString(), kind.max);
}

QString ChatGeneratorRules::missing(const PluginGenerator &generator, const QJsonObject &values)
{
    for (const PluginField &field : generator.fields) {
        if (!field.showIfKey.isEmpty() && values.value(field.showIfKey).toVariant().toString() != field.showIfValue) {
            continue;
        }
        if (field.type == QLatin1String("media_list")) {
            const QJsonObject entries = values.value(field.key).toObject();
            if (field.required && entries.isEmpty()) {
                return i18n("Add %1", tr8(field.label).toLower());
            }
            for (const PluginMediaKind &kind : field.kinds) {
                const int most = allowed(kind, values);
                if (kindNames(entries, kind).size() > most) {
                    return most == 0 ? i18n("%1 is not taken here", tr8(kind.label)) : i18n("%1, no more than %2", tr8(kind.label), most);
                }
            }
            continue;
        }
        if (field.type == QLatin1String("media")) {
            const QJsonValue v = values.value(field.key);
            const QString path = v.isObject() ? v.toObject().value(QStringLiteral("path")).toString() : v.toString();
            if (field.required && (path.isEmpty() || !QFileInfo::exists(path))) {
                return i18n("Add %1", tr8(field.label));
            }
            continue;
        }
        if (field.required && (field.type == QLatin1String("text") || field.type == QLatin1String("set")) &&
            values.value(field.key).toString().trimmed().isEmpty()) {
            return field.type == QLatin1String("set") ? i18n("Upload a voice first") : i18n("Fill in %1", tr8(field.label).toLower());
        }
    }
    return {};
}

QString ChatGeneratorRules::gate(const PluginGenerator &generator, const QJsonObject &values, const QJsonObject &answer, int *price)
{
    using namespace Qt::StringLiterals;
    if (price) {
        *price = -1;
    }
    for (const auto &action : generator.actions) {
        if (!action.gate) {
            continue;
        }
        if (!answer[u"ok"_s].toBool() || answer[u"pending"_s].toBool() || answer[u"action"_s].toString() != action.id
            || !answer[u"asked"_s].isObject() || generator.withDefaults(answer[u"asked"_s].toObject()) != values) {
            return action.id;
        }
        if (price) {
            *price = answer[u"price"_s].toInt(-1);
        }
    }
    return {};
}
