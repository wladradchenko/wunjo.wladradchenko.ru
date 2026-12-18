// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "proxywarning.h"
#include "utils/uiutils.h"

#include <algorithm>

using namespace Qt::StringLiterals;

namespace
{
QString highlighted(const QString &text)
{
    return u"<span style=\"background-color:#892835;color:#ffffff\">"_s + text.toHtmlEscaped() + u"</span>"_s;
}
}

ProxyWarning::ProxyWarning(const QString &projectName, const QString &encoder, const QMap<QString, QString> &properties)
    : m_projectName(projectName)
    , m_encoder(encoder)
    , m_parameters(properties.value(u"proxyparams"_s).remove(u'\\'))
    , m_extension(properties.value(u"proxyextension"_s))
{
    if (m_parameters.isEmpty()) {
        return;
    }
    const auto forbidden = UiUtils::getProxyForbiddenParams();
    m_blocked = m_extension.size() > 8 || std::any_of(forbidden.cbegin(), forbidden.cend(), [this](const QString &arg) {
        return m_parameters.contains(arg);
    });
    if (!m_blocked) {
        m_unknown = UiUtils::checkUnknownProxyParams(m_parameters);
    }
}

QString ProxyWarning::commandHtml() const
{
    const QString prefix = m_encoder + u" -i input.mp4 "_s;
    const QString suffix = u" out."_s + m_extension;
    if (m_blocked) {
        return highlighted(prefix + m_parameters + suffix);
    }

    // Keep option values together with their names. Mark every occurrence, including the first argument.
    const QString arguments = u' ' + m_parameters;
    const auto parts = arguments.split(u" -"_s);
    QStringList formatted;
    if (!parts.first().trimmed().isEmpty()) {
        formatted.append(parts.first().trimmed().toHtmlEscaped());
    }
    for (int i = 1; i < parts.size(); ++i) {
        const QString argument = u'-' + parts.at(i);
        const auto name = UiUtils::proxyParameterName(parts.at(i));
        formatted.append(m_unknown.contains(name) ? highlighted(argument) : argument.toHtmlEscaped());
    }
    return prefix.toHtmlEscaped() + formatted.join(u' ') + suffix.toHtmlEscaped();
}

void ProxyWarning::accept(bool allowProject, bool always)
{
    if (m_blocked || !allowProject) {
        m_decision = Decision::Discard;
    } else {
        m_decision = always ? Decision::AllowAlways : Decision::AllowProject;
    }
}

bool ProxyWarning::apply(QMap<QString, QString> &properties) const
{
    if (!required()) {
        return true;
    }
    if (m_decision == Decision::Discard) {
        properties.remove(u"proxyparams"_s);
        properties.remove(u"proxyextension"_s);
    }
    return m_decision != Decision::Abort;
}

QStringList ProxyWarning::parametersToRemember() const
{
    return m_decision == Decision::AllowAlways ? m_unknown : QStringList();
}
