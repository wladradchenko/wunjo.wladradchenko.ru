/*  This file is part of Wunjo. See www.wunjo.online.
    SPDX-FileCopyrightText: 2024 Chengkun Chen <serix2004@gmail.com>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "asssubtitletext.h"

#include <QRegularExpression>
#include <algorithm>

namespace AssSubtitleText {
namespace {

static const QStringList ASSTagNames = {
    "\\b",    "\\i",     "\\u",    "\\s",        "\\fn",        "\\fs",   "\\r",     "\\pos",   "\\an",   "\\k",     "\\kf",    "\\ko", "\\q",    "\\p",
    "\\pbo",  "\\fad",   "\\fade", "\\org",      "\\c",         "\\1c",   "\\2c",    "\\3c",    "\\4c",   "\\alpha", "\\1a",    "\\2a", "\\3a",   "\\4a",
    "\\clip", "\\iclip", "\\t",    "\\cliprect", "\\icliprect", "\\bord", "\\xbord", "\\ybord", "\\shad", "\\xshad", "\\yshad", "\\be", "\\blur", "\\fr",
    "\\fax",  "\\fay",   "\\fscx", "\\fscy",     "\\fsp",       "\\frx",  "\\frz",   "\\fry",   "\\frz",  "\\fr",    "\\move"};


bool isEscaped(QStringView text, int index)
{
    int backslashes = 0;
    while (index > 0 && text.at(--index) == QLatin1Char('\\')) {
        ++backslashes;
    }
    return (backslashes % 2) != 0;
}

QRegularExpression tagPattern(const QString &name)
{
    QString value = QStringLiteral("-?\\d+(?:\\.\\d+)?");
    if (name == QLatin1String("r")) {
        value = QStringLiteral("[^\\\\}]*");
    } else if (name == QLatin1String("fn")) {
        value = QStringLiteral("[^\\\\}]+");
    } else if (name == QLatin1String("pos")) {
        value = QStringLiteral("\\([^)]*\\)");
    }
    return QRegularExpression(QStringLiteral("\\\\%1(%2)").arg(name, value));
}

QString tagBlock(const QString &name, const QString &value)
{
    return QStringLiteral("{\\%1%2}").arg(name, value);
}

QString escapePlainText(QString text)
{
    text.replace(QLatin1Char('{'), QStringLiteral("\\{"));
    text.replace(QLatin1Char('}'), QStringLiteral("\\}"));
    return text;
}

} // namespace

int Projection::sourcePosition(int position, int sourceLength) const
{
    return position < characters.size() ? characters.at(qMax(0, position)).start : sourceLength;
}

int Projection::displayPosition(int position) const
{
    return std::lower_bound(characters.cbegin(), characters.cend(), position, [](const Range &range, int sourcePosition) {
        return range.start < sourcePosition;
    }) - characters.cbegin();
}

Projection project(QStringView source)
{
    Projection result;
    result.text.reserve(source.size());
    for (int i = 0; i < source.size();) {
        const int start = i;
        const QChar character = source.at(i++);
        if (character == QLatin1Char('{') && !isEscaped(source, start)) {
            const int end = source.indexOf(QLatin1Char('}'), i);
            const int lineBreak = source.indexOf(QLatin1Char('\n'), i);
            if (end >= 0 && (lineBreak < 0 || end < lineBreak)) {
                result.overrides.append({{start, end + 1}, int(result.text.size()), source.sliced(i, end - i).toString()});
                i = end + 1;
                continue;
            }
        }
        if (character == QLatin1Char('\\') && i < source.size() && !isEscaped(source, start)) {
            const QChar escaped = source.at(i);
            if (escaped == QLatin1Char('{') || escaped == QLatin1Char('}')) {
                result.text.append(escaped);
                ++i;
            } else if (escaped == QLatin1Char('N') || escaped == QLatin1Char('n')) {
                result.text.append(QLatin1Char('\n'));
                ++i;
            } else if (escaped == QLatin1Char('h')) {
                result.text.append(QChar::Nbsp);
                ++i;
            } else {
                result.text.append(character);
            }
        } else {
            result.text.append(character);
        }
        result.characters.append({start, i});
    }
    return result;
}

QString replacePlainText(const QString &source, const Projection &projection, const QString &replacement)
{
    if (projection.text == replacement) {
        return source;
    }
    const auto &before = projection.text;
    int start = 0;
    const int shortest = qMin(before.size(), replacement.size());
    while (start < shortest && before.at(start) == replacement.at(start)) {
        ++start;
    }
    int end = before.size();
    int afterEnd = replacement.size();
    while (end > start && afterEnd > start && before.at(end - 1) == replacement.at(afterEnd - 1)) {
        --end;
        --afterEnd;
    }

    const int first = projection.sourcePosition(start, source.size());
    const int last = end > start ? projection.characters.at(end - 1).end : first;
    QString text = escapePlainText(replacement.mid(start, afterEnd - start));
    // Keep override blocks from the replaced span, since they also affect the following text.
    for (const auto &block : projection.overrides) {
        if (block.source.start >= first && block.source.end <= last) {
            text += source.mid(block.source.start, block.source.end - block.source.start);
        }
    }
    QString edited = source;
    edited.replace(first, last - first, text);
    return edited;
}

QString stripOverrides(const QString &source)
{
    const auto parsed = project(source);
    QString stripped = source;
    for (auto it = parsed.overrides.crbegin(); it != parsed.overrides.crend(); ++it) {
        stripped.remove(it->source.start, it->source.end - it->source.start);
    }
    return stripped;
}

QString overrideValue(QStringView tags, const QString &name)
{
    const auto match = tagPattern(name).matchView(tags);
    return match.hasMatch() ? match.captured(1) : QString();
}

QString setOverrides(const QString &source, const Projection &projection, int position,
                     const QList<QPair<QString, QString>> &values)
{
    const auto block = std::lower_bound(projection.overrides.cbegin(), projection.overrides.cend(), position,
                                        [](const Override &block, int cursor) { return block.source.end < cursor; });
    const bool inBlock = block != projection.overrides.cend() && block->source.start <= position;
    QString tags = inBlock ? block->tags : QString();
    for (const auto &[name, value] : values) {
        tags.remove(tagPattern(name));
        tags += QStringLiteral("\\%1%2").arg(name, value);
    }
    QString result = source;
    return inBlock ? result.replace(block->source.start + 1, block->tags.size(), tags)
                   : result.insert(position, QLatin1Char('{') + tags + QLatin1Char('}'));
}

QString setOverride(const QString &source, const Projection &projection, Range selection, const QString &name,
                    const QString &value, const QString &restore)
{
    if (selection.start == selection.end) {
        return setOverrides(source, projection, selection.start, {{name, value}});
    }

    for (const auto &block : projection.overrides) {
        if (block.source.start < selection.start && selection.start < block.source.end) {
            selection.start = block.source.end;
        }
        if (block.source.start < selection.end && selection.end < block.source.end) {
            selection.end = block.source.start;
        }
    }
    if (selection.end <= selection.start) {
        return setOverrides(source, projection, selection.start, {{name, value}});
    }
    const auto pattern = tagPattern(name);
    QString result = source;
    result.insert(selection.end, tagBlock(name, restore));
    for (auto it = projection.overrides.crbegin(); it != projection.overrides.crend(); ++it) {
        if (it->source.start >= selection.start && it->source.end <= selection.end) {
            QString tags = it->tags;
            tags.remove(pattern);
            if (tags.isEmpty()) {
                result.remove(it->source.start, it->source.end - it->source.start);
            } else {
                result.replace(it->source.start + 1, it->tags.size(), tags);
            }
        }
    }
    return result.insert(selection.start, tagBlock(name, value));
}

int completionStart(const QString &text, int position)
{
    int start = position;
    while (start > 0 && text.at(start - 1).isLetterOrNumber()) {
        --start;
    }
    if (start == 0 || text.at(start - 1) != QLatin1Char('\\')) {
        return -1;
    }
    const auto preceding = text.left(start - 1);
    const auto block = preceding.lastIndexOf(QLatin1Char('{'));
    return block >= 0 && block > preceding.lastIndexOf(QLatin1Char('}')) && !isEscaped(text, block) ? start - 1 : -1;
}

QStringList completions(const QString &text, int position)
{
    const int start = completionStart(text, position);
    if (start < 0) {
        return {};
    }
    QStringList matches = ASSTagNames.filter(text.mid(start, position - start), Qt::CaseInsensitive);
    matches.removeDuplicates();
    return matches;
}

} // namespace AssSubtitleText
