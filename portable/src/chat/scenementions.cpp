// SPDX-License-Identifier: GPL-3.0-only
#include "scenementions.h"
#include <QJsonObject>
#include <QKeyEvent>
#include <QQuickTextDocument>
#include <QTextCursor>
#include <QTextDocument>
#include <QUuid>

using namespace Qt::StringLiterals;

namespace {
constexpr int Occurrence = QTextFormat::UserProperty + 1;

QTextCharFormat tag(const QVariantMap &object)
{
    QTextCharFormat format;
    format.setProperty(QTextFormat::UserProperty, object);
    // Even adjacent mentions of the same object must be distinct fragments.
    format.setProperty(Occurrence, QUuid::createUuid());
    return format;
}
}

SceneMentions::SceneMentions(QQuickItem *input)
    : QSyntaxHighlighter(input)
    , m_input(input)
{
    auto *doc = input->property("textDocument").value<QQuickTextDocument *>();
    Q_ASSERT(doc);
    // Qt carries the formatting of the preceding character into new text,
    // including after a line break. Keep only the original occurrence tagged.
    connect(doc->textDocument(), &QTextDocument::contentsChange, this, &SceneMentions::trackOccurrences);
    setDocument(doc->textDocument());
    input->installEventFilter(this);
    connect(input, &QQuickItem::paletteChanged, this, &SceneMentions::rehighlight);
}

void SceneMentions::trackOccurrences(int position, int removed, int added)
{
    // Keep the position of each original tag without modifying the undo stack.
    // An ordinary paste or line break can inherit the preceding text format.
    for (auto it = m_positions.begin(); it != m_positions.end();) {
        if (it.value() >= position + removed) {
            it.value() += added - removed;
        } else if (it.value() >= position) {
            it = m_positions.erase(it);
            continue;
        }
        ++it;
    }
    if (!added || !document()) {
        return;
    }
    // Recover complete tags introduced by a click, restore, Undo or Redo.
    const int end = position + added;
    for (auto block = document()->findBlock(position); block.isValid() && block.position() < end; block = block.next()) {
        for (auto it = block.begin(); !it.atEnd(); ++it) {
            const auto fragment = it.fragment();
            if (fragment.position() < position || fragment.position() >= end) {
                continue;
            }
            const auto format = fragment.charFormat();
            const auto id = format.property(Occurrence).toUuid();
            if (id.isNull() || m_positions.contains(id)) {
                continue;
            }
            const auto name = format.property(QTextFormat::UserProperty).toMap().value(u"name"_s).toString();
            if (!name.isEmpty() && fragment.position() + name.size() <= end && fragment.text().startsWith(name)) {
                m_positions.insert(id, fragment.position());
            }
        }
    }
}

QList<SceneMentions::Mention> SceneMentions::mentions(const QTextBlock &block) const
{
    QList<Mention> result;
    for (auto it = block.begin(); !it.atEnd(); ++it) {
        const auto fragment = it.fragment();
        const auto format = fragment.charFormat();
        const auto start = m_positions.value(format.property(Occurrence).toUuid(), -1);
        if (start < fragment.position() || start >= fragment.position() + fragment.length()) {
            continue;
        }
        const auto object = format.property(QTextFormat::UserProperty).toMap();
        const auto name = object.value(u"name"_s).toString();
        if (!name.isEmpty() && fragment.text().mid(start - fragment.position()).startsWith(name)) {
            result.append({start, start + int(name.size()), object});
        }
    }
    return result;
}

void SceneMentions::highlightBlock(const QString &)
{
    QTextCharFormat format;
    format.setForeground(m_input->property("mentionColor").value<QColor>());
    format.setFontUnderline(true);
    const auto block = currentBlock();
    for (const auto &m : mentions(block)) {
        setFormat(m.start - block.position(), m.end - m.start, format);
    }
}

QJsonArray SceneMentions::references() const
{
    const auto text = document()->toPlainText();
    const auto offset = text.indexOf(text.trimmed());
    QJsonArray result;
    for (auto block = document()->begin(); block.isValid(); block = block.next()) {
        for (const auto &m : mentions(block)) {
            auto object = QJsonObject::fromVariantMap(m.object);
            object.insert(u"offset"_s, m.start - offset);
            result.append(object);
        }
    }
    return result;
}

void SceneMentions::restore(const QJsonArray &references)
{
    for (const auto &value : references) {
        auto object = value.toObject();
        const auto start = object.take(u"offset"_s).toInt();
        const auto name = object.value(u"name"_s).toString();
        if (start >= 0 && document()->toPlainText().mid(start, name.size()) == name) {
            QTextCursor cursor(document());
            cursor.setPosition(start);
            cursor.setPosition(start + name.size(), QTextCursor::KeepAnchor);
            cursor.setCharFormat(tag(object.toVariantMap()));
        }
    }
}

void SceneMentions::expand(int &start, int &end) const
{
    for (auto block = document()->findBlock(start); block.isValid() && block.position() <= end; block = block.next()) {
        for (const auto &m : mentions(block)) {
            if (start < m.end && end > m.start) {
                start = qMin(start, m.start);
                end = qMax(end, m.end);
            }
        }
    }
}

void SceneMentions::insert(const QVariantMap &object)
{
    int start = m_input->property("selectionStart").toInt();
    int end = m_input->property("selectionEnd").toInt();
    expand(start, end);
    QTextCursor cursor(document());
    cursor.setPosition(start);
    cursor.setPosition(end, QTextCursor::KeepAnchor);
    cursor.beginEditBlock();
    if (start && !document()->characterAt(start - 1).isSpace()) {
        cursor.insertText(u" "_s, QTextCharFormat());
    }
    // Apply the format as a separate operation inside this edit block so
    // Qt cannot merge subsequent typing into the mention's undo command.
    const auto name = object.value(u"name"_s).toString();
    cursor.insertText(name, QTextCharFormat());
    const int next = cursor.position();
    cursor.setPosition(next - name.size(), QTextCursor::KeepAnchor);
    cursor.setCharFormat(tag(object));
    cursor.endEditBlock();
    m_input->setProperty("cursorPosition", next);
    m_input->forceActiveFocus();
}

bool SceneMentions::eventFilter(QObject *object, QEvent *event)
{
    if (object != m_input || event->type() != QEvent::KeyPress) {
        return false;
    }
    const auto *key = static_cast<QKeyEvent *>(event);
    const bool back = key->key() == Qt::Key_Backspace;
    const bool del = key->key() == Qt::Key_Delete;
    const bool replacement = key->matches(QKeySequence::Paste) || key->matches(QKeySequence::Cut)
        || (!key->text().isEmpty() && key->text().front().isPrint());
    if (!back && !del && !replacement) {
        return false;
    }
    int start = m_input->property("selectionStart").toInt();
    int end = m_input->property("selectionEnd").toInt();
    if (start == end) {
        if (back && start > 0) {
            --start;
        } else if (del && end < document()->characterCount() - 1) {
            ++end;
        }
    }
    const int from = start, to = end;
    expand(start, end);
    if (start != from || end != to) {
        QMetaObject::invokeMethod(m_input, "select", Q_ARG(int, start), Q_ARG(int, end));
    }
    return false;
}
