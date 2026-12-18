/*
    SPDX-FileCopyrightText: 2020 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "subtitleedit.h"
#include <QEvent>

#include "bin/model/subtitlemodel.hpp"
#include "core.h"
#include "dialogs/subtitlestyleedit.h"
#include "monitor/monitor.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QFontDatabase>
#include <QQuickItem>
#include <QQuickTextDocument>
#include <QRegularExpression>
#include <QSyntaxHighlighter>
#include <QTextCursor>
#include <algorithm>
#include <limits>

namespace {
const QStringList textStyleTags{QStringLiteral("b"), QStringLiteral("i"), QStringLiteral("u"), QStringLiteral("s")};

bool styleValue(const QFont &font, const QString &tag)
{
    if (tag == QLatin1String("b")) {
        return font.bold();
    }
    if (tag == QLatin1String("i")) {
        return font.italic();
    }
    return tag == QLatin1String("u") ? font.underline() : font.strikeOut();
}

QString fontWeightOverride(const QFont &font)
{
    const auto weight = font.weight();
    if (weight == QFont::Normal || weight == QFont::Bold) {
        return QString::number(weight == QFont::Bold);
    }
    return QString::number(weight);
}

void setStyleValue(QFont &font, QStringView tag, int value)
{
    if (tag == QLatin1String("b")) {
        if (value >= QFont::Thin && value <= QFont::Black) {
            font.setWeight(QFont::Weight(value));
        } else {
            font.setBold(value != 0);
        }
    } else if (tag == QLatin1String("i")) {
        font.setItalic(value != 0);
    } else if (tag == QLatin1String("u")) {
        font.setUnderline(value != 0);
    } else {
        font.setStrikeOut(value != 0);
    }
}

QFont subtitleFont(const SubtitleStyle &style)
{
    QFont font(style.fontName());
    font.setPointSizeF(style.fontSize());
    font.setBold(style.bold());
    font.setItalic(style.italic());
    font.setUnderline(style.underline());
    font.setStrikeOut(style.strikeOut());
    return font;
}

QVariantMap scrollSettings(const QString &effect)
{
    int direction = 0;
    int speed = 10;
    int upper = 0;
    int lower = pCore->getCurrentFrameDisplaySize().height();
    const auto parts = effect.split(QLatin1Char(';'));
    bool scrolling = false;
    if (parts.size() >= 2 && parts.first() == QLatin1String("Banner")) {
        scrolling = true;
        speed = parts.at(1).toInt();
        direction = parts.value(2).toInt() == 1 ? 1 : 0;
    } else if (parts.size() >= 4 && (parts.first() == QLatin1String("Scroll down") || parts.first() == QLatin1String("Scroll up"))) {
        scrolling = true;
        direction = parts.first() == QLatin1String("Scroll down") ? 2 : 3;
        upper = parts.at(1).toInt();
        lower = parts.at(2).toInt();
        speed = parts.at(3).toInt();
    }
    return {{QStringLiteral("enabled"), scrolling}, {QStringLiteral("direction"), direction},
            {QStringLiteral("speed"), speed}, {QStringLiteral("upper"), upper}, {QStringLiteral("lower"), lower}};
}
} // namespace

class SubtitleDraftHighlighter final : public QSyntaxHighlighter
{
public:
    SubtitleDraftHighlighter(QTextDocument *document, const SubtitleEdit &editor)
        : QSyntaxHighlighter(document)
        , m_editor(editor)
    {
    }

protected:
    void highlightBlock(const QString &text) override
    {
        const int start = currentBlock().position();
        const int end = start + text.size();
        if (!m_editor.m_simple) {
            QTextCharFormat format;
            format.setForeground(QGuiApplication::palette().link().color());
            for (const auto &block : m_editor.m_projection.overrides) {
                if (block.source.start >= start && block.source.end <= end) {
                    setFormat(block.source.start - start, block.source.end - block.source.start, format);
                }
            }
            return;
        }
        if (text.isEmpty() || !m_editor.hasSubtitle()) {
            return;
        }
        int from = start;
        // Formats follow the visible character positions in the simple editor.
        const auto highlight = [this, start](int from, int to, const QFont &style) {
            if (from >= to) {
                return;
            }
            QTextCharFormat format;
            format.setFontWeight(style.weight());
            format.setFontItalic(style.italic());
            format.setFontUnderline(style.underline());
            format.setFontStrikeOut(style.strikeOut());
            setFormat(from - start, to - from, format);
        };
        const auto base = m_editor.baseFont();
        auto style = base;
        for (const auto &block : m_editor.m_projection.overrides) {
            const int to = block.visiblePosition;
            if (to >= end) {
                break;
            }
            if (to > from) {
                highlight(from, to, style);
                from = to;
            }
            m_editor.applyStyleTags(style, base, block.tags);
        }
        highlight(from, end, style);
    }

private:
    const SubtitleEdit &m_editor;
};

SubtitleEdit::SubtitleEdit(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
{
    setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("SubtitlesPanel"));
    if (auto *root = rootObject()) {
        if (auto *document = root->property("subtitleDocument").value<QQuickTextDocument *>()) {
            m_highlighter = new SubtitleDraftHighlighter(document->textDocument(), *this);
        }
    }
    connect(pCore.get(), &Core::updateProjectTimecode, this, &SubtitleEdit::stateChanged);
}

void SubtitleEdit::setModel(std::shared_ptr<SubtitleModel> model)
{
    if (m_model == model) {
        return;
    }
    if (m_model) {
        m_model->disconnect(this);
        disconnect(this, &SubtitleEdit::showSubtitleManager, m_model.get(), &SubtitleModel::showSubtitleManager);
    }
    m_model = std::move(model);
    m_layer = 0;
    m_activeSub = -1;
    if (m_model) {
        connect(m_model.get(), &SubtitleModel::dataChanged, this, [this] { refreshSubtitle(); });
        connect(m_model.get(), &SubtitleModel::rowsRemoved, this, [this] { refreshSubtitle(); });
        connect(m_model.get(), &SubtitleModel::modelReset, this, [this] { refreshSubtitle(); });
        connect(this, &SubtitleEdit::showSubtitleManager, m_model.get(), &SubtitleModel::showSubtitleManager);
    }
    refreshSubtitle();
}

bool SubtitleEdit::hasSubtitle() const
{
    return m_model && m_model->hasSubtitle(m_activeSub);
}

QVariantMap SubtitleEdit::state() const
{
    const bool active = hasSubtitle();
    const double fps = pCore->getCurrentFps();
    const int start = active ? m_model->getStartPosForId(m_activeSub).frames(fps) : 0;
    const int length = active ? m_model->getSubtitlePlaytime(m_activeSub) : 0;
    const QString effect = active ? m_model->getEffects(m_activeSub) : QString();
    QStringList styles;
    if (m_model) {
        for (const auto &[name, style] : m_model->getAllSubtitleStyles()) {
            styles.append(name);
        }
    }
    const double zoom = WunjoSettings::subtitleEditFontSize();
    return {{QStringLiteral("available"), bool(m_model)},
            {QStringLiteral("active"), active},
            {QStringLiteral("simple"), m_simple},
            {QStringLiteral("dirty"), active && m_draft != m_savedText},
            {QStringLiteral("length"), m_projection.text.size()},
            {QStringLiteral("start"), start},
            {QStringLiteral("end"), start + length},
            {QStringLiteral("duration"), length},
            {QStringLiteral("layer"), m_layer},
            {QStringLiteral("lastLayer"), m_model ? m_model->getMaxLayer() : 0},
            {QStringLiteral("styles"), styles},
            {QStringLiteral("style"), active ? m_model->getStyleName(m_activeSub) : QString()},
            {QStringLiteral("comment"), active && !m_model->getIsDialogue(m_activeSub)},
            {QStringLiteral("actor"), active ? m_model->getName(m_activeSub) : QString()},
            {QStringLiteral("left"), active ? m_model->getMarginL(m_activeSub) : 0},
            {QStringLiteral("right"), active ? m_model->getMarginR(m_activeSub) : 0},
            {QStringLiteral("vertical"), active ? m_model->getMarginV(m_activeSub) : 0},
            {QStringLiteral("effect"), effect},
            {QStringLiteral("scroll"), scrollSettings(effect)},
            {QStringLiteral("fontSize"), zoom > 0 ? zoom : double(QGuiApplication::font().pointSizeF())}};
}

void SubtitleEdit::refreshSubtitle()
{
    if (!hasSubtitle()) {
        m_activeSub = -1;
    } else {
        m_layer = m_model->getLayerForId(m_activeSub);
    }
    const QString text = m_activeSub >= 0 ? m_model->getText(m_activeSub) : QString();
    if (text != m_savedText || (m_activeSub < 0 && !m_draft.isEmpty())) {
        m_savedText = text;
        if (m_draft != text) {
            updateDraft(text);
            refreshEditor(m_draft.size());
        }
    }
    if (m_highlighter && m_simple) {
        m_highlighter->rehighlight();
    }
    Q_EMIT stateChanged();
}

void SubtitleEdit::setActiveSubtitle(int id)
{
    if (m_activeSub != id) {
        m_activeSub = id;
        m_savedText = hasSubtitle() ? m_model->getText(id) : QString();
        updateDraft(m_savedText);
        refreshEditor(m_draft.size());
    }
    refreshSubtitle();
}

bool SubtitleEdit::frameDisplay() const
{
    return WunjoSettings::frametimecode();
}

QString SubtitleEdit::formatFrame(int frame, int offset) const
{
    return frameDisplay() ? QString::number(frame) : pCore->timecode().getTimecodeFromFrames(frame + offset);
}

int SubtitleEdit::parseFrame(const QString &text, int offset) const
{
    const auto frames = frameDisplay() ? text.toLongLong() : qint64(pCore->timecode().getFrameCount(text)) - offset;
    return qBound<qint64>(qint64(0), frames, qint64(std::numeric_limits<int>::max()));
}

void SubtitleEdit::updateDraft(const QString &text)
{
    m_draft = text;
    m_projection = AssSubtitleText::project(m_draft);
}

void SubtitleEdit::refreshEditor(int cursorPosition, bool keepUndo)
{
    if (auto *root = rootObject()) {
        const auto text = m_simple ? m_projection.text : m_draft;
        const int position = m_simple ? m_projection.displayPosition(cursorPosition) : qBound(0, cursorPosition, int(text.size()));
        QMetaObject::invokeMethod(root, "loadText", Q_ARG(QVariant, QVariant(text)), Q_ARG(QVariant, QVariant(position)), Q_ARG(QVariant, QVariant(keepUndo)));
    }
    if (m_highlighter) {
        m_highlighter->rehighlight();
    }
}

void SubtitleEdit::replaceEditorText(const QString &text)
{
    if (m_highlighter) {
        QTextCursor cursor(m_highlighter->document());
        cursor.beginEditBlock();
        cursor.select(QTextCursor::Document);
        cursor.removeSelectedText();
        cursor.insertText(text);
        cursor.endEditBlock();
    }
}

void SubtitleEdit::editText(const QString &text)
{
    const auto &visibleText = m_simple ? m_projection.text : m_draft;
    if (!hasSubtitle() || text == visibleText) {
        return;
    }
    updateDraft(m_simple ? AssSubtitleText::replacePlainText(m_draft, m_projection, text) : text);
    if (m_highlighter) {
        m_highlighter->rehighlight();
    }
    Q_EMIT stateChanged();
}

int SubtitleEdit::sourcePosition(int cursorPosition) const
{
    return m_simple ? m_projection.sourcePosition(cursorPosition, m_draft.size()) : qBound(0, cursorPosition, int(m_draft.size()));
}

AssSubtitleText::Range SubtitleEdit::sourceSelection(int start, int end) const
{
    const int first = sourcePosition(start);
    const int last = m_simple && end > start && end <= m_projection.characters.size() ? m_projection.characters.at(end - 1).end : sourcePosition(end);
    return {first, qMax(first, last)};
}

int SubtitleEdit::visiblePosition(int cursorPosition) const
{
    return m_simple ? cursorPosition : m_projection.displayPosition(cursorPosition);
}

void SubtitleEdit::setSimpleEditor(bool simple, int cursorPosition)
{
    if (m_simple != simple) {
        const int position = sourcePosition(cursorPosition);
        m_simple = simple;
        refreshEditor(position);
        Q_EMIT stateChanged();
    }
}

void SubtitleEdit::zoomFont(bool larger)
{
    const double current = WunjoSettings::subtitleEditFontSize() > 0 ? WunjoSettings::subtitleEditFontSize()
                                                                     : QGuiApplication::font().pointSizeF();
    const double minimum = QFontDatabase::systemFont(QFontDatabase::SmallestReadableFont).pointSizeF();
    WunjoSettings::setSubtitleEditFontSize(qBound(minimum, larger ? current * 1.2 : current / 1.2, 96.));
    Q_EMIT stateChanged();
}

void SubtitleEdit::clearFormatting(int cursorPosition)
{
    if (hasSubtitle()) {
        const int position = visiblePosition(cursorPosition);
        updateDraft(AssSubtitleText::stripOverrides(m_draft));
        refreshEditor(m_projection.sourcePosition(position, m_draft.size()), true);
        Q_EMIT stateChanged();
    }
}

QStringList SubtitleEdit::completions(int cursorPosition) const
{
    return m_simple ? QStringList() : AssSubtitleText::completions(m_draft, cursorPosition);
}

bool SubtitleEdit::completeTag(const QString &tag, int cursorPosition)
{
    const int start = AssSubtitleText::completionStart(m_draft, cursorPosition);
    if (m_simple || start < 0 || !completions(cursorPosition).contains(tag)) {
        return false;
    }
    QString text = m_draft;
    text.replace(start, cursorPosition - start, tag);
    updateDraft(text);
    refreshEditor(start + tag.size(), true);
    Q_EMIT stateChanged();
    return true;
}

bool SubtitleEdit::handleAutoPair(int key, int start, int end)
{
    if (m_simple || !hasSubtitle()) {
        return false;
    }
    const auto selection = sourceSelection(start, end);
    const int position = selection.start;
    const auto before = position > 0 ? m_draft.at(position - 1) : QChar();
    const auto after = position < m_draft.size() ? m_draft.at(position) : QChar();
    bool inOverride = false;
    for (const auto &block : m_projection.overrides) {
        if (position > block.source.start && position < block.source.end) {
            inOverride = true;
            break;
        }
    }
    QString text = m_draft;
    int next = position + 1;
    if (key == Qt::Key_BraceLeft && !inOverride && before != QLatin1Char('\\')) {
        text.replace(position, selection.end - position, QStringLiteral("{}"));
    } else if (key == Qt::Key_ParenLeft && inOverride) {
        text.replace(position, selection.end - position, QStringLiteral("()"));
    } else if ((key == Qt::Key_BraceRight && before == QLatin1Char('{') && after == QLatin1Char('}'))
               || (key == Qt::Key_ParenRight && before == QLatin1Char('(') && after == QLatin1Char(')'))) {
        refreshEditor(next);
        return true;
    } else if (key == Qt::Key_Backspace && start == end && ((before == QLatin1Char('{') && after == QLatin1Char('}'))
               || (before == QLatin1Char('(') && after == QLatin1Char(')')))) {
        text.remove(position - 1, 2);
        next = position - 1;
    } else {
        return false;
    }
    updateDraft(text);
    refreshEditor(next, true);
    Q_EMIT stateChanged();
    return true;
}

void SubtitleEdit::applyText()
{
    if (!hasSubtitle() || m_draft == m_savedText) {
        return;
    }
    QString text = m_draft.trimmed();
    text.replace(QStringLiteral("\n\n"), QStringLiteral("\n"));
    if (QGuiApplication::layoutDirection() == Qt::RightToLeft && !text.startsWith(QChar(0x200e))) {
        text.prepend(QChar(0x200e));
    }
    if (m_model->setText(m_activeSub, text) || m_model->getText(m_activeSub) == text) {
        m_savedText = text;
        if (m_draft != text) {
            updateDraft(text);
            refreshEditor(text.size());
        }
    }
    Q_EMIT stateChanged();
}

void SubtitleEdit::navigate(bool forward)
{
    if (!m_model) {
        return;
    }
    const int playhead = pCore->getMonitorPosition();
    int next = -1;
    if (hasSubtitle()) {
        next = forward ? m_model->getNextSub(m_activeSub) : m_model->getPreviousSub(m_activeSub);
    } else {
        const auto ids = m_model->getItemsInRange(m_layer, playhead, playhead);
        if (!ids.empty()) {
            next = forward ? m_model->getNextSub(*ids.begin()) : m_model->getPreviousSub(*ids.begin());
        } else {
            const auto candidates = m_model->getItemsInRange(m_layer, forward ? playhead : 0, forward ? -1 : playhead);
            for (const int id : candidates) {
                if (next < 0 || (forward ? m_model->getStartPosForId(id) < m_model->getStartPosForId(next)
                                         : m_model->getSubtitleEnd(id) > m_model->getSubtitleEnd(next))) {
                    next = id;
                }
            }
        }
    }
    if (next >= 0) {
        applyText();
        pCore->getMonitor(Wunjo::ProjectMonitor)->requestSeek(m_model->getStartPosForId(next).frames(pCore->getCurrentFps()));
        pCore->selectTimelineItem(next);
    }
}

void SubtitleEdit::addSubtitleAtPlayhead()
{
    Q_EMIT addSubtitle(m_draft);
}

void SubtitleEdit::split(int cursorPosition)
{
    const int position = sourcePosition(cursorPosition);
    if (hasSubtitle() && position > 0 && position < m_draft.size()) {
        applyText();
        if (hasSubtitle()) {
            Q_EMIT cutSubtitle(m_activeSub, qMin(position, int(m_savedText.size())));
        }
    }
}

void SubtitleEdit::trimAtPlayhead(bool fromEnd)
{
    applyText();
    pCore->triggerAction(fromEnd ? QStringLiteral("resize_timeline_clip_end") : QStringLiteral("resize_timeline_clip_start"));
}

void SubtitleEdit::deleteSubtitle()
{
    if (hasSubtitle()) {
        pCore->triggerAction(QStringLiteral("delete_timeline_clip"));
    }
}

void SubtitleEdit::changeTime(int field, int frame, bool lockedDuration)
{
    if (!hasSubtitle()) {
        return;
    }
    applyText();
    const double fps = pCore->getCurrentFps();
    const int start = m_model->getStartPosForId(m_activeSub).frames(fps);
    const int duration = m_model->getSubtitlePlaytime(m_activeSub);
    if (field == 2) {
        if (frame > 0) {
            m_model->requestResize(m_activeSub, frame, true);
        }
    } else if (lockedDuration) {
        const int newStart = field == 0 ? frame : frame - duration;
        if (newStart >= 0) {
            m_model->requestSubtitleMove(m_activeSub, m_layer, GenTime(newStart, fps));
        }
    } else {
        const int resized = field == 0 ? start + duration - frame : frame - start;
        if (resized > 0) {
            m_model->requestResize(m_activeSub, resized, field == 1);
        }
    }
    Q_EMIT stateChanged();
}

void SubtitleEdit::setLayer(int layer)
{
    if (hasSubtitle() && layer >= 0 && layer <= m_model->getMaxLayer() && layer != m_layer) {
        m_model->requestSubtitleMove(m_activeSub, layer, m_model->getSubtitlePosition(m_activeSub));
        Q_EMIT stateChanged();
    }
}

void SubtitleEdit::selectStyle(const QString &name)
{
    if (hasSubtitle() && m_model->getAllSubtitleStyles().count(name)) {
        m_model->setStyleName(m_activeSub, name);
    }
}

void SubtitleEdit::editStyle()
{
    if (!hasSubtitle()) {
        return;
    }
    const auto model = m_model;
    const int id = m_activeSub;
    const QString previousName = model->getStyleName(id);
    QString name = previousName;
    bool ok = false;
    const auto style = SubtitleStyleEdit::getStyle(model->getSubtitleStyle(name), name, model, false, &ok, ownerWindow());
    if (ok && m_model == model) {
        model->setSubtitleStyle(name, style);
        if (name != previousName && model->hasSubtitle(id)) {
            model->setStyleName(id, name);
        }
        refreshSubtitle();
        pCore->refreshProjectMonitorOnce();
    }
}

void SubtitleEdit::openStyleManager()
{
    if (m_model) {
        applyText();
        Q_EMIT showSubtitleManager(2);
        refreshSubtitle();
    }
}

void SubtitleEdit::setComment(bool enabled)
{
    if (hasSubtitle()) {
        m_model->setIsDialogue(m_activeSub, !enabled);
    }
}

void SubtitleEdit::setActor(const QString &name)
{
    if (hasSubtitle()) {
        m_model->setName(m_activeSub, name);
    }
}

void SubtitleEdit::setMargin(int side, int value)
{
    if (!hasSubtitle()) {
        return;
    }
    switch (side) {
    case 0: m_model->setMarginL(m_activeSub, value); break;
    case 1: m_model->setMarginR(m_activeSub, value); break;
    case 2: m_model->setMarginV(m_activeSub, value); break;
    }
}

void SubtitleEdit::setEffects(const QString &effects)
{
    if (hasSubtitle()) {
        m_model->setEffects(m_activeSub, effects);
    }
}

void SubtitleEdit::setScrollEffect(bool enabled, int direction, int speed, int upper, int lower)
{
    if (!enabled) {
        setEffects({});
    } else if (direction < 2) {
        setEffects(QStringLiteral("Banner;%1;%2").arg(speed).arg(direction));
    } else {
        setEffects(QStringLiteral("%1;%2;%3;%4").arg(direction == 2 ? QStringLiteral("Scroll down") : QStringLiteral("Scroll up")).arg(upper).arg(lower).arg(speed));
    }
}

QFont SubtitleEdit::baseFont() const
{
    return hasSubtitle() ? subtitleFont(m_model->getSubtitleStyle(m_model->getStyleName(m_activeSub)))
                         : QGuiApplication::font();
}

void SubtitleEdit::applyStyleTags(QFont &style, const QFont &base, const QString &tags) const
{
    static const QRegularExpression pattern(QStringLiteral(R"(\\[1-4]?[A-Za-z]+\([^)]*\)|\\(?:(r|fn)([^\\}]*)|(fs|[bius])(-?\d+(?:\.\d+)?)))"));
    auto matches = pattern.globalMatch(tags);
    while (matches.hasNext()) {
        const auto tag = matches.next();
        const auto name = tag.capturedView(1);
        const auto value = tag.capturedView(2);
        const auto numericName = tag.capturedView(3);
        const auto number = tag.capturedView(4);
        if (name == QLatin1String("r")) {
            style = value.isEmpty() ? base : subtitleFont(m_model->getSubtitleStyle(value.toString()));
        } else if (name == QLatin1String("fn")) {
            style.setFamily(value.toString());
        } else if (numericName == QLatin1String("fs")) {
            if (const double size = number.toDouble(); size > 0) {
                style.setPointSizeF(size);
            }
        } else if (!numericName.isEmpty()) {
            setStyleValue(style, numericName, number.toInt());
        }
    }
}

QFont SubtitleEdit::fontAt(int rawPosition) const
{
    const auto base = baseFont();
    auto style = base;
    for (const auto &block : m_projection.overrides) {
        if (block.source.start > rawPosition) {
            break;
        }
        applyStyleTags(style, base, block.tags);
    }
    return style;
}

void SubtitleEdit::applyOverrideText(const QString &text, int rawCursor)
{
    updateDraft(text);
    refreshEditor(rawCursor, true);
    applyText();
    pCore->refreshProjectMonitorOnce();
}

void SubtitleEdit::toggleOverride(const QString &tag, int start, int end)
{
    if (!hasSubtitle() || !textStyleTags.contains(tag)) {
        return;
    }
    const auto selection = sourceSelection(start, end);
    const auto previous = fontAt(selection.end);
    const QString toggle = QString::number(!styleValue(fontAt(selection.start), tag));
    const QString restore = tag == QLatin1String("b") ? fontWeightOverride(previous) : QString::number(styleValue(previous, tag));
    applyOverrideText(AssSubtitleText::setOverride(m_draft, m_projection, selection, tag, toggle, restore), selection.start);
}

QFont SubtitleEdit::inlineFont(int cursorPosition) const
{
    return fontAt(sourcePosition(cursorPosition));
}

void SubtitleEdit::setInlineFont(const QFont &font, int cursorPosition)
{
    if (!hasSubtitle()) {
        return;
    }
    QString name = font.family();
    name.remove(QLatin1Char('}')).remove(QLatin1Char('\\'));
    const int position = sourcePosition(cursorPosition);
    const auto values = QList<QPair<QString, QString>>{
        {QStringLiteral("fn"), name}, {QStringLiteral("fs"), QString::number(font.pointSizeF())},
        {QStringLiteral("b"), fontWeightOverride(font)}, {QStringLiteral("i"), QString::number(font.italic())},
        {QStringLiteral("u"), QString::number(font.underline())}, {QStringLiteral("s"), QString::number(font.strikeOut())}};
    applyOverrideText(AssSubtitleText::setOverrides(m_draft, m_projection, position, values), position);
}

void SubtitleEdit::resetOverride(const QString &style, int start, int end)
{
    if (hasSubtitle()) {
        const auto selection = sourceSelection(start, end);
        applyOverrideText(AssSubtitleText::setOverride(m_draft, m_projection, selection, QStringLiteral("r"), style, {}), selection.start);
    }
}

QPoint SubtitleEdit::subtitlePosition() const
{
    if (!m_projection.overrides.isEmpty() && m_projection.overrides.first().source.start == 0) {
        const QString value = AssSubtitleText::overrideValue(m_projection.overrides.first().tags, QStringLiteral("pos"));
        if (!value.isEmpty()) {
            const auto coordinates = value.sliced(1, value.size() - 2).split(QLatin1Char(','));
            return {coordinates.value(0).toInt(), coordinates.value(1).toInt()};
        }
    }
    return {};
}

void SubtitleEdit::setSubtitlePosition(int x, int y)
{
    if (hasSubtitle()) {
        const QString value = QStringLiteral("(%1,%2)").arg(x).arg(y);
        applyOverrideText(AssSubtitleText::setOverride(m_draft, m_projection, {0, 0}, QStringLiteral("pos"), value, {}), 0);
    }
}
