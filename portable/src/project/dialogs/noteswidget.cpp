/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "noteswidget.h"
#include <QEvent>
#include "bin/bin.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "monitor/monitormanager.h"

#include <KLocalizedString>
#include <KStandardAction>
#include <QAction>
#include <QClipboard>
#include <QDesktopServices>
#include <QEvent>
#include <QGuiApplication>
#include <QMimeData>
#include <QQuickItem>
#include <QQuickTextDocument>
#include <QRegularExpression>
#include <QSignalBlocker>
#include <QSyntaxHighlighter>
#include <QTextBlock>
#include <QTextDocumentFragment>
#include <limits>
#include <optional>

namespace {
// Apply theme colors to the displayed links without changing the saved HTML.
class NotesLinkColors final : public QSyntaxHighlighter
{
public:
    using QSyntaxHighlighter::QSyntaxHighlighter;

protected:
    void highlightBlock(const QString &) override
    {
        const auto block = currentBlock();
        QTextCharFormat style;
        style.setForeground(QGuiApplication::palette().link().color());
        for (auto it = block.begin(); !it.atEnd(); ++it) {
            const auto part = it.fragment();
            if (!part.charFormat().anchorHref().isEmpty()) {
                setFormat(part.position() - block.position(), part.length(), style);
            }
        }
    }
};

struct TimecodeLink {
    QString clip;
    QUuid sequence;
    int frame;
};

std::optional<TimecodeLink> parseTimecodeLink(const QString &href)
{
    static const QRegularExpression syntax(QStringLiteral(R"(^(?:([\w{}-]+)([#!]))?(-?\d+)(?:\?-?\d+)?$)"));
    const auto match = syntax.match(href);
    if (!match.hasMatch()) {
        return std::nullopt;
    }
    bool ok;
    const int frame = match.captured(3).toInt(&ok);
    const auto separator = match.capturedView(2);
    const QString owner = match.captured(1);
    const QUuid sequence = separator == QLatin1String("!") ? QUuid(owner) : QUuid();
    if (!ok || (separator == QLatin1String("!") && sequence.isNull())) {
        return std::nullopt;
    }
    return TimecodeLink{separator == QLatin1String("#") ? owner : QString(), sequence, frame};
}

QTextCharFormat withoutAnchor(QTextCharFormat format)
{
    if (format.isAnchor()) {
        format.setAnchor(false);
        format.clearProperty(QTextFormat::AnchorHref);
        format.clearProperty(QTextFormat::AnchorName);
        format.clearProperty(QTextFormat::ForegroundBrush);
        format.clearProperty(QTextFormat::TextUnderlineStyle);
        format.clearProperty(QTextFormat::FontUnderline);
    }
    return format;
}

void insertLink(QTextCursor &cursor, const QString &href, const QString &label, const QColor &color)
{
    auto format = cursor.charFormat();
    format.setAnchor(true);
    format.setAnchorHref(href);
    format.setForeground(color);
    format.setFontUnderline(true);
    cursor.insertText(label, format);
}
} // namespace

NotesWidget::NotesWidget(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
{
    setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ProjectNotes"));

    if (auto *root = rootObject()) {
        auto *document = root->property("notesDocument").value<QQuickTextDocument *>();
        if (document) {
            m_document = document->textDocument();
        }
    }
    if (!m_document) {
        m_document = new QTextDocument(this);
    }
    m_linkColors = new NotesLinkColors(m_document.data());
    connect(m_document, &QTextDocument::contentsChanged, this, [this] {
        Q_EMIT textChanged();
        Q_EMIT selectionChanged();
    });
    const auto call = [this](const char *name) {
        if (auto *root = rootObject()) {
            QMetaObject::invokeMethod(root, name);
        }
    };
    for (auto *action : {KStandardAction::find(this, [call] { call("toggleSearch"); }, this),
                         KStandardAction::findNext(this, [call] { call("findNext"); }, this),
                         KStandardAction::findPrev(this, [call] { call("findPrevious"); }, this)}) {
        action->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    }
    connect(pCore->projectItemModel().get(), &ProjectItemModel::clipRenamed, this, &NotesWidget::renameClipLinks);
}

void NotesWidget::changeEvent(QEvent *event)
{
    if (event->type() == QEvent::PaletteChange && m_linkColors) {
        m_linkColors->rehighlight();
    }
}

void NotesWidget::setHtml(const QString &html)
{
    if (m_document) {
        {
            const QSignalBlocker block(this);
            m_document->setHtml(html);
            setSelection(0, 0);
        }
        Q_EMIT selectionChanged();
        if (auto *root = rootObject()) {
            QMetaObject::invokeMethod(root, "clearSearch");
        }
    }
}

QString NotesWidget::toHtml() const
{
    return m_document ? m_document->toHtml() : QString();
}

QString NotesWidget::toPlainText() const
{
    return m_document ? m_document->toPlainText() : QString();
}

QTextCursor NotesWidget::cursor() const
{
    if (!m_document) {
        return {};
    }
    QTextCursor result(m_document.data());
    if (const auto *root = rootObject(); root && !result.isNull()) {
        const int start = root->property("selectionStart").toInt();
        const int end = root->property("selectionEnd").toInt();
        const int position = root->property("cursorPosition").toInt();
        const int maximum = m_document->characterCount() - 1;
        result.setPosition(qBound(0, position == start ? end : start, maximum));
        result.setPosition(qBound(0, position, maximum), QTextCursor::KeepAnchor);
    } else if (!result.isNull()) {
        result.movePosition(QTextCursor::End);
    }
    return result;
}

void NotesWidget::setSelection(int start, int end)
{
    if (auto *root = rootObject()) {
        QMetaObject::invokeMethod(root, "setEditorSelection", Q_ARG(QVariant, QVariant(start)), Q_ARG(QVariant, QVariant(end)));
    }
}

QList<NotesWidget::Link> NotesWidget::timecodeLinks(int start, int end) const
{
    QList<Link> links;
    if (!m_document || end <= start) {
        return links;
    }
    for (auto block = m_document->findBlock(start); block.isValid() && block.position() < end; block = block.next()) {
        for (auto it = block.begin(); !it.atEnd(); ++it) {
            const auto fragment = it.fragment();
            const auto href = fragment.charFormat().anchorHref();
            const int position = fragment.position();
            const int finish = position + fragment.length();
            if (!parseTimecodeLink(href)) {
                continue;
            }
            if (!links.isEmpty() && links.last().end == position && links.last().href == href) {
                links.last().end = finish;
            } else {
                links.append({href, position, finish});
            }
        }
    }
    links.removeIf([start, end](const Link &link) { return link.end <= start || link.start >= end; });
    return links;
}

QList<NotesWidget::Link> NotesWidget::selectedLinks() const
{
    const auto selection = cursor();
    return timecodeLinks(selection.selectionStart(), selection.selectionEnd());
}

bool NotesWidget::selectedTimecodes() const
{
    return !selectedLinks().isEmpty();
}

void NotesWidget::notifySelectionChanged()
{
    Q_EMIT selectionChanged();
}

bool NotesWidget::insertMonitorTimecode(QTextCursor &edit)
{
    auto *monitors = pCore->monitorManager();
    const bool inClip = monitors->isActive(Wunjo::ClipMonitor);
    const int frame = inClip ? monitors->clipMonitor()->position() : monitors->projectMonitor()->position();
    QString href;
    QString prefix;
    if (inClip) {
        const QString binId = monitors->clipMonitor()->activeClipId();
        const QString uuid = pCore->projectItemModel()->getBinClipUuid(binId);
        if (binId.isEmpty() || uuid.isEmpty()) {
            pCore->displayMessage(i18n("Cannot add note, no clip selected in project bin"), ErrorMessage);
            return false;
        }
        href = QStringLiteral("%1#%2").arg(uuid).arg(frame);
        prefix = pCore->bin()->getBinClipName(binId);
    } else {
        const auto track = pCore->currentTrackInfo();
        href = QStringLiteral("%1!%2").arg(pCore->currentTimelineId().toString()).arg(frame);
        if (track.first != -1) {
            href += QStringLiteral("?%1").arg(track.first);
            prefix = track.second;
        }
    }
    const auto format = withoutAnchor(edit.charFormat());
    const QString timecode = pCore->timecode().getTimecodeFromFrames(frame);
    insertLink(edit, href, prefix.isEmpty() ? timecode : prefix + QLatin1Char(' ') + timecode,
               QGuiApplication::palette().link().color());
    edit.insertText(QStringLiteral(" "), format);
    return true;
}

void NotesWidget::insertTimecode()
{
    auto edit = cursor();
    if (!edit.isNull() && insertMonitorTimecode(edit)) {
        setSelection(edit.position(), edit.position());
    }
}

void NotesWidget::addProjectNote()
{
    auto edit = cursor();
    if (edit.isNull()) {
        return;
    }
    if (pCore->monitorManager()->isActive(Wunjo::ClipMonitor) && pCore->monitorManager()->clipMonitor()->activeClipId().isEmpty()) {
        pCore->displayMessage(i18n("Cannot add note, no clip selected in project bin"), ErrorMessage);
        return;
    }
    edit.beginEditBlock();
    if (!edit.atBlockStart()) {
        edit.movePosition(QTextCursor::EndOfBlock);
        edit.insertBlock();
    }
    const bool inserted = insertMonitorTimecode(edit);
    edit.endEditBlock();
    if (inserted) {
        setSelection(edit.position(), edit.position());
    }
}

void NotesWidget::addTextNote(const QString &text)
{
    if (m_document) {
        QTextCursor edit(m_document.data());
        edit.movePosition(QTextCursor::End);
        edit.insertHtml(text);
        setSelection(edit.position(), edit.position());
    }
}

QString NotesWidget::linkAtPosition(int position) const
{
    if (!m_document || position < 0 || position >= m_document->characterCount() - 1) {
        return {};
    }
    const auto block = m_document->findBlock(position);
    for (auto it = block.begin(); !it.atEnd(); ++it) {
        const auto part = it.fragment();
        if (position >= part.position() && position < part.position() + part.length()) {
            return part.charFormat().anchorHref();
        }
    }
    return {};
}

void NotesWidget::followLink(const QString &href)
{
    const auto link = parseTimecodeLink(href);
    if (!link) {
        const QUrl url(href);
        if (url.scheme() == QLatin1String("https") || url.scheme() == QLatin1String("http")) {
            QDesktopServices::openUrl(url);
        }
        return;
    }
    if (!link->clip.isEmpty()) {
        const QString binId = pCore->projectItemModel()->getBinClipIdByUuid(link->clip);
        if (binId.isEmpty()) {
            pCore->displayMessage(i18n("Cannot find project clip"), ErrorMessage);
        } else {
            pCore->selectBinClip(binId, true, link->frame, QPoint());
        }
        return;
    }
    Q_EMIT seekProject(href);
}

QString NotesWidget::linkDescription(const QString &href) const
{
    const auto link = parseTimecodeLink(href);
    if (link && !link->sequence.isNull()) {
        const QString binId = pCore->projectItemModel()->getSequenceId(link->sequence);
        if (!binId.isEmpty()) {
            return pCore->bin()->getBinClipName(binId);
        }
    }
    return {};
}

bool NotesWidget::canCreateMarkerAt(int position) const
{
    return position >= 0 && !timecodeLinks(position, position + 1).isEmpty();
}

void NotesWidget::createMarkers(int clickedPosition)
{
    auto links = selectedLinks();
    if (links.isEmpty() && clickedPosition >= 0) {
        links = timecodeLinks(clickedPosition, clickedPosition + 1);
    }
    if (links.isEmpty()) {
        return;
    }

    QMap<QString, QMap<int, QString>> clipMarkers;
    QMap<QUuid, QMap<int, QString>> guides;
    for (qsizetype i = 0; i < links.size(); ++i) {
        const auto &anchor = links.at(i);
        const auto timecode = parseTimecodeLink(anchor.href);
        QTextCursor comment(m_document.data());
        comment.setPosition(anchor.end);
        int limit = comment.block().position() + comment.block().length() - 1;
        if (i + 1 < links.size()) {
            limit = qMin(limit, links.at(i + 1).start);
        }
        comment.setPosition(limit, QTextCursor::KeepAnchor);
        const QString text = comment.selectedText().simplified().left(40);
        if (timecode->clip.isEmpty()) {
            if (timecode->sequence.isNull() || !pCore->projectItemModel()->getSequenceId(timecode->sequence).isEmpty()) {
                guides[timecode->sequence].insert(timecode->frame, text);
            }
        } else {
            const QString binId = pCore->projectItemModel()->getBinClipIdByUuid(timecode->clip);
            if (!binId.isEmpty()) {
                clipMarkers[binId].insert(timecode->frame, text);
            }
        }
    }
    for (auto it = clipMarkers.cbegin(); it != clipMarkers.cend(); ++it) {
        pCore->bin()->addClipMarker(it.key(), it.value());
    }
    if (!clipMarkers.isEmpty()) {
        const auto first = clipMarkers.cbegin();
        pCore->selectBinClip(first.key(), true, first.value().firstKey(), QPoint());
    }
    if (!guides.isEmpty()) {
        pCore->addGuides(guides);
    }
}

void NotesWidget::replaceLink(const Link &link, const QString &href, const QString &label)
{
    QTextCursor edit(m_document.data());
    edit.setPosition(link.end);
    edit.setPosition(link.start, QTextCursor::KeepAnchor);
    insertLink(edit, href, label, QGuiApplication::palette().link().color());
}

void NotesWidget::renameClipLinks(const QString &uuid, const QString &name)
{
    if (!m_document) {
        return;
    }
    const QString prefix = uuid + QLatin1Char('#');
    const auto links = timecodeLinks(0, m_document->characterCount() - 1);
    QTextCursor edit(m_document.data());
    edit.beginEditBlock();
    for (auto it = links.crbegin(); it != links.crend(); ++it) {
        if (it->href.startsWith(prefix)) {
            const int frame = parseTimecodeLink(it->href)->frame;
            replaceLink(*it, it->href, name + QLatin1Char(' ') + pCore->timecode().getTimecodeFromFrames(frame));
        }
    }
    edit.endEditBlock();
}

void NotesWidget::reassignTimecodes(bool timelineClip)
{
    const auto links = selectedLinks();
    if (links.isEmpty()) {
        return;
    }
    QString binId;
    int offset = 0;
    if (timelineClip) {
        const auto clipAndOffset = pCore->getSelectedClipAndOffset();
        binId = clipAndOffset.first;
        offset = clipAndOffset.second;
        if (binId.isEmpty()) {
            pCore->displayMessage(i18n("No clip selected in timeline"), ErrorMessage);
            return;
        }
    } else {
        binId = pCore->monitorManager()->clipMonitor()->activeClipId();
    }
    const QString uuid = binId.isEmpty() ? QString() : pCore->projectItemModel()->getBinClipUuid(binId);
    const QString prefix = uuid.isEmpty() ? QString() : pCore->bin()->getBinClipName(binId) + QLatin1Char(' ');
    QTextCursor edit(m_document.data());
    edit.beginEditBlock();
    for (auto it = links.crbegin(); it != links.crend(); ++it) {
        const qint64 position = qint64(parseTimecodeLink(it->href)->frame) - offset;
        if (position < -std::numeric_limits<int>::max() || position > std::numeric_limits<int>::max()) {
            continue;
        }
        const QString href = uuid.isEmpty() ? QString::number(position) : QStringLiteral("%1#%2").arg(uuid).arg(position);
        if (href != it->href) {
            replaceLink(*it, href, prefix + pCore->timecode().getTimecodeFromFrames(int(position)));
        }
    }
    edit.endEditBlock();
}

void NotesWidget::linkify(int start, int end)
{
    static const QRegularExpression timecode(QStringLiteral(R"(\b\d{2}:[0-5]\d:[0-5]\d[:;]\d{2,3}\b)"));
    for (auto token = m_document->find(timecode, start); !token.isNull() && token.selectionEnd() <= end;
         token = m_document->find(timecode, token.selectionEnd())) {
        const auto formats = token.block();
        bool linked = false;
        for (auto it = formats.begin(); !it.atEnd(); ++it) {
            const auto part = it.fragment();
            if (part.position() < token.selectionEnd() && part.position() + part.length() > token.selectionStart() && part.charFormat().isAnchor()) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            const int frame = pCore->timecode().getFrameCount(token.selectedText());
            QTextCharFormat format;
            format.setAnchor(true);
            format.setAnchorHref(QString::number(frame));
            format.setForeground(QGuiApplication::palette().link().color());
            format.setFontUnderline(true);
            token.mergeCharFormat(format);
        }
    }
}

void NotesWidget::pasteNotes()
{
    const auto *data = QGuiApplication::clipboard()->mimeData();
    auto edit = cursor();
    if (edit.isNull() || !data || (!data->hasHtml() && !data->hasText())) {
        return;
    }
    const int start = edit.selectionStart();
    edit.beginEditBlock();
    if (data->hasHtml()) {
        edit.insertFragment(QTextDocumentFragment::fromHtml(data->html(), m_document));
    } else {
        edit.insertText(data->text(), withoutAnchor(edit.charFormat()));
    }
    linkify(start, edit.position());
    edit.endEditBlock();
    setSelection(edit.position(), edit.position());
}

void NotesWidget::insertLineBreak(bool softBreak)
{
    auto edit = cursor();
    if (edit.isNull()) {
        return;
    }
    edit.beginEditBlock();
    if (!edit.hasSelection()) {
        linkify(edit.block().position(), edit.block().position() + edit.block().length() - 1);
    }
    const auto format = withoutAnchor(edit.charFormat());
    if (softBreak) {
        edit.insertText(QString(QChar::LineSeparator), format);
    } else {
        edit.insertBlock(edit.blockFormat(), format);
    }
    edit.endEditBlock();
    setSelection(edit.position(), edit.position());
}

bool NotesWidget::findText(const QString &query, bool backward, bool restart)
{
    if (!m_document || query.isEmpty()) {
        return false;
    }
    QTextDocument::FindFlags flags = backward ? QTextDocument::FindBackward : QTextDocument::FindFlags();
    const int boundary = backward ? m_document->characterCount() - 1 : 0;
    const auto saved = cursor();
    const int start = restart ? boundary : backward ? saved.selectionStart() : saved.selectionEnd();
    auto match = m_document->find(query, start, flags);
    if (match.isNull() && start != boundary) {
        match = m_document->find(query, boundary, flags);
    }
    if (match.isNull()) {
        return false;
    }
    setSelection(match.selectionStart(), match.selectionEnd());
    return true;
}

bool NotesWidget::handlePanelEvent(QEvent *event)
{
    switch (event->type()) {
    case QEvent::PaletteChange:
        changeEvent(static_cast<QEvent *>(event));
        return false;
    default:
        break;
    }
    return false;
}
