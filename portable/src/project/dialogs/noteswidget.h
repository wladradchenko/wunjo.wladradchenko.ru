/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include <QPointer>
#include "widgets/quickpanel.h"
#include <QTextCursor>

class QSyntaxHighlighter;

class NotesWidget : public QuickPanel
{
    Q_OBJECT
    Q_PROPERTY(bool selectedTimecodes READ selectedTimecodes NOTIFY selectionChanged)

public:
    explicit NotesWidget(QObject *parent = nullptr);
    void setHtml(const QString &html);
    QString toHtml() const;
    QString toPlainText() const;
    Q_INVOKABLE void addProjectNote();
    void addTextNote(const QString &text);

    bool selectedTimecodes() const;
    Q_INVOKABLE void notifySelectionChanged();
    Q_INVOKABLE void insertTimecode();
    Q_INVOKABLE QString linkAtPosition(int position) const;
    Q_INVOKABLE void followLink(const QString &href);
    Q_INVOKABLE QString linkDescription(const QString &href) const;
    Q_INVOKABLE bool canCreateMarkerAt(int position) const;
    Q_INVOKABLE void createMarkers(int clickedPosition = -1);
    Q_INVOKABLE void reassignTimecodes(bool timelineClip);
    Q_INVOKABLE void pasteNotes();
    Q_INVOKABLE void insertLineBreak(bool softBreak);
    Q_INVOKABLE bool findText(const QString &query, bool backward, bool restart);

Q_SIGNALS:
    void textChanged();
    void selectionChanged();
    void seekProject(const QString &anchor);

protected:
    bool handlePanelEvent(QEvent *event) override;
    void changeEvent(QEvent *event);

private:
    struct Link {
        QString href;
        int start;
        int end;
    };

    QTextCursor cursor() const;
    void setSelection(int start, int end);
    QList<Link> timecodeLinks(int start, int end) const;
    QList<Link> selectedLinks() const;
    bool insertMonitorTimecode(QTextCursor &cursor);
    void renameClipLinks(const QString &uuid, const QString &name);
    void replaceLink(const Link &link, const QString &href, const QString &label);
    void linkify(int start, int end);

    QPointer<QTextDocument> m_document;
    QSyntaxHighlighter *m_linkColors{nullptr};
};
