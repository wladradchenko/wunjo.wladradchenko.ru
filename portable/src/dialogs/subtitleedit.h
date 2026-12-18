/*
    SPDX-FileCopyrightText: 2020 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include "asssubtitletext.h"

#include "widgets/quickpanel.h"
#include <QVariantMap>
#include <memory>

class SubtitleModel;
class SubtitleDraftHighlighter;

class SubtitleEdit : public QuickPanel
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap state READ state NOTIFY stateChanged)
    Q_PROPERTY(bool frameDisplay READ frameDisplay NOTIFY stateChanged)

public:
    explicit SubtitleEdit(QObject *parent = nullptr);
    void setModel(std::shared_ptr<SubtitleModel> model);
    QVariantMap state() const;
    bool frameDisplay() const;

    Q_INVOKABLE QString formatFrame(int frame, int offset) const;
    Q_INVOKABLE int parseFrame(const QString &text, int offset) const;
    Q_INVOKABLE void editText(const QString &text);
    Q_INVOKABLE void replaceEditorText(const QString &text);
    Q_INVOKABLE void setSimpleEditor(bool simple, int cursorPosition);
    Q_INVOKABLE void zoomFont(bool larger);
    Q_INVOKABLE void clearFormatting(int cursorPosition);
    Q_INVOKABLE QStringList completions(int cursorPosition) const;
    Q_INVOKABLE bool completeTag(const QString &tag, int cursorPosition);
    Q_INVOKABLE bool handleAutoPair(int key, int start, int end);
    Q_INVOKABLE int visiblePosition(int cursorPosition) const;
    Q_INVOKABLE void applyText();
    Q_INVOKABLE void navigate(bool forward);
    Q_INVOKABLE void addSubtitleAtPlayhead();
    Q_INVOKABLE void split(int cursorPosition);
    Q_INVOKABLE void trimAtPlayhead(bool fromEnd);
    Q_INVOKABLE void deleteSubtitle();
    Q_INVOKABLE void changeTime(int field, int frame, bool lockedDuration);
    Q_INVOKABLE void setLayer(int layer);
    Q_INVOKABLE void selectStyle(const QString &name);
    Q_INVOKABLE void editStyle();
    Q_INVOKABLE void openStyleManager();
    Q_INVOKABLE void setComment(bool enabled);
    Q_INVOKABLE void setActor(const QString &name);
    Q_INVOKABLE void setMargin(int side, int value);
    Q_INVOKABLE void setEffects(const QString &effects);
    Q_INVOKABLE void setScrollEffect(bool enabled, int direction, int speed, int upper, int lower);
    Q_INVOKABLE void toggleOverride(const QString &tag, int start, int end);
    Q_INVOKABLE QFont inlineFont(int cursorPosition) const;
    Q_INVOKABLE void setInlineFont(const QFont &font, int cursorPosition);
    Q_INVOKABLE void resetOverride(const QString &style, int start, int end);
    Q_INVOKABLE QPoint subtitlePosition() const;
    Q_INVOKABLE void setSubtitlePosition(int x, int y);

public Q_SLOTS:
    void setActiveSubtitle(int id);

Q_SIGNALS:
    void addSubtitle(const QString &text);
    void cutSubtitle(int id, int cursorPosition);
    void showSubtitleManager(int page);
    void stateChanged();

private:
    friend class SubtitleDraftHighlighter;

    bool hasSubtitle() const;
    void refreshSubtitle();
    void refreshEditor(int cursorPosition, bool keepUndo = false);
    void updateDraft(const QString &text);
    void applyOverrideText(const QString &text, int rawCursor);
    int sourcePosition(int cursorPosition) const;
    AssSubtitleText::Range sourceSelection(int start, int end) const;
    QFont baseFont() const;
    void applyStyleTags(QFont &style, const QFont &base, const QString &tags) const;
    QFont fontAt(int rawPosition) const;

    std::shared_ptr<SubtitleModel> m_model;
    SubtitleDraftHighlighter *m_highlighter{nullptr};
    int m_activeSub{-1};
    int m_layer{0};
    bool m_simple{false};
    QString m_savedText;
    QString m_draft;
    AssSubtitleText::Projection m_projection;
};
