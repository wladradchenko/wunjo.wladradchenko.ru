// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QHash>
#include <QUuid>
#include <QSyntaxHighlighter>
#include <QJsonArray>
#include <QQuickItem>
#include <QTextBlock>

// The composer remains plain text. Each inserted occurrence has its own text
// format, so equal names, edits before a link and undo never require a name search.
class SceneMentions final : public QSyntaxHighlighter
{
public:
    explicit SceneMentions(QQuickItem *input);
    void insert(const QVariantMap &object);
    QJsonArray references() const;
    void restore(const QJsonArray &references);
protected:
    void highlightBlock(const QString &) override;
    bool eventFilter(QObject *object, QEvent *event) override;
private:
    struct Mention {
        int start;
        int end;
        QVariantMap object;
    };
    QList<Mention> mentions(const QTextBlock &block) const;
    void trackOccurrences(int position, int removed, int added);
    void expand(int &start, int &end) const;
    QHash<QUuid, int> m_positions;
    QQuickItem *m_input;
};
