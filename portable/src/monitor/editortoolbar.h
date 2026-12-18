// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

class QAction;

#include <QPointer>
#include "widgets/quickpanel.h"
#include <QVariantList>

class ClipDuration;
class MenuModel;

class EditorToolBar final : public QuickPanel
{
    Q_OBJECT
public:
    explicit EditorToolBar(QObject *parent, bool monitor = false);
    ~EditorToolBar() override;
    void addControl(const QString &kind, QAction *action = nullptr, MenuModel *menu = nullptr, const QString &symbol = {});
    void addCommand(QAction *action, MenuModel *menu = nullptr);
    void publish();
    Q_INVOKABLE QString iconName(QAction *action) const;
    void setCommands(const QList<QAction *> &actions, int size);
    void setFrame(int frame);
    void setOffset(int offset);
    void setMaximum(int maximum);
    int frame() const { return m_frame; }
    QString displayText() const;
    void focusTimecode();
    void setOption(const char *key, const QVariant &value);

Q_SIGNALS:
    void resolutionChanged(int index);
    void seekRequested(int frame);
    void displayChanged(const QString &text);

private Q_SLOTS:
    void openMenu(int index, QPointF anchor);
    void rebuildTimeline();
    void refreshFormat();

private:
    QVariantList m_entries;
    QList<QPointer<MenuModel>> m_menus;
    QList<QPointer<QAction>> m_commands;
    ClipDuration *m_timecode{nullptr};
    int m_frame{0};
    int m_offset{0};
};
