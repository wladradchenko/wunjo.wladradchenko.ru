// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#pragma once

#include <QObject>
#include <QVariant>
#include <QQuickItem>

class QWindow;

// Owns one QML component. The scene, layout and focus chain are shared by the whole stack.
class StackItem : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QQuickItem *item READ item CONSTANT)
    Q_PROPERTY(bool shown READ isVisible WRITE setVisible NOTIFY shownChanged)
    Q_PROPERTY(QString hint READ toolTip WRITE setToolTip NOTIFY hintChanged)
    Q_PROPERTY(bool frameDisplay READ frameDisplay CONSTANT)
public:
    explicit StackItem(QObject *parent);
    ~StackItem() override;
    void load(const QString &component, QVariantMap initial = {});
    QQuickItem *item() const { return m_item; }
    QWindow *ownerWindow() const;
    bool isVisible() const { return m_shown; }
    void setVisible(bool visible);
    bool isEnabled() const;
    void setEnabled(bool enabled);
    QString toolTip() const { return m_hint; }
    void setToolTip(const QString &hint);
    QVariantMap formRow(const QString &label = {});
    void setField(const char *name, const QVariant &value);
    QVariant field(const char *name) const;
    Q_INVOKABLE double evaluateNumber(const QString &text, double fallback) const;
    Q_INVOKABLE int dragMode() const;
    Q_INVOKABLE void setDragMode(int mode);
    Q_INVOKABLE bool directUpdate() const;
    Q_INVOKABLE void setDirectUpdate(bool enabled);
    bool frameDisplay() const;
    Q_INVOKABLE QString formatFrame(int frame, int offset) const;
    Q_INVOKABLE int parseFrame(const QString &text, int offset) const;

Q_SIGNALS:
    void command(const QString &name, const QVariant &value);
    void shownChanged();
    void hintChanged();

protected:
    void releaseItem();

private:
    QQuickItem *m_item{nullptr};
    QString m_hint;
    bool m_shown{true};
};
