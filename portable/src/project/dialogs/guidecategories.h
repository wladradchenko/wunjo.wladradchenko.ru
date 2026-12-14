// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include <QObject>
#include <QColor>
#include <QVariantList>

class WunjoDoc;

class GuideCategories : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList categories READ categories NOTIFY changed)
    Q_PROPERTY(bool editable MEMBER m_editable CONSTANT)

public:
    GuideCategories(WunjoDoc *doc, bool editable, QObject *parent);
    void reset(const QStringList &entries);
    QVariantList categories() const;
    QStringList entries() const;
    QMap<int, int> remapping() const { return m_remap; }
    Q_INVOKABLE QString saveCategory(int id, const QString &name, const QColor &color);
    Q_INVOKABLE void remove(int id, int replacement);

Q_SIGNALS:
    void changed();

private:
    struct Category {
        int id;
        QString name;
        QColor color;
        int usage;
    };
    QList<Category> m_categories;
    QMap<int, int> m_remap;
    int m_nextId = 0;
    bool m_editable;
};
