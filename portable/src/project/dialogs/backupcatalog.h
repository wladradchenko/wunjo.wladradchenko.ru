// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QUrl>
#include <QVariantList>

class BackupCatalog : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString heading READ heading CONSTANT)
    Q_PROPERTY(bool allProjects READ allProjects CONSTANT)
    Q_PROPERTY(QVariantList entries READ entries CONSTANT)

public:
    BackupCatalog(const QUrl &project, const QUrl &projectFolder, const QString &projectId, QObject *parent = nullptr);
    QString heading() const;
    bool allProjects() const { return m_projectName.isEmpty(); }
    QVariantList entries() const { return m_entries; }
    QString selectedFile() const { return m_selectedFile; }

    Q_INVOKABLE bool choose(int index);
    Q_INVOKABLE void reveal(int index);

Q_SIGNALS:
    void revealRequested(const QUrl &file);

private:
    QString pathAt(int index) const;
    QString m_projectName;
    QVariantList m_entries;
    QString m_selectedFile;
};
