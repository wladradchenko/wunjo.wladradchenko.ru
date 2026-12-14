// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "settingsdraft.h"
#include <QUrl>

class EnvironmentSettings : public SettingsDraft
{
    Q_OBJECT
    Q_PROPERTY(int threadLimit READ threadLimit CONSTANT)
    Q_PROPERTY(QString movieFolder READ movieFolder CONSTANT)
    Q_PROPERTY(QString libraryFolder READ libraryFolder CONSTANT)
    Q_PROPERTY(QString projectFolderLabel READ projectFolderLabel NOTIFY changed)
    Q_PROPERTY(QString extensions READ extensions NOTIFY changed)
    Q_PROPERTY(bool titlebarOnly READ titlebarOnly WRITE setTitlebarOnly NOTIFY changed)
    Q_PROPERTY(bool dragSupported READ dragSupported CONSTANT)
    Q_PROPERTY(bool showDrag READ showDrag CONSTANT)

public:
    explicit EnvironmentSettings(QObject *parent);
    int threadLimit() const;
    QString movieFolder() const;
    QString libraryFolder() const;
    QString projectFolderLabel() const;
    QString extensions() const { return m_extensions; }
    bool titlebarOnly() const { return m_titlebarOnly; }
    void setTitlebarOnly(bool value);
    bool showDrag() const;
    bool dragSupported() const;
    Q_INVOKABLE QUrl fileUrl(const QString &path) const;
    Q_INVOKABLE void selectPath(const QString &key, const QUrl &url);
    void updateExternalApps();
    bool hasChanges() const;
    bool isDefault() const;
    void restoreDefaults();
    void apply();

Q_SIGNALS:
    void libraryChanged();

private:
    void updateExtensions();
    bool m_titlebarOnly;
    bool m_savedDrag;
    QString m_extensions;
};
