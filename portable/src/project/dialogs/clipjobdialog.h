// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QUrl>
#include <QVariantMap>
#include <optional>

// Keep edits local to the window until the user confirms.
class ClipJobDialog : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap initial MEMBER m_initial CONSTANT)
public:
    explicit ClipJobDialog(QVariantMap initial = {});
    Q_INVOKABLE QUrl directory(const QString &path) const;
    Q_INVOKABLE QUrl fileUrl(const QString &path) const;
    Q_INVOKABLE QString localPath(const QUrl &url) const;
    Q_INVOKABLE void accept(const QVariantMap &values);
    const std::optional<QVariantMap> &result() const { return m_result; }

Q_SIGNALS:
    void configureRequested();

protected:
    QVariantMap m_initial;

private:
    std::optional<QVariantMap> m_result;
};

class CutClipDialog final : public ClipJobDialog
{
    Q_OBJECT
public:
    CutClipDialog(const QString &path, const QString &info, const QString &video, const QString &audio, bool videoCopy, bool audioCopy,
                  const QString &source = {});
    Q_INVOKABLE QString outputError(const QString &path) const;
    Q_INVOKABLE bool exists(const QString &path) const;
    Q_INVOKABLE QString destination(const QString &path, const QString &video, const QString &audio) const;
    Q_INVOKABLE QString parameters(const QString &video, const QString &audio) const;

private:
    const QString m_source;
    const QString m_suffix;
};

class SceneDetectionDialog final : public ClipJobDialog
{
public:
    explicit SceneDetectionDialog(const QVariantList &categories);
};

class CustomJobDialog final : public ClipJobDialog
{
public:
    explicit CustomJobDialog(const QMap<QString, QString> &job);
    bool hasParameters() const;
    QMap<QString, QString> parameters() const;
};
