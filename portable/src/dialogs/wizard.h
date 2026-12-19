/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "project/dialogs/clipjobdialog.h"

class QTemporaryFile;
class QWindow;

class Wizard final : public ClipJobDialog
{
    Q_OBJECT
public:
    explicit Wizard(bool firstRun);
    bool run(QWindow *owner);
    static const QString fixWunjoRenderPath();
    static void slotCheckPrograms(QString &infos, QString &warnings, QString &errors);
    static const QString getHWCodecFriendlyName();
    static QVariantMap hardware();
    Q_INVOKABLE static QVariantMap checkHardware(bool decoding);
    Q_INVOKABLE static QString setDecoding(bool enabled, const QStringList &selected);
    Q_INVOKABLE void openManual();

private:
    void installExtraMimes(const QString &baseName, const QStringList &globs);
    void runUpdateMimeDatabase();
    void adjustSettings();
    bool checkHwEncoder(const QString &name, const QStringList &args, const QTemporaryFile &file);
    static void testHwEncoders();
    void checkMltComponents();

    QString m_errors;
    QString m_warnings;
    QString m_infos;
    const bool m_firstRun;
};
