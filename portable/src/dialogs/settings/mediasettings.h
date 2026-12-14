// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "settingsdraft.h"
#include <QMediaDevices>

class EncodingProfileSettings;

class MediaSettings : public SettingsDraft
{
    Q_OBJECT
    Q_PROPERTY(bool gpuAllowed MEMBER m_gpuAllowed CONSTANT)
    Q_PROPERTY(bool restartRequired READ restartRequired NOTIFY changed)
    Q_PROPERTY(QVariantList screens READ screens NOTIFY screensChanged)
    Q_PROPERTY(QVariantList drivers MEMBER m_drivers CONSTANT)
    Q_PROPERTY(QVariantList devices MEMBER m_devices NOTIFY devicesChanged)
    Q_PROPERTY(QVariantList backends MEMBER m_backends CONSTANT)
    Q_PROPERTY(QStringList inputs READ inputs NOTIFY inputsChanged)
    Q_PROPERTY(QVariantMap formats READ formats NOTIFY formatsChanged)
    Q_PROPERTY(QStringList decklinkInputs MEMBER m_decklinkInputs NOTIFY decklinkChanged)
    Q_PROPERTY(QStringList decklinkOutputs MEMBER m_decklinkOutputs NOTIFY decklinkChanged)
    Q_PROPERTY(int captureTab READ captureTab CONSTANT)

public:
    MediaSettings(bool gpuAllowed, EncodingProfileSettings *profiles, QObject *parent);
    QVariantList screens() const;
    QStringList inputs() const;
    QVariantMap formats() const;
    int captureTab() const;
    bool restartRequired() const;
    Q_INVOKABLE void revertGpu() { setValue(QStringLiteral("gpu_accel"), m_saved.value(QStringLiteral("gpu_accel"))); }
    Q_INVOKABLE void refreshDecklink();
    Q_INVOKABLE void selectInput(const QString &name);
    Q_INVOKABLE void useDeviceDefaults();
    Q_INVOKABLE void selectProfile(int category, int index);
    void apply();
    void restoreDefaults();

Q_SIGNALS:
    void screensChanged();
    void devicesChanged();
    void inputsChanged();
    void formatsChanged();
    void decklinkChanged();
    void resetConsumer(bool fullReset);

private:
    void loadPlaybackDevices();
    void updateInput(bool defaults);
    void refreshProfiles(int category, const QString &previous, const QString &replacement);
    QAudioDevice inputDevice() const;
    EncodingProfileSettings *m_profiles;
    QMediaDevices m_audio;
    bool m_gpuAllowed;
    QVariantList m_drivers;
    QVariantList m_devices;
    QVariantList m_backends;
    QStringList m_decklinkInputs;
    QStringList m_decklinkOutputs;
};
