/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include <QFile>
#include <QStringConverter>
#include <QTextStream>

class SubtitleTextInput
{
public:
    SubtitleTextInput(const QString &path, const QByteArray &encoding, qint64 sampleBytes = 0)
        : m_file(path)
        , m_stream(&m_file)
    {
        if (!m_file.open(QIODevice::ReadOnly)) {
            return;
        }
        if (const auto native = QStringConverter::encodingForName(encoding.constData())) {
            m_stream.setEncoding(*native);
        } else {
            QStringDecoder decoder(encoding.constData());
            if (decoder.isValid()) {
                const QByteArray bytes = sampleBytes > 0 ? m_file.read(sampleBytes) : m_file.readAll();
                m_decoded = decoder(bytes);
                m_stream.setString(&m_decoded, QIODevice::ReadOnly);
            }
        }
    }

    bool isOpen() const { return m_file.isOpen(); }
    QTextStream &stream() { return m_stream; }

private:
    QFile m_file;
    QString m_decoded;
    QTextStream m_stream;
};
