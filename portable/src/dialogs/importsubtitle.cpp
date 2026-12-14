/*
    SPDX-FileCopyrightText: 2023 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "importsubtitle.h"

#include "bin/model/subtitlemodel.hpp"
#include "core.h"
#include "doc/wunjodoc.h"
#include "utils/subtitletextinput.h"

#include <KCharsets>
#include <KLocalizedString>
#include <QEventLoop>
#include <QFileInfo>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QSet>
#include <cmath>
#include <memory>

namespace {
QString inputPath(const QString &text)
{
    if (text.startsWith(QLatin1String("file:"), Qt::CaseInsensitive)) {
        return QUrl(text).toLocalFile();
    }
    return text.trimmed().isEmpty() ? QString() : QFileInfo(text).absoluteFilePath();
}

bool subtitleFile(const QFileInfo &file)
{
    static const QStringList suffixes{QStringLiteral("srt"), QStringLiteral("ass"), QStringLiteral("vtt"), QStringLiteral("sbv")};
    return suffixes.contains(file.suffix(), Qt::CaseInsensitive);
}
} // namespace

std::optional<ImportSubtitle::Options> ImportSubtitle::getOptions(const QString &path, bool createTrack, QWindow *owner)
{
    ImportSubtitle backend;
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ImportSubtitleDialog"));
    const std::unique_ptr<QObject> object(component.createWithInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(&backend)},
        {QStringLiteral("initialPath"), path}, {QStringLiteral("newTrackByDefault"), createTrack}}));
    auto *window = qobject_cast<QQuickWindow *>(object.get());
    if (!window) {
        qWarning().noquote() << component.errorString();
        return std::nullopt;
    }
    window->setTransientParent(owner);
    window->setModality(owner ? Qt::WindowModal : Qt::ApplicationModal);
    if (owner) {
        window->setScreen(owner->screen());
        window->setPosition(owner->geometry().center() - QPoint(window->width() / 2, window->height() / 2));
        connect(owner, &QObject::destroyed, window, &QWindow::close);
    }
    if (auto *project = pCore->currentDoc()) {
        connect(project, &QObject::destroyed, window, &QWindow::close);
    }
    QEventLoop loop;
    connect(window, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    window->show();
    window->requestActivate();
    if (window->isVisible()) {
        loop.exec();
    }
    return backend.m_options;
}

QVariantList ImportSubtitle::encodings() const
{
    auto *charsets = KCharsets::charsets();
    QVariantList entries;
    QSet<QString> seen;
    const auto descriptions = charsets->descriptiveEncodingNames();
    for (const auto &description : descriptions) {
        const QStringDecoder decoder(charsets->encodingForName(description).toUtf8().constData());
        if (!decoder.isValid()) {
            continue;
        }
        const QString encoding = QString::fromLatin1(decoder.name());
        if (!seen.contains(encoding)) {
            seen.insert(encoding);
            entries.append(QVariantMap{{QStringLiteral("name"), description}, {QStringLiteral("encoding"), encoding}});
        }
    }
    return entries;
}

double ImportSubtitle::projectFps() const
{
    return pCore->getCurrentFps();
}

QString ImportSubtitle::localPath(const QUrl &url) const
{
    return url.toLocalFile();
}

QVariantMap ImportSubtitle::inspect(const QString &text, const QString &requestedEncoding)
{
    const QString path = inputPath(text);
    const QFileInfo file(path);
    if (path.isEmpty() || !file.isFile() || !file.isReadable()) {
        return {{QStringLiteral("error"), path.isEmpty() ? QString() : i18n("Cannot read file %1", path)}};
    }
    if (!subtitleFile(file)) {
        return {{QStringLiteral("error"), i18n("Select an SRT, ASS, VTT or SBV subtitle file.")}};
    }

    QByteArray encoding = requestedEncoding.toUtf8();
    QString message;
    if (encoding.isEmpty()) {
        bool confident = false;
        encoding = SubtitleModel::guessFileEncoding(path, &confident);
        const QStringDecoder decoder(encoding.constData());
        if (!confident || !decoder.isValid()) {
            encoding = QByteArrayLiteral("UTF-8");
            message = i18n("Encoding could not be guessed, using UTF-8");
        } else {
            encoding = QByteArray(decoder.name());
            message = i18n("Encoding detected as %1", QString::fromLatin1(encoding));
        }
    }
    SubtitleTextInput input(path, encoding, 64 * 1024);
    if (!input.isOpen()) {
        return {{QStringLiteral("error"), i18n("Cannot read file %1", path)}};
    }
    QStringList lines;
    while (!input.stream().atEnd() && lines.size() < 30) {
        lines.append(input.stream().readLine(2048));
    }
    const QString preview = lines.join(QLatin1Char('\n'));
    if (preview.trimmed().isEmpty()) {
        return {{QStringLiteral("error"), i18n("The subtitle file is empty.")}};
    }
    return {{QStringLiteral("error"), QString()}, {QStringLiteral("text"), preview},
            {QStringLiteral("encoding"), QString::fromLatin1(encoding)}, {QStringLiteral("message"), message}};
}

bool ImportSubtitle::accept(const QString &text, const QString &encoding, bool createTrack, const QString &trackName,
                            bool atPlayhead, double sourceRate, double targetRate)
{
    const QString path = inputPath(text);
    const QFileInfo file(path);
    if (!file.isFile() || !subtitleFile(file) || !file.isReadable() || file.size() <= 0
        || !std::isfinite(sourceRate) || !std::isfinite(targetRate) || sourceRate <= 0 || targetRate <= 0) {
        return false;
    }
    m_options = Options{path, encoding.toUtf8(), trackName, createTrack, atPlayhead, float(sourceRate), float(targetRate)};
    return true;
}
