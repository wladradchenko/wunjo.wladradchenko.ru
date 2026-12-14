/*
    SPDX-FileCopyrightText: 2024 Chengkun Chen <serix2004@gmail.com>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "subtitlestyleedit.h"

#include "bin/model/subtitlemodel.hpp"
#include "core.h"
#include "doc/kthumb.h"
#include "doc/wunjodoc.h"

#include <KLocalizedString>
#include <QDir>
#include <QEventLoop>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickImageProvider>
#include <QQuickWindow>
#include <QScopeGuard>
#include <QTemporaryFile>
#include <QUrl>
#include <QUuid>
#include <QWidget>
#include <mlt++/Mlt.h>

namespace {
class StylePreviewProvider final : public QQuickImageProvider
{
public:
    explicit StylePreviewProvider(const QImage &image)
        : QQuickImageProvider(QQuickImageProvider::Image)
        , m_image(image)
    {
    }

    QImage requestImage(const QString &, QSize *size, const QSize &) override
    {
        if (size) {
            *size = m_image.size();
        }
        return m_image;
    }

private:
    const QImage &m_image;
};

QImage renderStyle(const SubtitleStyle &style, const QSize &resolution, QString text)
{
    text.replace(QStringLiteral("\r\n"), QStringLiteral("\\N"));
    text.replace(QLatin1Char('\n'), QStringLiteral("\\N"));
    text.replace(QLatin1Char('\r'), QStringLiteral("\\N"));
    const QByteArray script = QStringLiteral("[Script Info]\nScriptType: v4.00+\n"
        "PlayResX: %1\nPlayResY: %2\nLayoutResX: %1\nLayoutResY: %2\nWrapStyle: 0\nScaledBorderAndShadow: yes\nYCbCr Matrix: None\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "%3\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,00:00:00.00,00:00:01.00,Default,,0,0,0,,%4\n")
        .arg(resolution.width()).arg(resolution.height()).arg(style.toString(QStringLiteral("Default")), text).toUtf8();
    QTemporaryFile file(QDir::temp().filePath(QStringLiteral("wunjo-style-XXXXXX.ass")));
    if (!file.open() || file.write(script) != script.size() || !file.flush()) {
        return {};
    }
    file.close();

    QSize imageSize = resolution.scaled(960, 540, Qt::KeepAspectRatio);
    // The preview producer and libass operate on the same square-pixel frame.
    imageSize.setWidth(qMax(2, (imageSize.width() + 1) & ~1));
    imageSize.setHeight(qMax(2, (imageSize.height() + 1) & ~1));
    Mlt::Profile profile;
    profile.set_width(imageSize.width());
    profile.set_height(imageSize.height());
    profile.set_sample_aspect(1, 1);
    profile.set_display_aspect(imageSize.width(), imageSize.height());
    Mlt::Producer producer(profile, "color", "#262a2e");
    Mlt::Filter filter(profile, "avfilter.subtitles");
    if (!producer.is_valid() || !filter.is_valid()) {
        return {};
    }
    producer.set("audio_index", -1);
    filter.set("av.filename", file.fileName().toUtf8().constData());
    filter.set("av.alpha", 1);
    if (producer.attach(filter) != 0) {
        return {};
    }
    std::unique_ptr<Mlt::Frame> frame(producer.get_frame());
    return KThumb::getFrame(frame.get(), imageSize.width(), imageSize.height());
}
} // namespace

SubtitleStyleEdit::SubtitleStyleEdit(const SubtitleStyle &style, const QString &name, const SubtitleModel &model, bool global)
    : m_style(style)
    , m_name(name)
    , m_providerId(QStringLiteral("subtitle-style-%1").arg(QUuid::createUuid().toString(QUuid::WithoutBraces)))
    , m_fixedName(!global && name == QLatin1String("Default"))
{
    for (const auto &[existingName, existingStyle] : model.getAllSubtitleStyles(global)) {
        m_existingNames.insert(existingName);
    }
    const auto &info = model.scriptInfo();
    const QSize frameSize = pCore->getCurrentFrameDisplaySize();
    const auto dimension = [&info](const QString &key, int fallback) {
        const auto it = info.find(key);
        const int size = it == info.end() ? 0 : it->second.toInt();
        return size > 0 ? size : qMax(1, fallback);
    };
    m_resolution = {dimension(QStringLiteral("PlayResX"), frameSize.width()), dimension(QStringLiteral("PlayResY"), frameSize.height())};
}

const SubtitleStyle SubtitleStyleEdit::getStyle(QWidget *parent, const SubtitleStyle &style, QString &styleName, std::shared_ptr<const SubtitleModel> model,
                                                bool global, bool *ok, QWindow *transientParent)
{
    SubtitleStyleEdit editor(style, styleName, *model, global);
    auto *owner = transientParent ? transientParent : parent ? parent->window()->windowHandle() : nullptr;
    editor.exec(owner);
    if (ok) {
        *ok = editor.m_accepted;
    }
    if (editor.m_accepted) {
        styleName = editor.m_name;
    }
    return editor.m_style;
}

void SubtitleStyleEdit::exec(QWindow *owner)
{
    auto *engine = Core::sharedQmlEngine();
    engine->addImageProvider(m_providerId, new StylePreviewProvider(m_preview));
    const auto removeProvider = qScopeGuard([engine, this] { engine->removeImageProvider(m_providerId); });
    QQmlComponent component(engine);
    component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("SubtitleStyleDialog"));
    const std::unique_ptr<QObject> object(component.createWithInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}}));
    auto *window = qobject_cast<QQuickWindow *>(object.get());
    if (!window) {
        qWarning().noquote() << component.errorString();
        return;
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
}

QVariantMap SubtitleStyleEdit::settings() const
{
    return {{QStringLiteral("name"), m_name}, {QStringLiteral("font"), m_style.fontName()}, {QStringLiteral("size"), m_style.fontSize()},
            {QStringLiteral("bold"), m_style.bold()}, {QStringLiteral("italic"), m_style.italic()}, {QStringLiteral("underline"), m_style.underline()},
            {QStringLiteral("strikeout"), m_style.strikeOut()}, {QStringLiteral("primary"), m_style.primaryColour()},
            {QStringLiteral("secondary"), m_style.secondaryColour()}, {QStringLiteral("outlineColor"), m_style.outlineColour()},
            {QStringLiteral("shadowColor"), m_style.backColour()}, {QStringLiteral("border"), m_style.borderStyle()},
            {QStringLiteral("alignment"), m_style.alignment()}, {QStringLiteral("outline"), m_style.outline()}, {QStringLiteral("shadow"), m_style.shadow()},
            {QStringLiteral("rotation"), m_style.angle()}, {QStringLiteral("spacing"), m_style.spacing()}, {QStringLiteral("left"), m_style.marginL()},
            {QStringLiteral("right"), m_style.marginR()}, {QStringLiteral("vertical"), m_style.marginV()}, {QStringLiteral("scaleX"), m_style.scaleX()},
            {QStringLiteral("scaleY"), m_style.scaleY()}};
}

SubtitleStyle SubtitleStyleEdit::readStyle(const QVariantMap &settings) const
{
    return SubtitleStyle(settings.value(QStringLiteral("font")).toString(), settings.value(QStringLiteral("size")).toDouble(),
                         settings.value(QStringLiteral("primary")).value<QColor>(), settings.value(QStringLiteral("secondary")).value<QColor>(),
                         settings.value(QStringLiteral("outlineColor")).value<QColor>(), settings.value(QStringLiteral("shadowColor")).value<QColor>(),
                         settings.value(QStringLiteral("bold")).toBool(), settings.value(QStringLiteral("italic")).toBool(),
                         settings.value(QStringLiteral("underline")).toBool(), settings.value(QStringLiteral("strikeout")).toBool(),
                         settings.value(QStringLiteral("scaleX")).toDouble(), settings.value(QStringLiteral("scaleY")).toDouble(),
                         settings.value(QStringLiteral("spacing")).toDouble(), settings.value(QStringLiteral("rotation")).toDouble(),
                         settings.value(QStringLiteral("border")).toInt(), settings.value(QStringLiteral("outline")).toDouble(),
                         settings.value(QStringLiteral("shadow")).toDouble(), settings.value(QStringLiteral("alignment")).toInt(),
                         settings.value(QStringLiteral("left")).toInt(), settings.value(QStringLiteral("right")).toInt(),
                         settings.value(QStringLiteral("vertical")).toInt(), m_style.encoding());
}

bool SubtitleStyleEdit::fixedName() const
{
    return m_fixedName;
}

QUrl SubtitleStyleEdit::previewSource() const
{
    return m_preview.isNull() ? QUrl() : QUrl(QStringLiteral("image://%1/%2").arg(m_providerId).arg(m_revision));
}

void SubtitleStyleEdit::renderPreview(const QVariantMap &settings, const QString &text)
{
    m_preview = renderStyle(readStyle(settings), m_resolution, text);
    ++m_revision;
    Q_EMIT previewChanged();
}

QString SubtitleStyleEdit::save(const QVariantMap &settings)
{
    const QString name = m_fixedName ? m_name : settings.value(QStringLiteral("name")).toString();
    if (name.trimmed().isEmpty()) {
        return i18n("Style name cannot be empty.");
    }
    if (name.contains(QLatin1Char(','))) {
        return i18n("Style name cannot contain ','.");
    }
    if (name != m_name && m_existingNames.contains(name)) {
        return i18n("Style name already exists.");
    }
    const QString font = settings.value(QStringLiteral("font")).toString();
    if (font.trimmed().isEmpty() || font.contains(QLatin1Char(','))) {
        return i18n("Select a valid font family.");
    }
    m_style = readStyle(settings);
    m_name = name;
    m_accepted = true;
    return {};
}
