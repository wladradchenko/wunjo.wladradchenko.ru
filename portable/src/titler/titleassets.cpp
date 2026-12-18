// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "titleassets.h"
#include "textclip.h"
#include <QFontInfo>
#include "core.h"
#include "doc/kthumb.h"
#include "wunjosettings.h"
#include <KConfigGroup>
#include <KLocalizedString>
#include <KSharedConfig>
#include <QDir>
#include <QFontDatabase>
#include <QQuickImageProvider>
#include <QStandardPaths>
#include <mlt++/Mlt.h>

namespace {
class TitleImages final : public QQuickImageProvider
{
public:
    explicit TitleImages(const QHash<QString, QImage> &images)
        : QQuickImageProvider(Image)
        , m_images(images)
    {
    }
    QImage requestImage(const QString &id, QSize *size, const QSize &) override
    {
        const auto image = m_images.value(id.section('?', 0, 0));
        if (size) *size = image.size();
        return image;
    }

private:
    const QHash<QString, QImage> &m_images;
};

KConfigGroup config(const char *name = "TitleWidget")
{
    return KConfigGroup(KSharedConfig::openConfig(), name);
}
} // namespace

TitleAssets::TitleAssets(QString directory)
    : folder(std::move(directory))
    , m_provider("title" + QUuid::createUuid().toString(QUuid::Id128))
{
    Core::sharedQmlEngine()->addImageProvider(m_provider, new TitleImages(m_images));
    const auto bytes = config("TitlePatterns").readEntry("patterns", QByteArray());
    QDataStream in(bytes);
    while (!in.atEnd() && in.status() == QDataStream::Ok) {
        QString pattern;
        in >> pattern;
        if (!pattern.isEmpty()) patterns.append(pattern);
    }
}

TitleAssets::~TitleAssets()
{
    Core::sharedQmlEngine()->removeImageProvider(m_provider);
}

QString TitleAssets::localPath(const QString &input)
{
    return input.startsWith("file:") ? QUrl(input).toLocalFile() : input;
}

QString TitleAssets::templateKey(const QString &saved)
{
    // The Widgets dialog saved the file name, including the extension.
    const QFileInfo file(saved);
    if (file.fileName() == saved && file.suffix() == QLatin1String("kdenlivetitle")) return file.completeBaseName();
    return saved;
}

QVariantList TitleAssets::templates() const
{
    auto paths = QStandardPaths::locateAll(QStandardPaths::AppLocalDataLocation, "titles", QStandardPaths::LocateDirectory);
    paths.prepend(folder);
    paths.removeDuplicates();
    QVariantList list;
    for (const auto &path : paths) {
        const auto files = QDir(path).entryInfoList({"*.kdenlivetitle"}, QDir::Files, QDir::Name);
        for (const auto &file : files)
            list.append(QVariantMap{{"name", file.completeBaseName()}, {"path", file.absoluteFilePath()}});
    }
    return list;
}

QVariantList TitleAssets::gradients() const
{
    QVariantList list;
    const auto entries = config("TitleGradients").entryMap();
    for (auto it = entries.cbegin(); it != entries.cend(); ++it)
        list.append(QVariantMap{{"name", it.key()}, {"data", it.value()}});
    if (list.isEmpty()) list.append(QVariantMap{{"name", i18n("Default")}, {"data", "#ffffffff;#ff000000;0;100;90"}});
    return list;
}

void TitleAssets::saveGradients(const QVariantList &list)
{
    auto group = config("TitleGradients");
    group.deleteGroup();
    for (const auto &entry : list) {
        const auto v = entry.toMap();
        group.writeEntry(v["name"].toString(), v["data"].toString());
    }
}

QVariantMap TitleAssets::defaults() const
{
    const auto g = config();
    const QFont fallback = QFontDatabase::systemFont(QFontDatabase::GeneralFont);
    const QFont saved = g.readEntry("font_family", fallback);
    const QString family = QFontDatabase::families().contains(saved.family()) ? saved.family() : QFontInfo(fallback).family();
    const auto readColor = [&g](const char *key, QColor fallback) { return g.readEntry(key, fallback).name(QColor::HexArgb); };
    auto background = g.readEntry("background_color", QColor(Qt::black));
    background.setAlpha(g.readEntry("background_alpha", 0));
    return {{"text", QVariantMap{{"family", family},
                                 {"size", g.readEntry("font_pixel_size", qMax(1, pCore->getCurrentFrameSize().height() / 20))},
                                 {"weight", g.readEntry("font_weight", 400)},
                                 {"align", WunjoSettings::titlerAlign() == 1   ? 4
                                           : WunjoSettings::titlerAlign() == 2 ? 2
                                                                               : 1},
                                 {"italic", g.readEntry("font_italic", false)},
                                 {"underline", g.readEntry("font_underlined", false)},
                                 {"fill", readColor("font_color", Qt::white)},
                                 {"border", readColor("font_outline_color", Qt::black)},
                                 {"outline", g.readEntry("font_outline", 0) / 10.}}},
            {"shape", QVariantMap{{"fill", readColor("rect_background_color", Qt::white)},
                                  {"border", readColor("rect_foreground_color", Qt::black)},
                                  {"outline", g.readEntry("rect_line_width", 0)}}},
            {"background", background.name(QColor::HexArgb)}};
}

QVariantMap TitleAssets::settings() const
{
    const auto g = config();
    return {{"grid", g.readEntry("use_grid", false)},
            {"gridSize", g.readEntry("gridSize", 20)},
            {"guideX", WunjoSettings::titlerVGuides()},
            {"guideY", WunjoSettings::titlerHGuides()},
            {"guideColor", WunjoSettings::titleGuideColor().name(QColor::HexArgb)},
            {"safe", g.readEntry("safe", false)},
            {"guides", WunjoSettings::titlerShowGuides()},
            {"live", WunjoSettings::titlerShowbg()},
            {"tiles", config("TitlePatterns").readEntry("columns", 2)},
            {"unicode", g.readEntry("unicode_number", QString("2013"))},
            {"backdrop", WunjoSettings::titlerbg()},
            {"fonts", QFontDatabase::families()},
            {"previous", templateKey(WunjoSettings::selected_template())},
            {"directory", QUrl::fromLocalFile(folder + "/")}};
}

void TitleAssets::saveSettings(const QVariantMap &options, const QVariantMap &style) const
{
    auto g = config();
    const auto text = style["text"].toMap();
    const auto shape = style["shape"].toMap();
    g.writeEntry("font_family", QFont(text["family"].toString()));
    g.writeEntry("font_pixel_size", text["size"].toInt());
    g.writeEntry("font_weight", text["weight"].toInt());
    g.writeEntry("font_italic", text["italic"].toBool());
    g.writeEntry("font_underlined", text["underline"].toBool());
    g.writeEntry("font_color", QColor(text["fill"].toString()));
    g.writeEntry("font_outline_color", QColor(text["border"].toString()));
    g.writeEntry("font_outline", qRound(text["outline"].toDouble() * 10));
    g.writeEntry("rect_background_color", QColor(shape["fill"].toString()));
    g.writeEntry("rect_foreground_color", QColor(shape["border"].toString()));
    g.writeEntry("rect_line_width", shape["outline"].toInt());
    const QColor bg(style["background"].toString());
    g.writeEntry("background_color", bg);
    g.writeEntry("background_alpha", bg.alpha());
    g.writeEntry("use_grid", options["grid"].toBool());
    g.writeEntry("unicode_number", options["unicode"].toString());
    g.writeEntry("gridSize", options["gridSize"].toInt());
    g.writeEntry("safe", options["safe"].toBool());
    config("TitlePatterns").writeEntry("columns", options["tiles"].toInt());
    WunjoSettings::setTitlerShowbg(options["live"].toBool());
    WunjoSettings::setTitlerShowGuides(options["guides"].toBool());
    WunjoSettings::setTitlerHGuides(options["guideY"].toInt());
    WunjoSettings::setTitlerVGuides(options["guideX"].toInt());
    WunjoSettings::setTitleGuideColor(QColor(options["guideColor"].toString()));
    WunjoSettings::setTitlerAlign(text["align"].toInt() == 4 ? 1 : text["align"].toInt() == 2 ? 2 : 0);
    WunjoSettings::setTitlerbg(options["backdrop"].toInt());
    QByteArray data;
    QDataStream out(&data, QIODevice::WriteOnly);
    for (const auto &pattern : patterns)
        out << pattern;
    config("TitlePatterns").writeEntry("patterns", data);
}

QUrl TitleAssets::picture(const QString &key, const QImage &image)
{
    if (image.isNull()) return {};
    m_images.insert(key, image);
    return QUrl(QString("image://%1/%2?v=%3").arg(m_provider, key).arg(++m_revision));
}

QUrl TitleAssets::render(const QString &xml, int width, const QString &key)
{
    Mlt::Producer producer(pCore->getProjectProfile(), "kdenlivetitle", "");
    if (!producer.is_valid()) return {};
    producer.set("xmldata", xml.toUtf8().constData());
    producer.set("force_reload", 1);
    const QSize size = pCore->getCurrentFrameSize();
    return picture(key, KThumb::getFrame(producer, 0, width, qRound(double(width) * size.height() / size.width())));
}

QUrl TitleAssets::textPreview(const QVariantMap &fields)
{
    Mlt::Producer producer(pCore->getProjectProfile(), "qtext", "");
    if (!producer.is_valid()) return {};
    for (const auto &key : TextClip::properties) {
        producer.set(key.toUtf8().constData(), fields.value(key).toString().toUtf8().constData());
    }
    return picture("sample", KThumb::getFrame(producer, 0, 0, 0));
}
