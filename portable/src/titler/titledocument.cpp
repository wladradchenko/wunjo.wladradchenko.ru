/*
    SPDX-FileCopyrightText: 2008 Marco Gittler <g.marco@freenet.de>
    SPDX-FileCopyrightText: Rafał Lalik
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#include "titledocument.h"
#include "xml/xml.hpp"
#include <QBuffer>
#include <QColor>
#include <QCryptographicHash>
#include <QDir>
#include <QFontMetricsF>
#include <QImageReader>
#include <QUrl>

namespace {
const QMap<QString, QString> types{{"text", "QGraphicsTextItem"},
                                   {"rect", "QGraphicsRectItem"},
                                   {"ellipse", "QGraphicsEllipseItem"},
                                   {"image", "QGraphicsPixmapItem"},
                                   {"svg", "QGraphicsSvgItem"}};

QString rgba(const QVariant &value)
{
    const QColor c(value.toString());
    return QString("%1,%2,%3,%4").arg(c.red()).arg(c.green()).arg(c.blue()).arg(c.alpha());
}

QString color(const QString &value, QString fallback = "#ff000000")
{
    const auto parts = value.split(',');
    if (parts.size() < 3) return fallback;
    return QColor(parts[0].toInt(), parts[1].toInt(), parts[2].toInt(), parts.value(3, "255").toInt()).name(QColor::HexArgb);
}

QString coordinates(QRectF r)
{
    return QString("%1,%2,%3,%4").arg(r.x()).arg(r.y()).arg(r.width()).arg(r.height());
}

QRectF rectangle(const QString &value, QRectF fallback = {})
{
    const auto parts = value.split(',');
    QRectF r(parts.value(0).toDouble(), parts.value(1).toDouble(), parts.value(2).toDouble(), parts.value(3).toDouble());
    return r.isValid() ? r : fallback;
}

void measure(QVariantMap &item)
{
    QFont font(item["family"].toString());
    font.setPixelSize(qMax(1, item["size"].toInt()));
    font.setWeight(QFont::Weight(item["weight"].toInt()));
    font.setItalic(item["italic"].toBool());
    font.setLetterSpacing(QFont::AbsoluteSpacing, item["letter"].toDouble());
    const QFontMetricsF metrics(font);
    const auto lines = item["text"].toString().split('\n');
    double width = 1;
    for (const QString &line : lines) {
        double advance = 0;
        const auto spans = line.split('\t');
        const double tab = std::max(1., item["tab"].toDouble());
        for (int i = 0; i < spans.size(); ++i) {
            if (i) advance = (std::floor(advance / tab) + 1) * tab;
            advance += metrics.horizontalAdvance(spans.at(i));
        }
        width = qMax(width, advance);
    }
    const int align = item["align"].toInt();
    const double anchor = align & Qt::AlignRight ? 1. : align & Qt::AlignHCenter ? .5 : 0.;
    if (item.contains("w")) item["x"] = item["x"].toDouble() + anchor * (item["w"].toDouble() - width);
    item["w"] = width;
    item["h"] = qMax(1., metrics.height() + (lines.size() - 1) * (metrics.lineSpacing() + item["line"].toDouble()));
}

void readImage(QVariantMap &item, const QString &path, const QString &encoded)
{
    QBuffer data;
    QImageReader reader;
    if (encoded.isEmpty()) {
        reader.setFileName(path);
    } else {
        data.setData(QByteArray::fromBase64(encoded.toLatin1()));
        data.open(QIODevice::ReadOnly);
        reader.setDevice(&data);
        item["base64"] = encoded;
    }
    const QSize size = reader.size();
    item["url"] = path;
    item["missing"] = !size.isValid();
    item["w"] = size.isValid() ? size.width() : 200;
    item["h"] = size.isValid() ? size.height() : 120;
}

const QStringList shadowKeys{"shadow", "shadowColor", "blur", "dx", "dy"};
const QStringList writerKeys{"writer", "step", "mode", "sigma", "seed"};
void readEffect(QVariantMap &item, const QStringList &keys, const QString &value)
{
    const auto fields = value.split(';');
    for (int i = 0; i < keys.size() && i < fields.size(); ++i) {
        if (!fields[i].isEmpty()) item[keys[i]] = keys[i] == "shadowColor" ? QVariant(fields[i]) : QVariant(fields[i].toInt());
    }
}

QString effect(const QVariantMap &item, const QStringList &keys)
{
    QStringList values;
    for (const auto &key : keys)
        values << (key == "shadowColor" ? item.value(key).toString() : QString::number(item.value(key).toInt()));
    return values.join(';');
}

void readText(QVariantMap &item, const QDomElement &c)
{
    item["text"] = c.text();
    item["family"] = c.attribute("font");
    const int pixels = c.attribute("font-pixel-size").toInt();
    item["size"] = pixels > 0 ? pixels : qRound(c.attribute("font-size", "48").toDouble() * 96 / 72);
    const int weight = c.attribute("font-weight", c.attribute("font-bold").toInt() ? "700" : "400").toInt();
    item["weight"] = weight >= 100 ? weight : weight >= 87 ? 900 : weight >= 75 ? 700 : weight >= 63 ? 600 : weight < 50 ? 300 : 400;
    item["italic"] = c.attribute("font-italic").toInt() != 0;
    item["underline"] = c.attribute("font-underline").toInt() != 0;
    item["letter"] = c.attribute("letter-spacing").toDouble();
    item["line"] = c.attribute("line-spacing").toInt();
    item["tab"] = c.attribute("tab-width", "80").toInt();
    item["fill"] = color(c.attribute("font-color"), "#ffffffff");
    item["border"] = color(c.attribute("font-outline-color"));
    item["outline"] = c.attribute("font-outline").toDouble();
    item["align"] = c.attribute("alignment", "1").toInt();
    item["reverseX"] = c.attribute("wunjo-axis-x-inverted").toInt();
    item["reverseY"] = c.attribute("wunjo-axis-y-inverted").toInt();
    readEffect(item, shadowKeys, c.attribute("shadow"));
    readEffect(item, writerKeys, c.attribute("typewriter"));
    measure(item);
    if (c.attribute("box-width").toDouble() > 0) item["w"] = c.attribute("box-width").toDouble();
    if (c.attribute("box-height").toDouble() > 0) item["h"] = c.attribute("box-height").toDouble();
}

void writeText(QDomElement c, const QVariantMap &v, bool preview)
{
    c.setAttribute("font", v["family"].toString());
    c.setAttribute("font-weight", v["weight"].toInt());
    c.setAttribute("font-pixel-size", v["size"].toInt());
    c.setAttribute("font-italic", int(v["italic"].toBool()));
    c.setAttribute("font-underline", int(v["underline"].toBool()));
    c.setAttribute("alignment", v["align"].toInt());
    c.setAttribute("letter-spacing", v["letter"].toDouble());
    c.setAttribute("line-spacing", v["line"].toInt());
    c.setAttribute("tab-width", v["tab"].toInt());
    c.setAttribute("font-color", rgba(v["fill"]));
    c.setAttribute("font-outline", v["outline"].toDouble());
    c.setAttribute("font-outline-color", rgba(v["border"]));
    c.setAttribute("box-width", v["w"].toDouble());
    c.setAttribute("box-height", v["h"].toDouble());
    c.setAttribute("wunjo-axis-x-inverted", int(v["reverseX"].toBool()));
    c.setAttribute("wunjo-axis-y-inverted", int(v["reverseY"].toBool()));
    c.setAttribute("shadow", effect(v, shadowKeys));
    c.setAttribute("typewriter", preview ? QString("0;1;0;0;0") : effect(v, writerKeys));
    while (!c.firstChild().isNull())
        c.removeChild(c.firstChild());
    c.appendChild(c.ownerDocument().createTextNode(v["text"].toString()));
}

QDomElement child(QDomElement parent, const QString &name)
{
    auto element = parent.firstChildElement(name);
    if (element.isNull()) element = parent.appendChild(parent.ownerDocument().createElement(name)).toElement();
    return element;
}
} // namespace

TitleDocument::TitleDocument(QSize dimensions, int frames)
    : size(dimensions)
    , duration(frames)
    , background("#00000000")
    , start(QPointF(), size)
    , end(start)
{
}

QVariantMap TitleDocument::create(const QString &type, QRectF rect, const QString &content, const QVariantMap &defaults) const
{
    QVariantMap item{{"type", type},   {"x", rect.x()}, {"y", rect.y()},       {"zoom", 100},           {"rx", 0},
                     {"ry", 0},        {"rz", 0},       {"fill", "#ffffffff"}, {"border", "#ff000000"}, {"outline", 0},
                     {"gradient", ""}, {"radius", 0},   {"reverseX", false},   {"reverseY", false},     {"missing", false}};
    item["linked"] = type == "image" || type == "svg" || type == "text";
    item["stretch"] = 1.;
    item["z"] = items.isEmpty() ? 0. : items.constLast().value("z").toDouble() + 1.;
    if (type == "text") {
        item.insert(QVariantMap{{"family", QFont().family()},
                                {"size", 64},
                                {"weight", 400},
                                {"italic", false},
                                {"underline", false},
                                {"align", 1},
                                {"letter", 0},
                                {"line", 0},
                                {"tab", 80},
                                {"text", content}});
        readEffect(item, shadowKeys, "0;#ff000000;3;3;3");
        readEffect(item, writerKeys, "0;2;1;0;0");
        item.insert(defaults);
        measure(item);
    } else if (type == "image" || type == "svg") {
        readImage(item, content, defaults.value("base64").toString());
    } else {
        item.insert(defaults);
        item["w"] = qMax(1., rect.width());
        item["h"] = qMax(1., rect.height());
    }
    return item;
}

void TitleDocument::edit(QVariantMap &item, const QVariantMap &changes)
{
    item.insert(changes);
    static const QSet<QString> metrics{"text", "size", "family", "weight", "italic", "letter", "line", "tab"};
    bool resize = false;
    for (auto it = changes.cbegin(); it != changes.cend(); ++it) {
        if (it.key() == "zoom" || it.key() == "stretch" || it.key() == "rx" || it.key() == "ry" || it.key() == "rz") item.remove("matrix");
        resize |= metrics.contains(it.key());
    }
    if (resize && item["type"] == "text") measure(item);
}

QTransform TitleDocument::transform(const QVariantMap &v)
{
    if (v.contains("matrix")) return v["matrix"].value<QTransform>();
    double scale = v["zoom"].toDouble() / 100.;
    QTransform matrix;
    matrix.scale(scale, scale * v.value("stretch", 1.).toDouble());
    matrix.rotate(v["rx"].toDouble(), Qt::XAxis);
    matrix.rotate(v["ry"].toDouble(), Qt::YAxis);
    matrix.rotate(v["rz"].toDouble());
    return matrix;
}

QRectF TitleDocument::bounds(const QVariantMap &v)
{
    return transform(v).mapRect(QRectF(0, 0, v["w"].toDouble(), v["h"].toDouble())).translated(v["x"].toDouble(), v["y"].toDouble());
}

bool TitleDocument::contains(const QVariantMap &v, const QPointF &point)
{
    bool ok;
    const auto inverse = transform(v).inverted(&ok);
    const QPointF p = inverse.map(point - QPointF(v["x"].toDouble(), v["y"].toDouble()));
    QRectF rect(0, 0, v["w"].toDouble(), v["h"].toDouble());
    if (!ok || !rect.contains(p)) return false;
    if (v["type"] != "ellipse") return true;
    return std::hypot(2 * p.x() / rect.width() - 1, 2 * p.y() / rect.height() - 1) <= 1;
}

bool TitleDocument::load(const QDomDocument &source, const QString &directory)
{
    const auto root = source.documentElement();
    if (root.tagName() != "kdenlivetitle") return false;
    m_original = source;
    const QSize dimensions(root.attribute("width").toInt(), root.attribute("height").toInt());
    if (!dimensions.isEmpty()) size = dimensions;
    const int frames = root.attribute("duration", root.attribute("out")).toInt();
    if (frames > 0) duration = frames;
    background = color(root.firstChildElement("background").attribute("color"), "#00000000");
    start = rectangle(root.firstChildElement("startviewport").attribute("rect"), QRectF(QPointF(), size));
    end = rectangle(root.firstChildElement("endviewport").attribute("rect"), QRectF(QPointF(), size));
    items.clear();
    for (auto e = root.firstChildElement("item"); !e.isNull(); e = e.nextSiblingElement("item")) {
        const auto type = types.key(e.attribute("type"));
        if (type.isEmpty()) continue;
        const auto c = e.firstChildElement("content");
        const auto pos = e.firstChildElement("position");
        const auto tr = pos.firstChildElement("transform");
        const auto matrix = tr.text().split(',');
        const auto rotation = tr.attribute("rotation").split(',');
        QString path = c.attribute("url");
        if (QUrl(path).isLocalFile()) path = QUrl(path).toLocalFile();
        if (!path.isEmpty() && QDir::isRelativePath(path)) path = QDir(directory).absoluteFilePath(path);
        auto v = create(type, rectangle(c.attribute("rect")), path, {{"base64", c.attribute("base64")}});
        v["source"] = QVariant::fromValue(e);
        v["z"] = e.attribute("z-index").toDouble();
        if (type == "text")
            readText(v, c);
        else if (type == "rect" || type == "ellipse") {
            v["fill"] = color(c.attribute("brushcolor"));
            v["border"] = color(c.attribute("pencolor"));
            v["outline"] = c.attribute("penwidth").toInt();
            v["radius"] = c.attribute("cornerRadius").toDouble();
        }
        v["gradient"] = c.attribute("gradient");
        v["x"] = pos.attribute("x").toDouble();
        v["y"] = pos.attribute("y").toDouble();
        v["rx"] = rotation.value(0).toDouble();
        v["ry"] = rotation.value(1).toDouble();
        v["rz"] = rotation.value(2).toDouble();
        v["zoom"] = tr.attribute("zoom", "100").toDouble();
        if (matrix.size() == 9) {
            QTransform m(matrix[0].toDouble(), matrix[1].toDouble(), matrix[2].toDouble(), matrix[3].toDouble(), matrix[4].toDouble(), matrix[5].toDouble(),
                         matrix[6].toDouble(), matrix[7].toDouble(), matrix[8].toDouble());
            v["matrix"] = m;
            // Earlier titles store independent X and Y scales in the rotation matrix.
            // Remove the known rotation before reading those scales.
            auto rotationOnly = v;
            rotationOnly.remove("matrix");
            rotationOnly["zoom"] = 100;
            bool invertible;
            const auto inverse = transform(rotationOnly).inverted(&invertible);
            if (invertible) {
                const auto scales = inverse * m;
                const double sx = std::hypot(scales.m11(), scales.m12());
                const double sy = std::hypot(scales.m21(), scales.m22());
                if (sx > 0 && sy > 0) {
                    if (!tr.hasAttribute("zoom") || type == "image" || type == "svg") v["zoom"] = 100 * sx;
                    if (type == "image" || type == "svg") {
                        v["stretch"] = sy / sx;
                        v["linked"] = qAbs(sx - sy) < 0.00001;
                    }
                }
            }
        }
        items.append(v);
    }
    std::stable_sort(items.begin(), items.end(), [](const auto &a, const auto &b) { return a["z"].toDouble() < b["z"].toDouble(); });
    return true;
}

QDomDocument TitleDocument::xml(bool embed, bool preview) const
{
    auto doc = m_original.cloneNode(true).toDocument();
    auto root = doc.documentElement();
    if (root.isNull()) root = doc.appendChild(doc.createElement("kdenlivetitle")).toElement();
    root.setAttribute("width", size.width());
    root.setAttribute("height", size.height());
    root.setAttribute("duration", duration);
    root.setAttribute("out", duration - 1);
    root.setAttribute("LC_NUMERIC", "C");
    for (auto e = root.firstChildElement("item"); !e.isNull();) {
        const auto next = e.nextSiblingElement("item");
        if (types.values().contains(e.attribute("type"))) root.removeChild(e);
        e = next;
    }
    for (auto it = items.crbegin(); it != items.crend(); ++it) {
        const auto &v = *it;
        const QString type = v["type"].toString();
        const auto source = v["source"].value<QDomElement>();
        auto e = source.isNull() ? doc.createElement("item") : doc.importNode(source, true).toElement();
        e.setAttribute("type", types.value(type));
        e.setAttribute("z-index", v.value("z").toDouble());
        auto pos = child(e, "position");
        pos.setAttribute("x", v["x"].toDouble());
        pos.setAttribute("y", v["y"].toDouble());
        auto tr = child(pos, "transform");
        tr.setAttribute("zoom", v["zoom"].toDouble());
        tr.setAttribute("rotation", QString("%1,%2,%3").arg(v["rx"].toDouble()).arg(v["ry"].toDouble()).arg(v["rz"].toDouble()));
        const auto m = transform(v);
        QStringList values;
        for (double value : {m.m11(), m.m12(), m.m13(), m.m21(), m.m22(), m.m23(), m.m31(), m.m32(), m.m33()})
            values << QString::number(value, 'g', 15);
        while (!tr.firstChild().isNull())
            tr.removeChild(tr.firstChild());
        tr.appendChild(doc.createTextNode(values.join(',')));
        auto c = child(e, "content");
        if (v["gradient"].toString().isEmpty())
            c.removeAttribute("gradient");
        else
            c.setAttribute("gradient", v["gradient"].toString());
        if (type == "text") {
            writeText(c, v, preview);
            // A placeholder needs space for replacement text up to the frame edge.
            if (!preview && v["text"] == "%s") {
                const int align = v["align"].toInt();
                const double x = v["x"].toDouble();
                const double center = x + v["w"].toDouble() / 2;
                const double half = qMin(center, size.width() - center);
                const double left = align == 2 ? 0 : align == 4 ? center - half : x;
                const double width = align == 2 ? x + v["w"].toDouble() : align == 4 ? 2 * half : size.width() - x;
                if (width > 0) {
                    pos.setAttribute("x", left);
                    c.setAttribute("box-width", width);
                }
            }
        } else if (type == "rect" || type == "ellipse") {
            c.setAttribute("rect", coordinates({0, 0, v["w"].toDouble(), v["h"].toDouble()}));
            c.setAttribute("brushcolor", rgba(v["fill"]));
            c.setAttribute("pencolor", rgba(v["border"]));
            c.setAttribute("penwidth", v["outline"].toInt());
            if (type == "rect") c.setAttribute("cornerRadius", v["radius"].toDouble());
        } else {
            const QString path = v["url"].toString();
            c.setAttribute("url", path);
            if (embed && !v.contains("base64")) {
                QFile file(path);
                if (!file.open(QIODevice::ReadOnly)) return {};
                const auto bytes = file.readAll();
                if (bytes.isEmpty() || file.error() != QFileDevice::NoError) return {};
                c.setAttribute("base64", QString::fromLatin1(bytes.toBase64()));
            }
        }
        root.appendChild(e);
    }
    const QRectF full(QPointF(), size);
    child(root, "background").setAttribute("color", rgba(background));
    child(root, "startviewport").setAttribute("rect", coordinates(preview ? full : start));
    child(root, "endviewport").setAttribute("rect", coordinates(preview ? full : end));
    return doc;
}

QString TitleDocument::extractBase64Image(const QString &titlePath, const QString &data)
{
    QDir dir(titlePath);
    dir.mkpath(titlePath);
    const QString filename = dir.absoluteFilePath(QString(QCryptographicHash::hash(data.toLatin1(), QCryptographicHash::Md5).toHex().append(".titlepart")));
    QFile f(filename);
    if (f.open(QIODevice::WriteOnly)) {
        f.write(QByteArray::fromBase64(data.toLatin1()));
        f.close();
        return filename;
    }
    return QString();
}

QStringList TitleDocument::extractImageList(const QString &xml, const QString &root)
{
    QStringList result;
    if (xml.isEmpty()) {
        return result;
    }
    QDomDocument doc;
    doc.setContent(xml);
    QDomNodeList images = doc.elementsByTagName(QStringLiteral("content"));
    for (int i = 0; i < images.count(); ++i) {
        QDomElement image = images.at(i).toElement();
        if (image.hasAttribute(QStringLiteral("url"))) {
            QString filePath = image.attribute(QStringLiteral("url"));
            if (!QFileInfo(filePath).isAbsolute()) {
                // Ensure we return absolute paths
                filePath.prepend(root);
            }
            result.append(filePath);
        }
    }
    return result;
}

// static
QPair<QStringList, QStringList> TitleDocument::extractAndFixImageAndFontsList(QDomElement &e, const QString &root)
{
    QString xml = Xml::getXmlProperty(e, QStringLiteral("xmldata"));
    if (xml.isEmpty()) {
        return {};
    }
    QStringList fontsList = extractFontList(xml);
    QStringList imageList;
    QDomDocument doc;
    doc.setContent(xml);
    bool updated = false;
    bool byPassFontWeightCheck = false;
    QDomNodeList images = doc.elementsByTagName(QStringLiteral("content"));
    for (int i = 0; i < images.count(); ++i) {
        QDomElement element = images.at(i).toElement();
        if (!byPassFontWeightCheck && element.hasAttribute(QStringLiteral("font-weight"))) {
            // QFont's weight property changed between Qt5 (0-100) and Qt6 (0-1000), convert if necessary
            int fontWeight = element.attribute(QStringLiteral("font-weight")).toInt();

            if (fontWeight < 100) {
                // Conversion necessary
                switch (fontWeight) {
                case 25:
                    fontWeight = QFont::Light;
                    break;
                case 63:
                    fontWeight = QFont::DemiBold;
                    break;
                case 75:
                    fontWeight = QFont::Bold;
                    break;
                case 87:
                    fontWeight = QFont::Black;
                    break;
                default:
                    fontWeight = QFont::Normal;
                    break;
                }
                element.setAttribute(QStringLiteral("font-weight"), fontWeight);
                updated = true;
            } else {
                byPassFontWeightCheck = true;
            }

        } else if (element.hasAttribute(QStringLiteral("url"))) {
            QString filePath = element.attribute(QStringLiteral("url"));
            if (!QFileInfo(filePath).isAbsolute()) {
                // Ensure Title images have absolute paths, since it does not handle relative paths internally
                filePath.prepend(root);
                element.setAttribute(QStringLiteral("url"), filePath);
                updated = true;
            }
            imageList.append(filePath);
        }
    }
    if (updated) {
        Xml::setXmlProperty(e, QStringLiteral("xmldata"), doc.toString());
    }
    return {imageList, fontsList};
}

// static
QStringList TitleDocument::extractFontList(const QString &xml)
{
    QStringList result;
    if (xml.isEmpty()) {
        return result;
    }
    QDomDocument doc;
    doc.setContent(xml);
    QDomNodeList elements = doc.elementsByTagName(QStringLiteral("content"));
    for (int i = 0; i < elements.count(); ++i) {
        QDomElement element = elements.at(i).toElement();
        if (element.hasAttribute(QStringLiteral("font"))) {
            result.append(element.attribute(QStringLiteral("font")));
        }
    }
    return result;
}
// static
