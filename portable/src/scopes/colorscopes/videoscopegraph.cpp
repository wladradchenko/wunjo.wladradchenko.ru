// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "videoscopegraph.h"
#include "histogramgenerator.h"
#include "rgbparadegenerator.h"
#include "utils/colortools.h"
#include "vectorscopegenerator.h"
#include "waveformgenerator.h"

#include <KSharedConfig>
#include <QElapsedTimer>
#include <QGuiApplication>
#include <QPainter>
#include <QQuickWindow>
#include <QStyleHints>
#include <QtConcurrentRun>

using namespace Qt::StringLiterals;

namespace {
using Vector = VectorscopeGenerator;
using Wave = WaveformGenerator;
using Parade = RGBParadeGenerator;
using Histogram = HistogramGenerator;

// Saved menu indices predate the generators' enum ordering.
constexpr Vector::PaintMode vectorModes[]{Vector::PaintMode_Green2, Vector::PaintMode_Green, Vector::PaintMode_Black,
                                          Vector::PaintMode_Chroma, Vector::PaintMode_YUV, Vector::PaintMode_Original};
constexpr Wave::PaintMode waveModes[]{Wave::PaintMode_Yellow, Wave::PaintMode_White, Wave::PaintMode_Green};

QVariant normalizedOption(VideoScopeGraph::Kind kind, const QString &key, const QVariant &value)
{
    if (key == "gain") {
        return qBound(.1, value.toDouble(), 5.);
    }
    if (key == "paintmode") {
        const int last = kind == VideoScopeGraph::Parade ? 1 : kind == VideoScopeGraph::Waveform ? 2 : 5;
        return qBound(0, value.toInt(), last);
    }
    if (key == "backgroundmode") {
        return qBound(0, value.toInt(), 3);
    }
    return value.toBool();
}

int components(const QVariantMap &options)
{
    return (options.value("yEnabled").toBool() ? Histogram::ComponentY : 0) | (options.value("sEnabled").toBool() ? Histogram::ComponentSum : 0)
        | (options.value("rEnabled").toBool() ? Histogram::ComponentR : 0) | (options.value("gEnabled").toBool() ? Histogram::ComponentG : 0)
        | (options.value("bEnabled").toBool() ? Histogram::ComponentB : 0);
}

QImage render(VideoScopeGraph::Kind kind, const QImage &frame, QSize area, qreal dpr, const QVariantMap &options, int stride, const QPalette &palette)
{
    const ITURec rec = options.value("rec601").toBool() ? ITURec::Rec_601 : ITURec::Rec_709;
    const int mode = options.value("paintmode").toInt();
    const bool axis = options.value("axis").toBool();
    switch (kind) {
    case VideoScopeGraph::Histogram:
        return Histogram().calculateHistogram(area, dpr, frame, components(options), rec, options.value("unscaled").toBool(),
                                              options.value("logScale").toBool(), stride, palette);
    case VideoScopeGraph::Parade:
        return Parade().calculateRGBParade(area, dpr, frame, Parade::PaintMode(mode), axis, options.value("gradref").toBool(), stride, palette);
    case VideoScopeGraph::Waveform:
        return Wave().calculateWaveform(area - QSize(Parade::distRight, 20), dpr, frame, waveModes[mode], true, rec, stride);
    case VideoScopeGraph::Vector:
        area = QSize(qMin(area.width(), area.height()), qMin(area.width(), area.height()));
        return Vector().calculateVectorscope(area * dpr, dpr, frame, options.value("gain").toFloat(), vectorModes[mode],
                                             options.value("colorspace_ypbpr").toBool() ? Vector::ColorSpace_YPbPr : Vector::ColorSpace_YUV, axis, stride);
    }
    return {};
}

QImage graticule(int side, qreal dpr, const QVariantMap &options)
{
    const QSize size(side, side);
    QImage image(size * dpr, QImage::Format_ARGB32_Premultiplied);
    image.setDevicePixelRatio(dpr);
    image.fill(Qt::transparent);
    QPainter p(&image);
    p.setRenderHint(QPainter::Antialiasing);
    const int background = options.value("backgroundmode").toInt();
    const bool pbpr = options.value("colorspace_ypbpr").toBool();
    ColorTools colors;
    const auto scale = float(1 / Vector::scaling);
    if (background == 0) {
        p.setBrush(QColor(25, 25, 23));
    } else {
        const QImage plane = background == 3 ? colors.yPbPrColorWheel(image.size(), 128, scale, true)
                                            : colors.yuvColorWheel(image.size(), background == 2 ? 255 : 128, scale, background == 2, true);
        p.drawImage(QRect(QPoint(), size), plane);
    }
    const QColor ink = background == 0 ? QColor(220, 223, 222) : QColor(24, 24, 24);
    p.setPen(QPen(QColor(144, 150, 148), 1.5));
    p.drawEllipse(QRectF(1, 1, side - 2, side - 2));
    p.setBrush(Qt::NoBrush);
    p.setPen(ink);
    QFont font = p.font();
    font.setPixelSize(qBound(9, side / 20, 12));
    p.setFont(font);
    Vector generator;
    auto point = [&](QPointF uv) { return generator.mapToCircle(size, uv); };
    auto label = [&](QPoint xy, const QString &text) {
        p.drawText(QRect(qBound(0, xy.x() - 10, side - 20), qBound(0, xy.y() - 8, side - 16), 20, 16), Qt::AlignCenter, text);
    };
    p.drawEllipse(point({}), 4, 4);
    if (options.value("axis").toBool()) {
        p.setPen(QPen(ink, 1, Qt::DotLine));
        p.drawLine(point({0, -.9}), point({0, .9}));
        p.drawLine(point({-.9, 0}), point({.9, 0}));
    }
    if (options.value("iqlines").toBool()) {
        auto line = [&](QPointF uv, const QString &text) {
            p.setPen(QPen(ink, 1, Qt::DashLine));
            p.drawLine(point(uv * .83), point(-uv));
            label(point(uv * .90), text);
        };
        line(pbpr ? QPointF(-.675, .737) : QPointF(-.544, .838), u"I"_s);
        line(pbpr ? QPointF(.908, .443) : QPointF(.838, .544), u"Q"_s);
    }
    struct Target {
        QString name;
        QPointF yuv;
        QPointF ypbpr;
        QPoint offset;
    };
    const Target targets[]{{u"R"_s, {-.147, .615}, {-.169, .5}, {-12, 7}}, {u"Yl"_s, {-.437, .100}, {-.5, .081}, {-13, -5}},
                           {u"G"_s, {-.289, -.515}, {-.331, -.419}, {-11, -6}}, {u"Cy"_s, {.147, -.615}, {.169, -.5}, {13, -6}},
                           {u"B"_s, {.437, -.100}, {.5, -.081}, {12, 5}}, {u"Mg"_s, {.289, .515}, {.331, .419}, {14, 6}}};
    QPolygon box;
    p.setPen(ink);
    for (const auto &target : targets) {
        const QPointF uv = (pbpr ? target.ypbpr : target.yuv) * Vector::scaling;
        box << point(uv * .75);
        p.drawEllipse(box.last(), 2, 2);
        p.drawEllipse(point(uv), 3, 3);
        label(point(uv) + target.offset, target.name);
    }
    if (options.value("75PBox").toBool()) {
        p.drawPolygon(box);
    }
    return image;
}
}

QString VideoScopeGraph::name() const
{
    static const QString names[]{u"Histogram"_s, u"RGB Parade"_s, u"Waveform"_s, u"Vectorscope"_s};
    return names[m_kind];
}

VideoScopeGraph::VideoScopeGraph(Kind kind, KConfig *config)
    : m_kind(kind)
    , m_group(config ? KConfigGroup(config, u"Scope_"_s + name()) : KConfigGroup(KSharedConfig::openConfig(), u"Scope_"_s + name()))
{
    m_options = {{"realtime", false}};
    if (kind == Histogram || kind == Waveform) {
        m_options.insert("rec601", false);
    }
    if (kind == Histogram) {
        m_options.insert({{"yEnabled", true}, {"sEnabled", false}, {"rEnabled", true}, {"gEnabled", true}, {"bEnabled", true}, {"logScale", false}});
    } else {
        m_options.insert("paintmode", 0);
    }
    if (kind == Parade) {
        m_options.insert({{"axis", false}, {"gradref", false}});
    } else if (kind == Vector) {
        m_options.insert({{"axis", false}, {"75PBox", false}, {"iqlines", false}, {"colorspace_ypbpr", false}, {"backgroundmode", 0}, {"gain", 1.}});
    }
    for (auto it = m_options.begin(); it != m_options.end(); ++it) {
        it.value() = normalizedOption(kind, it.key(), m_group.readEntry(it.key(), it.value()));
    }
    // This option is local to the open panel in the original histogram.
    if (kind == Histogram) {
        m_options.insert("unscaled", false);
    }
    setAcceptHoverEvents(kind != Histogram);
    connect(this, &QQuickItem::widthChanged, this, &VideoScopeGraph::invalidate);
    connect(this, &QQuickItem::heightChanged, this, &VideoScopeGraph::invalidate);
    connect(this, &QQuickItem::visibleChanged, this, &VideoScopeGraph::schedule);
    connect(qGuiApp->styleHints(), &QStyleHints::colorSchemeChanged, this, &VideoScopeGraph::invalidate);
    connect(&m_worker, &QFutureWatcher<Result>::finished, this, [this] {
        m_result = m_worker.result();
        m_busy = false;
        m_stride = m_options.value("realtime").toBool() ? qBound(1, qCeil(m_result.elapsed * 30. / 1000), 64) : 1;
        update();
        schedule();
        Q_EMIT frameRendered();
    });
}

void VideoScopeGraph::setOption(const QString &key, const QVariant &input)
{
    if (!m_options.contains(key)) {
        return;
    }
    const QVariant value = normalizedOption(m_kind, key, input);
    if (m_options.value(key) == value) {
        return;
    }
    m_options[key] = value;
    if (key != "unscaled") {
        m_group.writeEntry(key, value);
    }
    if (key == "colorspace_ypbpr") {
        const int mode = m_options.value("backgroundmode").toInt();
        if (mode == 1 || mode == 3) {
            setOption("backgroundmode", value.toBool() ? 3 : 1);
        }
    }
    if (key == "realtime") {
        m_stride = 1;
    }
    if (key != "gain" && key != "paintmode" && key != "realtime") {
        m_graticule = {};
    }
    m_pending = true;
    schedule();
    Q_EMIT optionsChanged();
}

void VideoScopeGraph::invalidate()
{
    m_graticule = {};
    m_pending = true;
    schedule();
}

void VideoScopeGraph::setFrame(const QImage &frame)
{
    m_frame = frame;
    m_pending = true;
    schedule();
}

void VideoScopeGraph::schedule()
{
    // Keep only the newest waiting frame. The worker never dereferences the item.
    if (!m_pending || m_busy || !isVisible()) {
        return;
    }
    // The generators subtract borders and text rows before allocating their bins.
    if (width() < 96 || height() < (m_kind == Histogram ? 112 : 64)) {
        m_result = {};
        update();
        return;
    }
    m_pending = false;
    const QSize area = size().toSize();
    const qreal dpr = window() ? window()->effectiveDevicePixelRatio() : 1.;
    if (m_kind == Vector && m_graticule.isNull()) {
        m_graticule = graticule(qMin(area.width(), area.height()), dpr, m_options);
    }
    if (m_frame.width() < 2 || m_frame.height() < 1) {
        m_result = {};
        update();
        return;
    }
    m_busy = true;
    const int stride = qMin(m_stride, m_frame.width());
    m_worker.setFuture(QtConcurrent::run([kind = m_kind, frame = m_frame, options = m_options, stride,
                                         palette = QGuiApplication::palette(), area, dpr] {
        QElapsedTimer timer;
        timer.start();
        auto plot = render(kind, frame, area, dpr, options, stride, palette);
        return Result{plot, frame.width(), stride, int(timer.elapsed())};
    }));
}

void VideoScopeGraph::hoverMoveEvent(QHoverEvent *event)
{
    m_cursor = event->position().toPoint();
    update();
}

void VideoScopeGraph::hoverLeaveEvent(QHoverEvent *)
{
    m_cursor = {-1, -1};
    update();
}

void VideoScopeGraph::paint(QPainter *p)
{
    p->setPen(QGuiApplication::palette().text().color());
    const QSize area = size().toSize();
    if (m_kind == Vector) {
        const int side = qMin(area.width(), area.height());
        const QRect circle((area.width() - side) / 2, (area.height() - side) / 2, side, side);
        p->drawImage(circle, m_graticule);
        p->drawImage(circle, m_result.plot);
        drawVectorCursor(*p, circle);
        return;
    }
    p->drawImage(0, 0, m_result.plot);
    if (m_kind == Waveform || m_kind == Parade) {
        drawScale(*p, area);
    }
}

void VideoScopeGraph::drawScale(QPainter &p, QSize area) const
{
    const int right = area.width() - Parade::distRight;
    const int bottom = area.height() - (m_kind == Parade ? Parade::distBottom : 20) - 2;
    const int y = m_cursor.y();
    const bool inside = y >= 2 && y <= bottom && m_cursor.x() < right;
    auto label = [&](int pos, int value) {
        p.drawText(QRect(right, qBound(0, pos - 9, qMax(0, bottom - 16)), Parade::distRight, 18), Qt::AlignRight | Qt::AlignVCenter, QString::number(value));
    };
    if (!inside || y > 26) {
        label(2, 255);
    }
    if (!inside || y < bottom - 24) {
        label(bottom, 0);
    }
    if (inside) {
        label(y, qRound(255. * (bottom - y) / (bottom - 2)));
        p.drawLine(2, y, right - 2, y);
        if (m_kind == Waveform && m_result.sourceWidth > 0) {
            const int x = qBound(2, m_cursor.x(), right - 2);
            p.drawLine(x, y, x, bottom);
            const int pixel = qRound(double(x - 2) * (m_result.sourceWidth - 1) / (right - 4));
            p.drawText(QRect(qBound(0, x - 38, qMax(0, right - 76)), bottom, 76, 20), Qt::AlignCenter, QString::number(pixel) + u" px"_s);
        }
    }
}

void VideoScopeGraph::drawVectorCursor(QPainter &p, QRect circle) const
{
    if (m_options.value("realtime").toBool()) {
        p.drawText(boundingRect(), Qt::AlignRight | Qt::AlignTop, QString::number(qMax(1, m_result.stride)) + u"×"_s);
    }
    if (!circle.contains(m_cursor)) {
        return;
    }
    const auto delta = m_cursor - circle.center();
    const auto radius = std::hypot(delta.x(), delta.y());
    const double percent = 200 * radius / (circle.width() * VectorscopeGenerator::scaling * m_options.value("gain").toDouble());
    p.setRenderHint(QPainter::Antialiasing);
    p.drawEllipse(circle.center(), qRound(radius), qRound(radius));
    p.drawText(boundingRect(), Qt::AlignBottom | Qt::AlignLeft, QString::number(qRadiansToDegrees(std::atan2(-delta.y(), delta.x())), 'f', 1) + u"°"_s);
    p.drawText(boundingRect(), Qt::AlignBottom | Qt::AlignRight, QString::number(qRound(percent)) + u"%"_s);
}
