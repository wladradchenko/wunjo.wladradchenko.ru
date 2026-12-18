/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "keyframeimport.h"
#include "assets/keyframes/model/keyframemodel.hpp"
#include "assets/keyframes/model/keyframemodellist.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "core.h"
#include "mlt++/MltAnimation.h"
#include "mlt++/MltProperties.h"

#include <KLocalizedString>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QRegularExpression>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
using Index = QPersistentModelIndex;
using Interpolation = KeyframeType::KeyframeEnum;
enum class Kind { Scalar, Rect, Shape };
enum class Mode { Value, Shape, Geometry, Position, Inverted, Offset, X, Y, Width, Height };
using Channels = std::array<double, 5>;

struct Target {
    Kind kind;
    QString label;
    Index index;
};

struct Source {
    QString name;
    QString label;
    Kind kind = Kind::Scalar;
    QMap<int, Interpolation> keys;
    std::shared_ptr<Mlt::Properties> animation;
    QMap<int, QVariant> shapes;
    double minimum = 0;
    double maximum = 0;
    bool opacity = false;
    bool percent = false;

    Channels sample(int frame, const QSize &size) const
    {
        if (kind == Kind::Scalar) {
            return {animation->anim_get_double("key", frame)};
        }
        auto r = animation->anim_get_rect("key", frame);
        if (percent) {
            r.x *= size.width();
            r.y *= size.height();
            r.w *= size.width();
            r.h *= size.height();
        }
        return {r.x, r.y, r.w, r.h, opacity ? r.o : 1.};
    }

    QList<int> frames(int first, int last, int limit) const
    {
        QList<int> result;
        auto it = keys.lowerBound(first);
        if (kind != Kind::Shape && it != keys.end() && it.key() > first) {
            result << first;
        }
        for (; it != keys.end() && it.key() <= last; ++it) {
            result << it.key();
        }
        if (kind != Kind::Shape && !result.isEmpty() && result.last() < last) {
            result << last;
        }
        if (!limit || result.size() <= limit) {
            return result;
        }
        if (limit == 1) {
            return {result.first()};
        }
        QList<int> reduced;
        for (int i = 0; i < limit; ++i) {
            const double fraction = double(i) / (limit - 1);
            reduced << (kind == Kind::Shape ? result.at(qRound(fraction * (result.size() - 1))) : first + qRound(fraction * (last - first)));
        }
        return reduced;
    }

    Interpolation interpolation(int frame) const
    {
        auto it = keys.upperBound(frame);
        return it == keys.begin() ? KeyframeType::Linear : (--it).value();
    }
};

bool validShape(const QJsonArray &points)
{
    // RotoHelper expects three control points per vertex, optionally preceded by a tracking flag.
    const int first = !points.isEmpty() && points.first().isString() ? 1 : 0;
    for (int i = first; i < points.size(); ++i) {
        const auto handles = points.at(i).toArray();
        if (handles.size() != 3) {
            return false;
        }
        for (const auto &handle : handles) {
            const auto xy = handle.toArray();
            if (xy.size() != 2 || !xy.at(0).isDouble() || !xy.at(1).isDouble()) {
                return false;
            }
        }
    }
    return points.size() > first;
}

bool readShapes(Source &source, const QJsonValue &value)
{
    const auto shapes = value.isObject() ? value.toObject() : QJsonDocument::fromJson(value.toString().toUtf8()).object();
    for (auto it = shapes.begin(); it != shapes.end(); ++it) {
        bool ok;
        const int frame = it.key().toInt(&ok);
        if (!ok || frame < 0 || !validShape(it.value().toArray())) {
            return false;
        }
        source.shapes.insert(frame, it.value().toVariant());
        source.keys.insert(frame, KeyframeType::Linear);
    }
    source.kind = Kind::Shape;
    return !source.keys.isEmpty();
}

bool readAnimation(Source &source, const QJsonObject &entry, const std::shared_ptr<AssetParameterModel> &model)
{
    const auto value = entry.value("value");
    if (value.isObject() || entry.value("type").toInt() == int(ParamType::Roto_spline)) {
        return readShapes(source, value);
    }
    const QString data = value.toVariant().toString().trimmed();
    // MLT silently converts malformed input to zero. Reject it before touching the effect.
    static const QRegularExpression key(QStringLiteral(R"(^(-?\d+)[|!~$\-a-zA-D]?=(.+)$)"));
    int channels = 0;
    const auto entries = data.split(QLatin1Char(';'), Qt::SkipEmptyParts);
    for (const auto &item : entries) {
        const auto match = key.match(item.trimmed());
        bool ok;
        match.captured(1).toInt(&ok);
        if (!ok) {
            return false;
        }
        const auto fields = match.captured(2).simplified().split(QLatin1Char(' '));
        if (channels == 0) {
            channels = fields.size();
        }
        if (channels != fields.size() || (channels != 1 && channels != 4 && channels != 5)) {
            return false;
        }
        for (auto field : fields) {
            if (field.endsWith(QLatin1Char('%'))) {
                field.chop(1);
            }
            const double number = field.toDouble(&ok);
            if (!ok || !std::isfinite(number) || std::abs(number) > std::numeric_limits<int>::max()) {
                return false;
            }
        }
    }
    if (!channels) {
        return false;
    }
    source.kind = channels == 1 ? Kind::Scalar : Kind::Rect;
    source.opacity = channels == 5 && entry.value("opacity").toBool(true);
    source.percent = data.contains(QLatin1Char('%'));
    source.animation = KeyframeModel::getAnimation(model, data, entry.value("out").toInt());
    Mlt::Animation anim = source.animation->get_animation("key");
    for (int i = 0; i < anim.key_count(); ++i) {
        int frame;
        mlt_keyframe_type type;
        if (anim.key_get(i, frame, type) || frame < 0) {
            return false;
        }
        source.keys.insert(frame, KeyframeModel::convertFromMltType(type));
    }
    return !source.keys.isEmpty();
}

QList<Source> readClipboard(const QString &clipboard, const std::shared_ptr<AssetParameterModel> &model)
{
    const auto document = QJsonDocument::fromJson(clipboard.toUtf8());
    auto entries = document.array();
    if (!document.isArray()) {
        const auto value = document.isObject() ? QJsonValue(document.object()) : QJsonValue(clipboard);
        entries.append(document.object().contains("value") ? document.object() : QJsonObject{{"value", value}});
    }
    QList<Source> sources;
    for (const auto &item : std::as_const(entries)) {
        const auto entry = item.toObject();
        Source source;
        if (!readAnimation(source, entry, model)) {
            continue;
        }
        source.name = entry.value("name").toString();
        source.label = entry.value("DisplayName").toString();
        if (source.label.isEmpty()) {
            source.label = source.name;
        }
        if (source.label.isEmpty()) {
            source.label = source.kind == Kind::Rect ? i18n("Rectangle") : source.kind == Kind::Shape ? i18n("Rotoscoping shape") : i18n("Value");
        }
        source.minimum = entry.value("min").toDouble();
        source.maximum = entry.value("max").toDouble();
        sources << source;
    }
    return sources;
}

struct Range {
    double low = std::numeric_limits<double>::max();
    double high = std::numeric_limits<double>::lowest();
    void add(double value)
    {
        low = std::min(low, value);
        high = std::max(high, value);
    }
    double scale(double value, double from, double to) const
    {
        return high == low ? value : from + (value - low) / (high - low) * (to - from);
    }
};

struct Mapping {
    Mode mode = Mode::Value;
    int sourceAnchor = 0;
    int targetAnchor = 0;
    int dx = 0;
    int dy = 0;
    bool aligned() const { return mode == Mode::Position || mode == Mode::Inverted; }
    int channel() const { return mode >= Mode::X ? int(mode) - int(Mode::X) : 0; }
    Channels map(Channels input, const Channels &current, const Channels &first) const
    {
        input[0] += dx;
        input[1] += dy;
        if (mode == Mode::Geometry) {
            return input;
        }
        auto output = current;
        if (aligned()) {
            const int sign = mode == Mode::Inverted ? -1 : 1;
            output[0] = sign * (input[0] + (input[2] * (sourceAnchor % 3) - current[2] * (targetAnchor % 3)) / 2);
            output[1] = sign * (input[1] + (input[3] * (sourceAnchor / 3) - current[3] * (targetAnchor / 3)) / 2);
        } else if (mode == Mode::Offset) {
            output[0] = first[0] - input[0];
            output[1] = first[1] - input[1];
        } else {
            output[channel()] = input[channel()];
        }
        return output;
    }
};
} // namespace

struct KeyframeImport::Session {
    using Snapshot = KeyframeModelList::Snapshot;
    std::shared_ptr<KeyframeModelList> keys;
    Snapshot original;
    Snapshot base;
    Snapshot preview;
    QList<int> frames;
    QList<Channels> samples;
    QList<Source> sources;
    QList<Target> targets;
    QList<Target> choices;
    std::array<Index, 4> components;
    QSize size = pCore->getCurrentFrameSize();
    Mapping mapping;
    int start;
    int end;
    int first = 0;
    int requestedDuration = 1;
    int offset;
    int selected = 0;
    int target = 0;
    bool limited = true;
    int limit = 20;
    bool actual = false;
    bool remap = false;
    double low = 0;
    double high = 0;
    std::array<Range, 4> bounds;
    QVariantList plots;
    int count = 0;
    bool finished = false;

    Session(const QString &clipboard, const std::shared_ptr<AssetParameterModel> &model, int startFrame, int length)
        : keys(model->getKeyframeModel())
        , sources(readClipboard(clipboard, model))
        , start(startFrame)
        , end(startFrame + length - 1)
        , offset(startFrame)
    {
        if (!keys || length <= 0) {
            sources.clear();
        }
        if (sources.isEmpty()) {
            return;
        }
        collectTargets();
        for (int i = 0; i < sources.size(); ++i) {
            if (sources.at(i).kind == Kind::Rect) {
                selected = i;
                break;
            }
        }
        selectSource(selected);
        updatePreview(true);
    }

    void collectTargets()
    {
        const QStringList names{"Position X", "Position Y", "Size X", "Size Y"};
        original = keys->snapshot();
        for (auto it = original.cbegin(); it != original.cend(); ++it) {
            const auto &index = it.key();
            const auto type = index.data(AssetParameterModel::TypeRole).value<ParamType>();
            auto label = index.data().toString();
            const auto name = index.data(AssetParameterModel::NameRole).toString();
            if (label.isEmpty()) {
                label = name;
            }
            if (type == ParamType::KeyframeParam) {
                targets.append({Kind::Scalar, label, index});
                for (int i = 0; i < names.size(); ++i) {
                    if (name.contains(names.at(i))) {
                        components[i] = index;
                    }
                }
            } else if (type == ParamType::AnimatedRect || type == ParamType::AnimatedFakeRect) {
                targets.append({Kind::Rect, label, index});
            } else if (type == ParamType::Roto_spline) {
                targets.append({Kind::Shape, i18n("Rotoscoping shape"), index});
            }
        }
        if (std::all_of(components.begin(), components.end(), [](const Index &index) { return index.isValid(); })) {
            targets.append({Kind::Rect, i18n("Rectangle"), {}});
        }
    }

    const Source &source() const { return sources.at(selected); }
    int maxDuration() const { return std::min(source().keys.lastKey() - first, end - offset) + 1; }
    int duration() const { return std::min(requestedDuration, maxDuration()); }
    bool scalar() const { return !choices.isEmpty() && choices.at(target).kind == Kind::Scalar; }

    void selectSource(int index)
    {
        selected = index;
        first = source().keys.firstKey();
        requestedDuration = end - start + 1;
        mapping = {};
        if (source().kind == Kind::Rect) {
            const bool geometry = std::any_of(targets.cbegin(), targets.cend(), [](const Target &t) { return t.kind == Kind::Rect; });
            mapping.mode = geometry ? Mode::Geometry : Mode::X;
        } else if (source().kind == Kind::Shape) {
            mapping.mode = Mode::Shape;
        }
        selectMode(mapping.mode);
    }

    void selectMode(Mode mode)
    {
        mapping.mode = mode;
        choices.clear();
        int preferred = -1;
        for (const auto &item : std::as_const(targets)) {
            const bool component = mode >= Mode::X && item.kind == Kind::Scalar;
            if (item.kind == source().kind || component) {
                const bool sameName = !source().name.isEmpty() && item.index.data(AssetParameterModel::NameRole).toString() == source().name;
                if (item.kind == source().kind && (preferred < 0 || sameName)) {
                    preferred = choices.size();
                }
                choices.append(item);
            }
        }
        selectTarget(std::max(0, preferred));
    }

    void selectTarget(int index)
    {
        target = index;
        remap = false;
        if (scalar()) {
            const auto ix = choices.at(index).index;
            const auto factor = ix.data(AssetParameterModel::FactorRole).toDouble();
            low = ix.data(AssetParameterModel::MinRole).toDouble() / (factor > 0 ? factor : 1);
            high = ix.data(AssetParameterModel::MaxRole).toDouble() / (factor > 0 ? factor : 1);
        }
    }

    Channels rectangle(const Target &destination, const GenTime &pos) const
    {
        if (destination.index.isValid()) {
            const auto fields = preview.constFind(destination.index).value().at(pos).second.toString().split(QLatin1Char(' '));
            return {fields.value(0).toDouble(), fields.value(1).toDouble(), fields.value(2).toDouble(), fields.value(3).toDouble(), fields.value(4, "1").toDouble()};
        }
        const auto component = [&](int i) { return preview.constFind(components[i]).value().at(pos).second.toDouble(); };
        const double w = component(2) * size.width() * 2;
        const double h = component(3) * size.height() * 2;
        return {component(0) * size.width() - w / 2, component(1) * size.height() - h / 2, w, h, 1.};
    }

    void writeRectangle(const Target &destination, const GenTime &pos, Interpolation type, const Channels &r)
    {
        if (!destination.index.isValid()) {
            const Channels values{(r[0] + r[2] / 2) / size.width(), (r[1] + r[3] / 2) / size.height(), r[2] / (2 * size.width()), r[3] / (2 * size.height())};
            for (int i = 0; i < 4; ++i) {
                if (mapping.mode == Mode::Geometry || (mapping.mode >= Mode::X ? mapping.channel() == i : i < 2)) {
                    preview[components[i]][pos] = {type, values[i]};
                }
            }
            return;
        }
        const auto pixel = [](double value) {
            return int(std::clamp(value, double(std::numeric_limits<int>::min()), double(std::numeric_limits<int>::max())));
        };
        auto value = QStringLiteral("%1 %2 %3 %4").arg(pixel(r[0])).arg(pixel(r[1])).arg(pixel(r[2])).arg(pixel(r[3]));
        if (destination.index.data(AssetParameterModel::OpacityRole).toBool()) {
            value += QLatin1Char(' ') + QString::number(r[4], 'g', 12);
        }
        preview[destination.index][pos] = {type, value};
    }

    void buildPlots()
    {
        plots.clear();
        const QStringList labels = source().kind == Kind::Rect ? QStringList{i18n("X"), i18n("Y"), i18n("Width"), i18n("Height")} : QStringList{source().label};
        for (int channel = 0; channel < labels.size(); ++channel) {
            auto &limits = bounds[channel];
            limits = {};
            for (const auto &sample : std::as_const(samples)) {
                limits.add(sample[channel]);
            }
            if (!actual && source().kind == Kind::Rect) {
                limits.add(0);
                limits.add(channel % 2 ? size.height() : size.width());
            } else if (!actual && source().maximum > source().minimum) {
                limits.add(source().minimum);
                limits.add(source().maximum);
            }
            QVariantList points;
            for (int i = 0; i < frames.size(); ++i) {
                const double x = double(frames.at(i) - first) / std::max(1, duration() - 1);
                const double y = limits.low == limits.high ? 0.5 : limits.scale(samples.at(i)[channel], 0, 1);
                points << QPointF(x, y);
            }
            plots << QVariantMap{{"label", labels.at(channel)}, {"low", limits.low}, {"high", limits.high}, {"points", points}};
        }
    }

    GenTime position(int frame) const
    {
        return GenTime(offset + (frame - first), pCore->getCurrentFps());
    }

    // Interpolate against the original animation only when the set of destination frames changes.
    void prepareFrames()
    {
        if (!preview.isEmpty()) {
            keys->restore(original);
            preview.clear();
        }
        plots.clear();
        frames = source().frames(first, first + (duration() - 1), limited ? limit : 0);
        base = original;
        samples.clear();
        samples.reserve(frames.size());
        for (int frame : std::as_const(frames)) {
            const GenTime pos = position(frame);
            const auto type = source().interpolation(frame);
            for (auto it = base.begin(); it != base.end(); ++it) {
                if (!it.value().count(pos)) {
                    it.value()[pos] = {type, keys->getKeyModel(it.key())->getInterpolatedValue(pos)};
                }
            }
            if (source().kind != Kind::Shape) {
                samples << source().sample(frame, size);
            }
        }
    }

    void updatePreview(bool timingChanged)
    {
        if (timingChanged) {
            prepareFrames();
        }
        count = choices.isEmpty() ? 0 : frames.size();
        if (!count) {
            plots.clear();
            if (!preview.isEmpty()) {
                keys->restore(original);
                preview.clear();
            }
            return;
        }
        if (plots.isEmpty() && !samples.isEmpty()) {
            buildPlots();
        }
        const auto &range = bounds[mapping.channel()];
        const auto &destination = choices.at(target);
        preview = base;
        for (int i = 0; i < count; ++i) {
            const int frame = frames.at(i);
            const GenTime pos = position(frame);
            const auto type = source().interpolation(frame);
            if (destination.kind == Kind::Shape) {
                preview[destination.index][pos] = {type, source().shapes.value(frame)};
            } else if (destination.kind == Kind::Rect) {
                writeRectangle(destination, pos, type, mapping.map(samples.at(i), rectangle(destination, pos), samples.first()));
            } else {
                double value = samples.at(i)[mapping.channel()];
                if (mapping.mode == Mode::X) {
                    value += mapping.dx;
                } else if (mapping.mode == Mode::Y) {
                    value += mapping.dy;
                }
                preview[destination.index][pos] = {type, remap ? range.scale(value, low, high) : value};
            }
        }
        if (!keys->restore(preview)) {
            count = 0;
        }
    }
};

KeyframeImport::KeyframeImport(const QString &clipboard, std::shared_ptr<AssetParameterModel> model, int start, int duration, QObject *parent)
    : QObject(parent)
    , m_session(std::make_unique<Session>(clipboard, model, start, duration))
{
}

KeyframeImport::~KeyframeImport()
{
    cancel();
}

void KeyframeImport::show(QWindow *owner, QObject *timecode)
{
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("KeyframeImportDialog"));
    auto *object = component.createWithInitialProperties({{"backend", QVariant::fromValue(this)}, {"timecode", QVariant::fromValue(timecode)}});
    auto *window = qobject_cast<QQuickWindow *>(object);
    if (!window) {
        qWarning().noquote() << component.errorString();
        delete object;
        deleteLater();
        return;
    }
    window->QObject::setParent(this);
    window->setTransientParent(owner);
    window->setModality(owner ? Qt::WindowModal : Qt::ApplicationModal);
    if (owner) {
        window->setScreen(owner->screen());
        window->setPosition(owner->geometry().center() - QPoint(window->width() / 2, window->height() / 2));
    }
    connect(window, &QWindow::visibleChanged, this, [this](bool visible) {
        if (!visible) {
            cancel();
            deleteLater();
        }
    });
    window->show();
}

QVariantMap KeyframeImport::options() const
{
    const auto &s = *m_session;
    if (s.sources.isEmpty()) {
        return {{"error", i18n("No keyframe data in clipboard")}, {"count", 0}, {"sources", QStringList{}}};
    }
    QStringList sources, targets;
    for (const auto &source : s.sources) {
        sources << source.label;
    }
    for (const auto &target : s.choices) {
        targets << target.label;
    }
    const auto &src = s.source();
    const bool rect = src.kind == Kind::Rect;
    const auto mode = s.mapping.mode;
    const QStringList modes{i18n("Geometry"), i18n("Position"), i18n("Inverted Position"), i18n("Offset Position"),
                            i18n("X"), i18n("Y"), i18n("Width"), i18n("Height")};
    QString error;
    if (s.choices.isEmpty()) {
        error = i18n("No compatible parameter. Select another source or channel.");
    } else if (!s.count) {
        error = i18n("No keyframes in the selected range.");
    }
    return {{"sources", sources}, {"source", s.selected}, {"targets", targets}, {"target", s.target}, {"error", error},
            {"multiple", src.keys.size() > 1}, {"first", src.keys.firstKey()}, {"last", src.keys.lastKey()}, {"inFrame", s.first},
            {"duration", s.duration()}, {"maxDuration", s.maxDuration()}, {"offset", s.offset}, {"start", s.start}, {"end", s.end},
            {"limited", s.limited}, {"limit", s.limit}, {"count", s.count}, {"plots", s.plots}, {"rectangle", rect},
            {"modes", modes}, {"mode", rect ? int(mode) - int(Mode::Geometry) : 0}, {"aligned", s.mapping.aligned()},
            {"sourceAnchor", s.mapping.sourceAnchor}, {"targetAnchor", s.mapping.targetAnchor},
            {"horizontal", rect && mode <= Mode::X}, {"vertical", rect && (mode < Mode::X || mode == Mode::Y)},
            {"dx", s.mapping.dx}, {"dy", s.mapping.dy}, {"width", s.size.width()}, {"height", s.size.height()},
            {"scalar", s.scalar()}, {"remap", s.remap}, {"actual", s.actual}, {"low", s.low}, {"high", s.high}};
}

void KeyframeImport::setOption(const QString &name, const QVariant &value)
{
    auto &s = *m_session;
    if (s.finished || s.sources.isEmpty() || !std::isfinite(value.toDouble())) {
        return;
    }
    const int n = value.toInt();
    if (name == "source" && n >= 0 && n < s.sources.size()) {
        s.selectSource(n);
    } else if (name == "mode" && s.source().kind == Kind::Rect && n >= 0 && n <= int(Mode::Height) - int(Mode::Geometry)) {
        s.selectMode(Mode(int(Mode::Geometry) + n));
    } else if (name == "target" && n >= 0 && n < s.choices.size()) {
        s.selectTarget(n);
    } else if (name == "inFrame") {
        s.first = std::clamp(n, s.source().keys.firstKey(), s.source().keys.lastKey());
    } else if (name == "duration") {
        s.requestedDuration = std::clamp(n, 1, s.maxDuration());
    } else if (name == "offset") {
        s.offset = std::clamp(n, s.start, s.end);
    } else if (name == "limited") {
        s.limited = value.toBool();
    } else if (name == "limit") {
        s.limit = std::clamp(n, 1, 99);
    } else if (name == "sourceAnchor") {
        s.mapping.sourceAnchor = std::clamp(n, 0, 8);
    } else if (name == "targetAnchor") {
        s.mapping.targetAnchor = std::clamp(n, 0, 8);
    } else if (name == "dx") {
        s.mapping.dx = std::clamp(n, -s.size.width(), s.size.width());
    } else if (name == "dy") {
        s.mapping.dy = std::clamp(n, -s.size.height(), s.size.height());
    } else if (name == "actual") {
        s.actual = value.toBool();
        s.plots.clear();
    } else if (name == "remap") {
        s.remap = value.toBool();
    } else if (name == "low") {
        s.low = value.toDouble();
    } else if (name == "high") {
        s.high = value.toDouble();
    } else {
        return;
    }
    const bool timingChanged = name == "source" || name == "inFrame" || name == "duration" || name == "offset" || name == "limit" || name == "limited";
    s.updatePreview(timingChanged);
    Q_EMIT optionsChanged();
}

bool KeyframeImport::accept()
{
    auto &s = *m_session;
    if (s.finished || !s.count) {
        return false;
    }
    s.finished = true;
    if (s.preview != s.original) {
        auto restore = [keys = s.keys, original = s.original]() { return keys->restore(original); };
        auto repeat = [keys = s.keys, preview = s.preview]() { return keys->restore(preview); };
        pCore->pushUndo(restore, repeat, i18n("Import keyframes from clipboard"));
    }
    return true;
}

void KeyframeImport::cancel()
{
    auto &s = *m_session;
    if (!s.finished && !s.preview.isEmpty()) {
        s.keys->restore(s.original);
    }
    s.finished = true;
}
