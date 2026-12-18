// SPDX-FileCopyrightText: 2008 Simon Andreas Eugster <simon.eu@gmail.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "titleeditor.h"
#include "bin/bin.h"
#include "core.h"
#include "dialogs/localresources.h"
#include "monitor/monitor.h"
#include "wunjosettings.h"
#include "xml/xml.hpp"
#include <KLocalizedString>
#include <QClipboard>
#include <QDir>
#include <QGuiApplication>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QSaveFile>
#include <QScreen>

TitleEditor::TitleEditor(const QString &folder, Monitor *monitor)
    : m_assets(folder)
    , m_doc(pCore->getCurrentFrameSize(), pCore->timecode().getFrameCount(WunjoSettings::title_duration()))
    , m_monitor(monitor)
    , m_style(m_assets.defaults())
{
    m_doc.background = m_style["background"].toString();
    if (m_monitor) {
        connect(m_monitor, &Monitor::frameUpdated, this, [this](const QImage &image) {
            if (!m_live || image.isNull()) return;
            m_timelineImage = m_assets.picture("timeline", image);
            Q_EMIT frameReady();
        });
    }
}

TitleEditor::~TitleEditor()
{
    if (m_live) seek(0, false);
}

void TitleEditor::seek(int frame, bool enabled)
{
    if (!m_monitor) return;
    if (m_live != enabled) {
        m_live = enabled;
        m_monitor->sendFrameForAnalysis(enabled);
    }
    if (enabled) {
        m_monitor->slotSeek(frame);
        m_monitor->slotGetCurrentImage(true);
    }
}

bool TitleEditor::setXml(const QString &path, const QDomDocument &doc)
{
    const QString directory = path.isEmpty() ? m_assets.folder : QFileInfo(path).absolutePath();
    if (!m_doc.load(doc, directory)) return false;
    m_path = path;
    return true;
}

void TitleEditor::setDuration(int frames)
{
    m_doc.duration = qMax(1, frames);
}

QString TitleEditor::titleSuggest() const
{
    QString suggestion;
    double top = m_doc.size.height();
    for (auto it = m_doc.items.crbegin(); it != m_doc.items.crend(); ++it) {
        const auto y = it->value("y").toDouble();
        if (y >= top) continue;
        const auto text = it->value("text").toString().simplified();
        if (text.size() > 2) {
            suggestion = text;
            top = y;
        }
    }
    return suggestion.size() > 12 ? suggestion.left(12) + QStringLiteral("...") : suggestion;
}

void TitleEditor::open(QWindow *owner, const QString &name, QVariantMap properties)
{
    properties["backend"] = QVariant::fromValue(this);
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule("online.wunjo.make", name);
    QScopedPointer<QObject> object(component.createWithInitialProperties(properties));
    auto *window = qobject_cast<QQuickWindow *>(object.data());
    if (!window) {
        qWarning().noquote() << component.errorString();
        pCore->displayMessage(i18n("Cannot open the title editor"), ErrorMessage);
        return;
    }
    window->setTransientParent(owner);
    window->setModality(Qt::ApplicationModal);
    if (owner) {
        window->setScreen(owner->screen());
        const auto area = owner->screen()->availableGeometry();
        window->resize(window->size().boundedTo(area.size()));
        window->setPosition(area.center() - QPoint(window->width() / 2, window->height() / 2));
    }
    QEventLoop loop;
    connect(this, &TitleEditor::done, &loop, &QEventLoop::quit);
    connect(window, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) loop.quit();
    });
    window->show();
    window->requestActivate();
    loop.exec();
    window->hide();
}

TitleEditor::Result TitleEditor::exec(QWindow *owner, bool editing, bool timeline)
{
    QDir().mkpath(m_assets.folder);
    updatePatterns();
    open(owner, "TitleEditor", {{"editing", editing}, {"timeline", timeline}, {"external", m_path}});
    return m_result;
}

QVariantMap TitleEditor::clipDialog(QWindow *owner, bool isTemplate, const QVariantMap &fields)
{
    const auto text = m_style["text"].toMap();
    QVariantMap initial{{"name", ""},
                        {"text", ""},
                        {"path", ""},
                        {"duration", m_doc.duration},
                        {"family", text["family"]},
                        {"size", text["size"]},
                        {"weight", text["weight"]},
                        {"style", text["italic"].toBool() ? "italic" : "normal"},
                        {"fgcolour", text["fill"]},
                        {"bgcolour", m_doc.background},
                        {"olcolour", text["border"]},
                        {"outline", text["outline"].toInt()},
                        {"pad", 0}};
    initial.insert(fields);
    open(owner, "TitleClips", {{"isTemplate", isTemplate}, {"initial", initial}});
    return m_fields;
}

void TitleEditor::finish(int result, const QVariantMap &options)
{
    if (result == External) {
        const QString addFile = options.value("addFile").toString();
        const QString path = addFile.isEmpty() ? m_path : TitleAssets::localPath(addFile);
        if (!save(path, options["embed"].toBool())) return;
        if (!addFile.isEmpty() && pCore->bin()->slotAddClipToProject(QUrl::fromLocalFile(path)).isEmpty()) {
            Q_EMIT warning(i18n("Title saved to %1, but it could not be added to the project.", path));
            return;
        }
    }
    m_result = Result(result);
    m_replace = options["replace"].toBool();
    if (options.contains("grid")) {
        m_style["background"] = m_doc.background;
        m_assets.saveSettings(options, m_style);
    } else if (result == Accepted) {
        m_fields = options;
        if (!options["path"].toString().isEmpty()) WunjoSettings::setSelected_template(options["path"].toString());
    }
    Q_EMIT done();
}

QVariantMap TitleEditor::settings() const
{
    auto options = m_assets.settings();
    options["position"] = m_monitor ? m_monitor->position() : 0;
    return options;
}

QVariantMap TitleEditor::scene() const
{
    QVariantList items;
    QVariantMap current;
    int missing = 0;
    for (int i = 0; i < m_doc.items.size(); ++i) {
        const auto &v = m_doc.items.at(i);
        const auto rect = TitleDocument::bounds(v);
        const bool lost = v["missing"].toBool();
        if (lost) ++missing;
        items.append(QVariantMap{{"bounds", rect},
                                 {"selected", m_selection.contains(i)},
                                 {"missing", lost},
                                 {"label", v.value("url")},
                                 {"linkedImage", v.contains("url") && !v.contains("base64") && !lost}});
        if (i == m_selection.value(0, -1)) {
            current = v;
            current.remove("source");
            current.remove("base64");
            current.remove("matrix");
            current["bounds"] = rect;
        }
    }
    return {{"width", m_doc.size.width()},
            {"height", m_doc.size.height()},
            {"duration", m_doc.duration},
            {"background", m_doc.background},
            {"start", m_doc.start},
            {"end", m_doc.end},
            {"items", items},
            {"current", current},
            {"missing", missing},
            {"selected", m_selection.size()},
            {"index", m_selection.value(0, -1)},
            {"undo", !m_undo.isEmpty()},
            {"redo", !m_redo.isEmpty()}};
}

void TitleEditor::remember(const QString &merge)
{
    if (!merge.isEmpty() && merge == m_merge) return;
    m_merge = merge;
    m_undo.append({m_doc, m_selection});
    if (m_undo.size() > 100) m_undo.removeFirst();
    m_redo.clear();
}

void TitleEditor::restore(QList<State> &from, QList<State> &to)
{
    if (from.isEmpty()) return;
    to.append({m_doc, m_selection});
    auto state = from.takeLast();
    m_doc = std::move(state.document);
    m_selection = std::move(state.selection);
    m_merge.clear();
}

void TitleEditor::select(int index, bool toggle)
{
    m_merge.clear();
    if (!toggle) m_selection.clear();
    if (index >= 0 && index < m_doc.items.size() && !m_selection.removeOne(index)) m_selection.prepend(index);
    Q_EMIT changed();
}

int TitleEditor::hit(double x, double y) const
{
    for (int i = m_doc.items.size() - 1; i >= 0; --i)
        if (TitleDocument::contains(m_doc.items.at(i), {x, y})) return i;
    return -1;
}

void TitleEditor::insert(const QString &type, const QRectF &rect, const QString &content)
{
    const QString path = TitleAssets::localPath(content);
    const QString kind = type == "image" && path.endsWith(".svg", Qt::CaseInsensitive) ? "svg" : type;
    auto v = m_doc.create(kind, rect, type == "text" ? content : path, m_style[type == "text" ? "text" : "shape"].toMap());
    if (v["missing"].toBool()) {
        Q_EMIT warning(i18n("Cannot open image %1", path));
        return;
    }
    if (type == "image") {
        const double scale = std::min({1., m_doc.size.width() / v["w"].toDouble(), m_doc.size.height() / v["h"].toDouble()});
        v["zoom"] = 100 * scale;
        v["x"] = (m_doc.size.width() - v["w"].toDouble() * scale) / 2;
        v["y"] = (m_doc.size.height() - v["h"].toDouble() * scale) / 2;
    }
    remember();
    m_doc.items.append(v);
    select(m_doc.items.size() - 1);
}

void TitleEditor::change(const QVariantMap &changes)
{
    if (changes.isEmpty()) return;
    remember(changes.firstKey());
    if (changes.contains("background"))
        m_doc.background = changes["background"].toString();
    else if (changes.contains("duration"))
        setDuration(changes["duration"].toInt());
    else if (changes.contains("start"))
        m_doc.start = changes["start"].toRectF();
    else if (changes.contains("end"))
        m_doc.end = changes["end"].toRectF();
    else
        for (int index : m_selection) {
            auto &item = m_doc.items[index];
            QVariantMap patch;
            const QString group = item["type"] == "text" ? "text" : "shape";
            auto style = m_style[group].toMap();
            for (auto it = changes.cbegin(); it != changes.cend(); ++it) {
                if (item.contains(it.key())) patch[it.key()] = it.value();
                if (style.contains(it.key())) style[it.key()] = it.value();
            }
            m_style[group] = style;
            TitleDocument::edit(item, patch);
        }
    Q_EMIT changed();
}

void TitleEditor::align(const QString &direction)
{
    for (int index : m_selection) {
        auto &item = m_doc.items[index];
        const auto bounds = TitleDocument::bounds(item);
        double x = item["x"].toDouble(), y = item["y"].toDouble();
        if (direction == "left") x -= bounds.left();
        if (direction == "center") x += m_doc.size.width() / 2. - bounds.center().x();
        if (direction == "right") x += m_doc.size.width() - bounds.right();
        if (direction == "top") y -= bounds.top();
        if (direction == "middle") y += m_doc.size.height() / 2. - bounds.center().y();
        if (direction == "bottom") y += m_doc.size.height() - bounds.bottom();
        item["x"] = x;
        item["y"] = y;
    }
}

void TitleEditor::arrange(const QString &direction)
{
    const bool up = direction == "front" || direction == "up";
    const bool extreme = direction == "front" || direction == "back";
    QList<double> levels;
    for (const auto &item : std::as_const(m_doc.items))
        levels.append(item.value("z").toDouble());
    std::sort(m_selection.begin(), m_selection.end());
    if (up) std::reverse(m_selection.begin(), m_selection.end());
    int limit = up ? m_doc.items.size() - 1 : 0;
    for (int &index : m_selection) {
        const int destination = extreme ? limit : up ? qMin(limit, index + 1) : qMax(limit, index - 1);
        m_doc.items.move(index, destination);
        index = destination;
        limit = index + (up ? -1 : 1);
    }
    for (int i = 0; i < levels.size(); ++i)
        m_doc.items[i]["z"] = levels.at(i);
}

void TitleEditor::removeItems(bool missing)
{
    for (int i = m_doc.items.size() - 1; i >= 0; --i) {
        if (missing ? m_doc.items.at(i)["missing"].toBool() : m_selection.contains(i)) m_doc.items.removeAt(i);
    }
    m_selection.clear();
}

QString TitleEditor::selectionXml() const
{
    TitleDocument selected(m_doc.size, m_doc.duration);
    for (int i = 0; i < m_doc.items.size(); ++i)
        if (m_selection.contains(i)) selected.items.append(m_doc.items.at(i));
    return selected.xml().toString();
}

void TitleEditor::addItems(const QString &xml)
{
    QDomDocument source;
    TitleDocument pasted;
    if (!source.setContent(xml) || !pasted.load(source, m_assets.folder) || pasted.items.isEmpty()) return;
    remember();
    m_selection.clear();
    double z = m_doc.items.isEmpty() ? 0 : m_doc.items.constLast().value("z").toDouble() + 1;
    for (auto &item : pasted.items) {
        m_selection.prepend(m_doc.items.size());
        item["z"] = z++;
        m_doc.items.append(std::move(item));
    }
}

void TitleEditor::updatePatterns()
{
    m_patterns.clear();
    for (const auto &pattern : std::as_const(m_assets.patterns))
        m_patterns.append(m_assets.render(pattern, 240, QString("pattern%1").arg(m_patterns.size())));
    Q_EMIT assetsChanged();
}

void TitleEditor::action(const QString &name, const QVariant &value)
{
    if (name == "commit") {
        m_merge.clear();
        return;
    }
    if (name == "cycle") {
        const int count = m_doc.items.size();
        const int current = m_selection.value(0, count);
        for (int offset = 1; offset <= count; ++offset) {
            const int index = (current + count - offset) % count;
            if (TitleDocument::contains(m_doc.items.at(index), value.toPointF())) {
                select(index);
                break;
            }
        }
        return;
    }
    if (name == "centerAt" && m_selection.size() == 1) {
        auto &v = m_doc.items[m_selection.first()];
        const auto delta = value.toPointF() - TitleDocument::bounds(v).center();
        v["x"] = v["x"].toDouble() + delta.x();
        v["y"] = v["y"].toDouble() + delta.y();
        Q_EMIT changed();
        return;
    }
    if (name == "undo")
        restore(m_undo, m_redo);
    else if (name == "redo")
        restore(m_redo, m_undo);
    else if (name == "select" || name == "marquee") {
        m_merge.clear();
        const auto matches = [&](int index) {
            const auto &item = m_doc.items.at(index);
            if (name == "marquee") return value.toRectF().intersects(TitleDocument::bounds(item));
            return value == "all" || item["type"] == value || (value == "image" && item["type"] == "svg");
        };
        if (name == "select" && value != "all" && !m_selection.isEmpty()) {
            m_selection.removeIf([&](int index) { return !matches(index); });
        } else {
            m_selection.clear();
            for (int i = m_doc.items.size() - 1; i >= 0; --i) {
                if (matches(i)) m_selection.append(i);
            }
        }
    } else if (name == "paste")
        addItems(QGuiApplication::clipboard()->text());
    else if (name == "duplicate")
        addItems(selectionXml());
    else if (name == "pattern")
        addItems(m_assets.patterns.value(value.toInt()));
    else if (name == "savePattern" || name == "removePattern" || name == "clearPatterns") {
        if (name == "savePattern")
            m_assets.patterns.append(m_selection.isEmpty() ? m_doc.xml().toString() : selectionXml());
        else if (name == "clearPatterns")
            m_assets.patterns.clear();
        else if (value.toInt() >= 0 && value.toInt() < m_assets.patterns.size())
            m_assets.patterns.removeAt(value.toInt());
        updatePatterns();
        return;
    } else if (name == "templates") {
        LocalResources::open(ResourceKind::Titles, this, [this] { Q_EMIT assetsChanged(); });
        return;
    } else if (name == "gradients" || name == "refresh") {
        if (name == "gradients") m_assets.saveGradients(value.toList());
        Q_EMIT assetsChanged();
        return;
    } else {
        if (name == "copy" || name == "cut") {
            if (m_selection.isEmpty()) return;
            QGuiApplication::clipboard()->setText(selectionXml());
            if (name == "copy") return;
        }
        remember(name == "move" ? name : QString());
        if (name == "remove" || name == "cut" || name == "missing")
            removeItems(name == "missing");
        else if (name == "align")
            align(value.toString());
        else if (name == "arrange")
            arrange(value.toString());
        else if (name == "z" && m_selection.size() == 1) {
            auto &index = m_selection.first();
            const int z = value.toInt();
            auto item = m_doc.items.takeAt(index);
            item["z"] = z;
            const auto pos =
                std::upper_bound(m_doc.items.cbegin(), m_doc.items.cend(), z, [](int level, const QVariantMap &v) { return level < v.value("z").toDouble(); });
            index = int(pos - m_doc.items.cbegin());
            m_doc.items.insert(index, std::move(item));
        } else if (name == "move") {
            const auto delta = value.toPointF();
            for (int index : m_selection) {
                auto &v = m_doc.items[index];
                v["x"] = v["x"].toDouble() + delta.x();
                v["y"] = v["y"].toDouble() + delta.y();
            }
        }
    }
    Q_EMIT changed();
}

QUrl TitleEditor::preview(int width)
{
    return m_assets.render(m_doc.xml(false, true).toString(), qBound(64, width, 3840));
}

bool TitleEditor::load(const QString &file)
{
    const auto path = TitleAssets::localPath(file);
    QDomDocument source;
    TitleDocument next(m_doc.size, m_doc.duration);
    if (!Xml::docContentFromFile(source, path, false) || !next.load(source, QFileInfo(path).absolutePath())) {
        Q_EMIT warning(i18n("Cannot open %1", path));
        return false;
    }
    remember();
    m_doc = std::move(next);
    select(-1);
    return true;
}

bool TitleEditor::save(const QString &file, bool embed)
{
    const auto path = TitleAssets::localPath(file);
    QSaveFile out(path);
    const auto doc = m_doc.xml(embed);
    if (doc.documentElement().isNull()) {
        Q_EMIT warning(i18n("Cannot embed images. Check that the image files are readable."));
        return false;
    }
    const auto bytes = doc.toByteArray();
    if (!out.open(QIODevice::WriteOnly) || out.write(bytes) != bytes.size() || !out.commit()) {
        Q_EMIT warning(i18n("Cannot save %1. %2", path, out.errorString()));
        return false;
    }
    Q_EMIT assetsChanged();
    return true;
}

QVariantMap TitleEditor::clipPreview(const QVariantMap &fields, bool isTemplate)
{
    if (!isTemplate) return {{"image", m_assets.textPreview(fields)}, {"valid", !fields["text"].toString().isEmpty()}};
    const auto path = TitleAssets::localPath(fields["path"].toString());
    QDomDocument doc;
    if (path.isEmpty() || !Xml::docContentFromFile(doc, path, false) || doc.documentElement().tagName() != "kdenlivetitle")
        return {{"valid", false}, {"message", i18n("Choose a title template with a %s placeholder.")}};
    bool found = false;
    const auto contents = doc.elementsByTagName("content");
    for (int i = 0; i < contents.size(); ++i) {
        auto c = contents.at(i).toElement();
        const auto url = c.attribute("url");
        if (!url.isEmpty() && QDir::isRelativePath(url)) c.setAttribute("url", QFileInfo(path).absoluteDir().absoluteFilePath(url));
        if (c.text().contains("%s")) {
            found = true;
            const auto text = c.text().replace("%s", fields["text"].toString());
            while (!c.firstChild().isNull())
                c.removeChild(c.firstChild());
            c.appendChild(doc.createTextNode(text));
        }
    }
    return {{"valid", found},
            {"image", m_assets.render(doc.toString(), 720, "sample")},
            {"message", found ? QString() : i18n("This template has no %s placeholder. Choose another template to insert text.")}};
}

bool TitleEditor::frameDisplay() const
{
    return WunjoSettings::frametimecode();
}

QString TitleEditor::formatFrame(int frame, int offset) const
{
    if (frameDisplay()) {
        return QString::number(frame);
    }
    const int displayFrame = std::clamp<qint64>(qint64(frame) + offset, 0, std::numeric_limits<int>::max());
    return pCore->timecode().getTimecodeFromFrames(displayFrame);
}

int TitleEditor::parseFrame(const QString &text, int offset) const
{
    const qint64 frame = frameDisplay() ? text.toLongLong() : qint64(pCore->timecode().getFrameCount(text)) - offset;
    return std::clamp<qint64>(frame, 0, std::numeric_limits<int>::max());
}

QString TitleEditor::unicodeInfo(int code) const
{
    QString infoText(i18n("<small>(no character selected)</small>"));
    if (code <= 0) {
        return infoText;
    }

    QString u = QString::number(code, 16);

    if (code < 32 && code != 9 && code != 10 && code != 13) {
        infoText = i18n(
            "Control character. Cannot be inserted/printed. See <a href=\"https://en.wikipedia.org/wiki/Control_character\">Wikipedia:Control_character</a>");
    } else if (u == QLatin1String("a")) {
        infoText = i18n("Line Feed (newline character, \\\\n)");
    } else if (u == QLatin1String("20")) {
        infoText = i18n("Standard space character. (Other space characters: U+00a0, U+2000&#x2013;200b, U+202f)");
    } else if (u == QLatin1String("a0")) {
        infoText = i18n("No-break space. &amp;nbsp; in HTML. See U+2009 and U+0020.");
    } else if (u == QLatin1String("ab") || u == QLatin1String("bb") || u == QLatin1String("2039") || u == QLatin1String("203a")) {
        infoText =
            i18n("<p><strong>&laquo;</strong> (u+00ab, <code>&amp;lfquo;</code> in HTML) and <strong>&raquo;</strong> (u+00bb, <code>&amp;rfquo;</code> in "
                 "HTML) are called Guillemets or angle quotes. Usage in different countries: France (with non-breaking Space 0x00a0), Switzerland, Germany, "
                 "Finland and Sweden.</p><p><strong>&lsaquo;</strong> and <strong>&rsaquo;</strong> (U+2039/203a, <code>&amp;lsaquo;/&amp;rsaquo;</code>) are "
                 "their single quote equivalents.</p><p>See <a href=\"https://en.wikipedia.org/wiki/Guillemets\">Wikipedia:Guillemets</a></p>");
    } else if (u == QLatin1String("2002")) {
        infoText = i18n("En Space (width of an n)");
    } else if (u == QLatin1String("2003")) {
        infoText = i18n("Em Space (width of an m)");
    } else if (u == QLatin1String("2004")) {
        infoText = i18n("Three-Per-Em Space. Width: 1/3 of one <em>em</em>");
    } else if (u == QLatin1String("2005")) {
        infoText = i18n("Four-Per-Em Space. Width: 1/4 of one <em>em</em>");
    } else if (u == QLatin1String("2006")) {
        infoText = i18n("Six-Per-Em Space. Width: 1/6 of one <em>em</em>");
    } else if (u == QLatin1String("2007")) {
        infoText = i18n("Figure space (non-breaking). Width of a digit if digits have fixed width in this font.");
    } else if (u == QLatin1String("2008")) {
        infoText = i18n("Punctuation Space. Width the same as between a punctuation character and the next character.");
    } else if (u == QLatin1String("2009")) {
        infoText = i18n("Thin space, in HTML also &amp;thinsp;. See U+202f and <a "
                        "href=\"https://en.wikipedia.org/wiki/Space_(punctuation)\">Wikipedia:Space_(punctuation)</a>");
    } else if (u == QLatin1String("200a")) {
        infoText = i18n("Hair Space. Thinner than U+2009.");
    } else if (u == QLatin1String("2019")) {
        infoText =
            i18n("Punctuation Apostrophe. Should be used instead of U+0027. See <a href=\"https://en.wikipedia.org/wiki/Apostrophe\">Wikipedia:Apostrophe</a>");
    } else if (u == QLatin1String("2013")) {
        infoText = i18n("<p>An en Dash (dash of the width of an n).</p><p>Usage examples: In English language for value ranges (1878&#x2013;1903), for "
                        "relationships/connections (Zurich&#x2013;Dublin). In the German language it is also used (with spaces!) for showing thoughts: "
                        "&ldquo;Es war &#x2013; wie immer in den Ferien &#x2013; ein regnerischer Tag.</p> <p>See <a "
                        "href=\"https://en.wikipedia.org/wiki/Dash\">Wikipedia:Dash</a></p>");
    } else if (u == QLatin1String("2014")) {
        infoText = i18n("<p>An em Dash (dash of the width of an m).</p><p>Usage examples: In English language to mark&#x2014;like here&#x2014;thoughts. "
                        "Traditionally without spaces. </p><p>See <a href=\"https://en.wikipedia.org/wiki/Dash\">Wikipedia:Dash</a></p>");
    } else if (u == QLatin1String("202f")) {
        infoText = i18n("<p>Narrow no-break space. Has the same width as U+2009.</p><p>Usage: For units (spaces are marked with U+2423, &#x2423;): "
                        "230&#x2423;V, &#x2212;21&#x2423;&deg;C, 50&#x2423;lb, <em>but</em> 90&deg; (no space). In German for abbreviations (like: "
                        "i.&#x202f;d.&#x202f;R. instead of i.&#xa0;d.&#xa0;R. with U+00a0).</p><p>See <a "
                        "href=\"https://de.wikipedia.org/wiki/Schmales_Leerzeichen\">Wikipedia:de:Schmales_Leerzeichen</a></p>");
    } else if (u == QLatin1String("2026")) {
        infoText = i18n("Ellipsis: If text has been left o&#x2026; See <a href=\"https://en.wikipedia.org/wiki/Ellipsis\">Wikipedia:Ellipsis</a>");
    } else if (u == QLatin1String("2212")) {
        infoText = i18n("Minus sign. For numbers: &#x2212;42");
    } else if (u == QLatin1String("2423")) {
        infoText = i18n("Open box; stands for a space.");
    } else if (u == QLatin1String("2669")) {
        infoText = i18n("Quarter note (Am.) or crochet (Brit.). See <a href=\"https://en.wikipedia.org/wiki/Quarter_note\">Wikipedia:Quarter_note</a>");
    } else if (u == QLatin1String("266a") || u == QLatin1String("266b")) {
        infoText = i18n("Eighth note (Am.) or quaver (Brit.). Half as long as a quarter note (U+2669). See <a "
                        "href=\"https://en.wikipedia.org/wiki/Eighth_note\">Wikipedia:Eighth_note</a>");
    } else if (u == QLatin1String("266c")) {
        infoText = i18n("Sixteenth note (Am.) or semiquaver (Brit.). Half as long as an eighth note (U+266a). See <a "
                        "href=\"https://en.wikipedia.org/wiki/Sixteenth_note\">Wikipedia:Sixteenth_note</a>");
    } else if (u == QLatin1String("1d162")) {
        infoText = i18n("Thirty-second note (Am.) or demisemiquaver (Brit.). Half as long as a sixteenth note (U+266b). See <a "
                        "href=\"https://en.wikipedia.org/wiki/Thirty-second_note\">Wikipedia:Thirty-second_note</a>");
    } else {
        infoText = i18n("<small>No additional information available for this character.</small>");
    }

    return infoText;
}
