/*
    SPDX-FileCopyrightText: 2023 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "managesubtitles.h"

#include "bin/model/subtitlemodel.hpp"
#include "core.h"
#include "doc/wunjodoc.h"
#include "subtitlestyleedit.h"
#include "timeline2/view/timelinecontroller.h"

#include <KLocalizedString>
#include <QEventLoop>
#include <QFileInfo>
#include <QJsonArray>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QSaveFile>
#include <QScopeGuard>
#include <QTemporaryFile>
#include <QUrl>
#include <QWidget>
#include <algorithm>

namespace {
constexpr int globalStyles = -1;
constexpr int maxLayer = 50;

QVariantMap detail(const QString &name, const QVariant &value)
{
    return {{QStringLiteral("name"), name}, {QStringLiteral("value"), value},
            {QStringLiteral("swatch"), value.metaType() == QMetaType::fromType<QColor>()}};
}

QString alignmentName(int alignment)
{
    const QStringList names{i18n("Bottom Left"), i18n("Bottom"), i18n("Bottom Right"), i18n("Left"), i18n("Center"), i18n("Right"),
                            i18n("Top Left"), i18n("Top"), i18n("Top Right")};
    return names.value(alignment - 1);
}

QString borderName(int border)
{
    switch (border) {
    case 1: return i18n("Default");
    case 3: return i18n("Box as Border");
    case 4: return i18n("Box as Shadow");
    default: return QString::number(border);
    }
}

QVariantList styleDetails(const SubtitleStyle &style)
{
    const auto yesNo = [](bool value) { return value ? i18n("Yes") : i18n("No"); };
    return {detail(i18n("Font family"), style.fontName()), detail(i18n("Font size"), style.fontSize()),
            detail(i18n("Bold"), yesNo(style.bold())), detail(i18n("Italic"), yesNo(style.italic())),
            detail(i18n("Underline"), yesNo(style.underline())), detail(i18n("Strikeout"), yesNo(style.strikeOut())),
            detail(i18n("Primary color"), style.primaryColour()), detail(i18n("Secondary color"), style.secondaryColour()),
            detail(i18n("Outline color"), style.outlineColour()), detail(i18n("Background color"), style.backColour()),
            detail(i18n("Outline"), style.outline()), detail(i18n("Shadow"), style.shadow()),
            detail(i18n("Alignment"), alignmentName(style.alignment())), detail(i18n("Border style"), borderName(style.borderStyle())),
            detail(i18n("Horizontal scale"), style.scaleX()), detail(i18n("Vertical scale"), style.scaleY()),
            detail(i18n("Spacing"), style.spacing()), detail(i18n("Angle"), style.angle()),
            detail(i18n("Left margin"), style.marginL()), detail(i18n("Right margin"), style.marginR()),
            detail(i18n("Vertical margin"), style.marginV()), detail(i18n("Encoding"), style.encoding())};
}

QString uniqueStyleName(const std::map<QString, SubtitleStyle> &styles, const QString &base)
{
    int suffix = 1;
    QString candidate;
    do {
        candidate = QStringLiteral("%1 %2").arg(base).arg(suffix++);
    } while (styles.contains(candidate));
    return candidate;
}
} // namespace

ManageSubtitles::ManageSubtitles(std::shared_ptr<SubtitleModel> model, TimelineController *controller, int activeFile, QWidget *parent)
    : m_model(std::move(model))
    , m_controller(controller)
    , m_parent(parent)
    , m_activeFile(activeFile)
{
    const auto files = m_model->getSubtitlesList();
    if (!files.isEmpty() && fileRow(activeFile) < 0) {
        selectFile(files.firstKey().first);
    }
}

void ManageSubtitles::exec(int initialPage)
{
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ManageSubtitlesDialog"));
    const std::unique_ptr<QObject> object(component.createWithInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)},
                                                                                 {QStringLiteral("initialPage"), initialPage}}));
    m_window = qobject_cast<QQuickWindow *>(object.get());
    if (!m_window) {
        qWarning().noquote() << component.errorString();
        return;
    }
    auto *owner = m_parent ? m_parent->window()->windowHandle() : nullptr;
    m_window->setTransientParent(owner);
    m_window->setModality(owner ? Qt::WindowModal : Qt::ApplicationModal);
    if (owner) {
        m_window->setScreen(owner->screen());
        m_window->setPosition(owner->geometry().center() - QPoint(m_window->width() / 2, m_window->height() / 2));
        connect(owner, &QObject::destroyed, m_window, &QWindow::close);
    }
    if (auto *project = pCore->currentDoc()) {
        connect(project, &QObject::destroyed, m_window, &QWindow::close);
    }
    QEventLoop loop;
    connect(m_window, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    m_window->show();
    m_window->requestActivate();
    if (m_window->isVisible()) {
        loop.exec();
    }
}

QUrl ManageSubtitles::exportFolder() const
{
    const auto *project = pCore->currentDoc();
    const QString path = project ? project->url().toLocalFile() : QString();
    return path.isEmpty() ? QUrl() : QUrl::fromLocalFile(QFileInfo(path).absolutePath());
}

int ManageSubtitles::activeFile() const
{
    return m_activeFile;
}

QVariantList ManageSubtitles::files() const
{
    QVariantList files;
    const auto source = m_model->getSubtitlesList();
    files.reserve(source.size());
    for (auto it = source.cbegin(); it != source.cend(); ++it) {
        files.append(QVariantMap{{QStringLiteral("id"), it.key().first}, {QStringLiteral("name"), it.key().second},
                                 {QStringLiteral("path"), it.value()}});
    }
    return files;
}

QVariantList ManageSubtitles::layers() const
{
    const int layerCount = m_model->getMaxLayer() + 1;
    QList<QVariantList> events(layerCount);
    const double fps = pCore->getCurrentFps();
    const auto timecode = pCore->timecode();
    const auto subtitles = m_model->getAllSubtitles();
    for (const auto &[key, event] : subtitles) {
        if (key.first >= 0 && key.first < layerCount) {
            events[key.first].append(QVariantMap{{QStringLiteral("start"), timecode.getTimecodeFromFrames(key.second.frames(fps))},
                                                  {QStringLiteral("end"), timecode.getTimecodeFromFrames(event.endTime().frames(fps))},
                                                  {QStringLiteral("style"), event.styleName()}, {QStringLiteral("text"), event.text()}});
        }
    }
    QVariantList result;
    for (int layer = 0; layer < layerCount; ++layer) {
        result.append(QVariantMap{{QStringLiteral("id"), layer}, {QStringLiteral("name"), i18n("Layer %1", layer)},
                                  {QStringLiteral("count"), i18np("%1 event", "%1 events", events[layer].size())},
                                  {QStringLiteral("style"), m_model->getLayerDefaultStyle(layer)}, {QStringLiteral("events"), std::move(events[layer])}});
    }
    return result;
}

QVariantList ManageSubtitles::info() const
{
    QVariantList result;
    for (const auto &[key, value] : m_model->scriptInfo()) {
        result.append(detail(key, value));
    }
    return result;
}

QStringList ManageSubtitles::localStyleNames() const
{
    QStringList result;
    for (const auto &[name, style] : m_model->getAllSubtitleStyles()) {
        result.append(name);
    }
    return result;
}

QVariantList ManageSubtitles::styles(bool global) const
{
    QVariantList result;
    for (const auto &[name, style] : m_model->getAllSubtitleStyles(global)) {
        result.append(QVariantMap{{QStringLiteral("name"), name}, {QStringLiteral("font"), style.fontName()},
                                  {QStringLiteral("size"), style.fontSize()}});
    }
    return result;
}

QVariantList ManageSubtitles::styleProperties(const QString &name, bool global) const
{
    const auto &styles = m_model->getAllSubtitleStyles(global);
    const auto style = styles.find(name);
    return style != styles.end() ? styleDetails(style->second) : QVariantList{};
}

int ManageSubtitles::fileRow(int id) const
{
    const auto files = m_model->getSubtitlesList();
    int row = 0;
    for (auto it = files.cbegin(); it != files.cend(); ++it, ++row) {
        if (it.key().first == id) {
            return row;
        }
    }
    return -1;
}

void ManageSubtitles::selectFile(int id)
{
    const int row = fileRow(id);
    if (m_controller && row >= 0 && m_activeFile != id) {
        m_controller->subtitlesMenuActivated(row);
        m_activeFile = id;
        Q_EMIT changed();
    }
}

void ManageSubtitles::addFile(const QString &name, int duplicate)
{
    if (!m_controller || (duplicate >= 0 && fileRow(duplicate) < 0)) {
        return;
    }
    m_model->createNewSubtitle(name, duplicate);
    const auto files = m_model->getSubtitlesList();
    selectFile(files.lastKey().first);
}

void ManageSubtitles::createFile(int duplicate)
{
    addFile({}, duplicate);
}

void ManageSubtitles::renameFile(int id, const QString &name)
{
    const QString trimmed = name.trimmed();
    if (m_controller && !trimmed.isEmpty() && fileRow(id) >= 0) {
        m_model->updateModelName(id, trimmed);
        m_controller->refreshSubtitlesComboIndex();
        Q_EMIT changed();
    }
}

void ManageSubtitles::deleteFile(int id)
{
    const auto files = m_model->getSubtitlesList();
    const int row = fileRow(id);
    if (!m_controller || row < 0 || files.size() <= 1) {
        return;
    }
    if (m_activeFile == id) {
        const auto keys = files.keys();
        selectFile(keys.at(row + 1 < keys.size() ? row + 1 : row - 1).first);
    }
    if (m_model->deleteSubtitle(id)) {
        m_controller->subtitlesMenuActivated(fileRow(m_activeFile));
        Q_EMIT changed();
    }
}

int ManageSubtitles::createLayer(int duplicate)
{
    if (m_model->getMaxLayer() >= maxLayer || duplicate > m_model->getMaxLayer()) {
        return -1;
    }
    m_model->requestCreateLayer(duplicate);
    Q_EMIT changed();
    return m_model->getMaxLayer();
}

void ManageSubtitles::deleteLayer(int layer)
{
    if (layer >= 0 && layer <= m_model->getMaxLayer() && m_model->getMaxLayer() > 0) {
        m_model->requestDeleteLayer(layer);
        Q_EMIT changed();
    }
}

void ManageSubtitles::setLayerStyle(int layer, const QString &style)
{
    if (layer >= 0 && layer <= m_model->getMaxLayer() && m_model->getAllSubtitleStyles().contains(style)) {
        m_model->setLayerDefaultStyle(layer, style);
        Q_EMIT m_model->modelChanged();
        Q_EMIT changed();
    }
}

QString ManageSubtitles::editStyle(const QString &name, bool global)
{
    const auto &styles = m_model->getAllSubtitleStyles(global);
    if (!name.isEmpty() && !styles.contains(name)) {
        return {};
    }
    QString editedName = name;
    bool accepted = false;
    const auto style = SubtitleStyleEdit::getStyle(m_parent, name.isEmpty() ? SubtitleStyle() : styles.at(name), editedName, m_model, global, &accepted,
                                                   m_window);
    if (accepted && m_controller) {
        m_model->setSubtitleStyle(editedName, style, global);
        Q_EMIT changed();
        return editedName;
    }
    return {};
}

QString ManageSubtitles::duplicateStyle(const QString &name, bool global)
{
    const auto &styles = m_model->getAllSubtitleStyles(global);
    const auto source = styles.find(name);
    if (source == styles.end()) {
        return {};
    }
    const QString copy = uniqueStyleName(styles, i18n("Style"));
    m_model->setSubtitleStyle(copy, source->second, global);
    Q_EMIT changed();
    return copy;
}

bool ManageSubtitles::canDeleteStyle(const QString &name, bool global) const
{
    return (global || name != QLatin1String("Default")) && m_model->getAllSubtitleStyles(global).contains(name);
}

void ManageSubtitles::deleteStyle(const QString &name, bool global)
{
    if (canDeleteStyle(name, global)) {
        if (!global) {
            for (int layer = 0; layer <= m_model->getMaxLayer(); ++layer) {
                if (m_model->getLayerDefaultStyle(layer) == name) {
                    m_model->setLayerDefaultStyle(layer, QStringLiteral("Default"));
                }
            }
        }
        m_model->deleteSubtitleStyle(name, global);
        Q_EMIT changed();
    }
}

QString ManageSubtitles::transferLayer(int layer, int destination, bool move)
{
    const int sourceRow = fileRow(m_activeFile);
    const int destinationRow = fileRow(destination);
    if (!m_controller || sourceRow < 0 || destinationRow < 0 || destination == m_activeFile || m_model->isLocked()
        || layer < 0 || layer > m_model->getMaxLayer() || (move && m_model->getMaxLayer() == 0)) {
        return i18n("The selected layer cannot be transferred to this file.");
    }
    const auto sourceStyles = m_model->getAllSubtitleStyles();
    const QString defaultStyle = m_model->getLayerDefaultStyle(layer);
    const auto events = m_model->getAllSubtitles();
    {
        m_controller->subtitlesMenuActivated(destinationRow);
        const auto restore = qScopeGuard([this, sourceRow] { m_controller->subtitlesMenuActivated(sourceRow); });
        if (m_model->getMaxLayer() >= maxLayer) {
            return i18n("The destination file already has the maximum number of layers.");
        }
        const int newLayer = m_model->getMaxLayer() + 1;
        m_model->createLayer(newLayer);
        QMap<QString, QString> mappedStyles;
        QStringList addedStyles;
        const auto resolveStyle = [&](const QString &name) {
            if (mappedStyles.contains(name)) {
                return mappedStyles.value(name);
            }
            const auto source = sourceStyles.find(name);
            const auto &styles = m_model->getAllSubtitleStyles();
            QString target = name;
            if (source == sourceStyles.end()) {
                target = QStringLiteral("Default");
            } else if (const auto existing = styles.find(name); existing == styles.end()) {
                m_model->setSubtitleStyle(name, source->second, false, false);
                addedStyles.append(name);
            } else if (source->second.toString(name) != existing->second.toString(name)) {
                target = uniqueStyleName(styles, name);
                m_model->setSubtitleStyle(target, source->second, false, false);
                addedStyles.append(target);
            }
            mappedStyles.insert(name, target);
            return target;
        };
        m_model->setLayerDefaultStyle(newLayer, resolveStyle(defaultStyle));
        for (const auto &[key, event] : events) {
            if (key.first == layer) {
                auto copy = event;
                copy.setStyleName(resolveStyle(event.styleName()));
                Fun undo = [] { return true; };
                Fun redo = [] { return true; };
                if (!m_model->addSubtitle({newLayer, key.second}, copy, undo, redo, false)) {
                    m_model->deleteLayer(newLayer);
                    for (const auto &name : std::as_const(addedStyles)) {
                        m_model->deleteSubtitleStyle(name);
                    }
                    return i18n("The layer could not be copied. The source layer is unchanged.");
                }
            }
        }
        Q_EMIT m_model->modelChanged();
    }
    if (move) {
        m_model->requestDeleteLayer(layer);
    }
    Q_EMIT changed();
    return {};
}

QString ManageSubtitles::transferStyle(const QString &name, bool global, int destination, bool move)
{
    const bool toGlobal = destination == globalStyles;
    const int destinationRow = toGlobal ? -1 : fileRow(destination);
    const bool sameCollection = global == toGlobal && (global || destination == m_activeFile);
    const auto &styles = m_model->getAllSubtitleStyles(global);
    if (!m_controller || (!toGlobal && destinationRow < 0) || sameCollection || !styles.contains(name) || (move && !canDeleteStyle(name, global))) {
        return i18n("The selected style cannot be transferred to this collection.");
    }
    const auto style = styles.at(name);
    const bool switchFile = !toGlobal && destination != m_activeFile;
    const int sourceRow = fileRow(m_activeFile);
    if (switchFile) {
        m_controller->subtitlesMenuActivated(destinationRow);
    }
    const auto &destinationStyles = m_model->getAllSubtitleStyles(toGlobal);
    const QString target = destinationStyles.contains(name) ? uniqueStyleName(destinationStyles, name) : name;
    m_model->setSubtitleStyle(target, style, toGlobal);
    if (switchFile) {
        m_controller->subtitlesMenuActivated(sourceRow);
    }
    if (move) {
        deleteStyle(name, global);
    } else {
        Q_EMIT changed();
    }
    return {};
}

void ManageSubtitles::importFile()
{
    if (m_controller) {
        const int active = m_controller->importSubtitleFromDialog({}, true, m_window);
        if (active >= 0) {
            m_activeFile = active;
            Q_EMIT changed();
        }
    }
}

QString ManageSubtitles::exportFile(const QUrl &url, bool ass)
{
    QString path = url.toLocalFile();
    if (path.isEmpty()) {
        return i18n("Select a local subtitle file.");
    }
    const QString extension = ass ? QStringLiteral(".ass") : QStringLiteral(".srt");
    if (!path.endsWith(extension, Qt::CaseInsensitive)) {
        path += extension;
    }
    const QString error = i18n("Cannot write to file %1", path);
    const QFileInfo info(path);
    QTemporaryFile subtitle(info.absolutePath() + QStringLiteral("/.subtitles-XXXXXX") + extension);
    if (!subtitle.open()) {
        return error;
    }
    subtitle.close();
    const int entries = m_model->saveSubtitleData(m_model->toJson(), subtitle.fileName());
    if ((!ass && entries <= 0) || !subtitle.open() || subtitle.size() == 0) {
        return error;
    }
    QSaveFile output(path);
    if (!output.open(QIODevice::WriteOnly)) {
        return error;
    }
    while (!subtitle.atEnd()) {
        const QByteArray data = subtitle.read(64 * 1024);
        if (data.isEmpty() || output.write(data) != data.size()) {
            return error;
        }
    }
    return output.commit() ? QString() : error;
}
