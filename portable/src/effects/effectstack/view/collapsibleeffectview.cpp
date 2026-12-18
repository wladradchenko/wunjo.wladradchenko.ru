/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "collapsibleeffectview.hpp"
#include "assets/stackitem.hpp"
#include "assets/assetlist/view/assetlistwidget.hpp"
#include "assets/keyframes/view/keyframeview.hpp"
#include "assets/view/assetparameterview.hpp"

#include "assets/view/widgets/keyframecontainer.hpp"
#include "core.h"
#include "effects/effectsrepository.hpp"
#include "effects/effectstack/model/effectitemmodel.hpp"
#include "filefilter.h"
#include "wunjosettings.h"
#include "monitor/monitor.h"
#include "utils/qstringutils.h"

#include <QStandardPaths>

#include <KDualAction>
#include <KLocalizedString>
#include "stackdialog.hpp"
#include <KRecentDirs>

CollapsibleEffectView::CollapsibleEffectView(const QString &effectName, const std::shared_ptr<EffectItemModel> &effectModel, QSize frameSize, QObject *parent)
    : StackItem(parent)
    , m_view(new AssetParameterView(this))
    , m_model(effectModel)
{
    const QString effectId = effectModel->getAssetId();
    m_isMovable = effectId != QLatin1String("speed");
    m_collapse = new KDualAction(i18n("Collapse Effect"), i18n("Expand Effect"), this);
    m_collapse->setActiveIcon(QIcon::fromTheme(QStringLiteral("arrow-right")));
    m_collapse->setActive(m_model->isCollapsed());
    connect(m_collapse, &KDualAction::activeChanged, this, &CollapsibleEffectView::slotSwitch);
    if (effectModel->rowCount() == 0) {
        m_collapse->setInactiveIcon(QIcon::fromTheme(QStringLiteral("tools-wizard")));
        m_collapse->setEnabled(false);
    } else {
        m_collapse->setInactiveIcon(QIcon::fromTheme(QStringLiteral("arrow-down")));
    }

    m_keyframesButton = new KDualAction(i18n("Hide Keyframes"), i18n("Show Keyframes"), this);
    m_keyframesButton->setWhatsThis(xi18nc("@info:whatsthis", "Turns the display of the keyframe ruler on."));
    m_keyframesButton->setActiveIcon(QIcon::fromTheme(QStringLiteral("keyframe-disable")));
    m_keyframesButton->setInactiveIcon(QIcon::fromTheme(QStringLiteral("keyframe")));
    connect(m_keyframesButton, &KDualAction::activeChangedByUser, this, &CollapsibleEffectView::slotHideKeyframes);
    connect(m_model.get(), &AssetParameterModel::hideKeyframesChange, this, &CollapsibleEffectView::enableHideKeyframes);

    // Enable button
    m_enabledButton = new KDualAction(i18n("Disable Effect"), i18n("Enable Effect"), this);
    m_enabledButton->setWhatsThis(xi18nc("@info:whatsthis", "Enables the effect. Useful to compare before and after settings."));
    m_enabledButton->setActiveIcon(QIcon::fromTheme(QStringLiteral("hint")));
    m_enabledButton->setInactiveIcon(QIcon::fromTheme(QStringLiteral("visibility")));
    connect(m_model.get(), &AssetParameterModel::enabledChange, this, &CollapsibleEffectView::enableView);
    if (!effectModel->isAssetEnabled()) {
        if (WunjoSettings::disable_effect_parameters()) {
            m_view->setEnabled(false);
        }
        m_enabledButton->setActive(true);
    } else {
        m_enabledButton->setActive(false);
    }
    connect(m_enabledButton, &KDualAction::activeChangedByUser, this, &CollapsibleEffectView::slotDisable);

    connect(m_model.get(), &AssetParameterModel::showEffectZone, this, [this](ObjectId id, QPair<int, int> inOut, bool checked) {
        m_inOutButton->setChecked(checked);
        slotSwitch(m_collapse->isActive());
        if (checked) {
            displayZone(inOut);
            const int trimIn = pCore->getItemIn(id);
            // Remove clip in offset for display in timeline
            inOut.first -= trimIn;
            inOut.second -= trimIn;
        }
        Q_EMIT showEffectZone(id, inOut, checked);
    });

    m_inOutButton = new QAction(QIcon::fromTheme(QStringLiteral("zoom-fit-width")), i18n("Use effect zone"), this);
    m_inOutButton->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the display of the effect zone."));
    m_inOutButton->setCheckable(true);
    m_inOutButton->setChecked(m_model->hasForcedInOut());
    const bool displayBuiltInEffect = WunjoSettings::enableBuiltInEffects() && m_model->isBuiltIn();
    connect(m_inOutButton, &QAction::triggered, this, &CollapsibleEffectView::switchInOut);

    const std::shared_ptr<AssetParameterModel> effectParamModel = std::static_pointer_cast<AssetParameterModel>(effectModel);
    m_view->setModel(effectParamModel, frameSize);
    connect(m_view, &AssetParameterView::seekToPos, this, &CollapsibleEffectView::seekToPos);
    connect(m_view, &AssetParameterView::activateEffect, this, [this]() {
        if (!m_isActive || !m_model->isAssetEnabled()) {
            // Activate effect if not already active
            Q_EMIT activateEffect(m_model->row());
        }
    });

    if (effectModel->rowCount() == 0) {
        // Effect has no parameter
        m_view->setVisible(false);
    }

    connect(this, &CollapsibleEffectView::refresh, m_view, &AssetParameterView::slotRefresh);

    if (!effectParamModel->hasMoreThanOneKeyframe()) {
        // No keyframe or only one, allow hiding
        bool hideByDefault = effectParamModel->data(effectParamModel->index(0, 0), AssetParameterModel::HideKeyframesFirstRole).toBool();
        if (hideByDefault && m_model->keyframesHiddenUnset()) {
            m_model->setKeyframesHidden(true);
        }
    }

    if (m_model->isKeyframesHidden()) {
        m_view->toggleKeyframes(false);
        m_keyframesButton->setActive(true);
    }
    load(QStringLiteral("EffectHeader"), {
        {QStringLiteral("label"), effectName},
        {QStringLiteral("builtIn"), displayBuiltInEffect},
        {QStringLiteral("movable"), m_isMovable && !displayBuiltInEffect},
        {QStringLiteral("collapsible"), effectModel->rowCount() > 0},
        {QStringLiteral("collapsed"), m_collapse->isActive()},
        {QStringLiteral("disabled"), m_enabledButton->isActive()},
        {QStringLiteral("hiddenKeys"), m_keyframesButton->isActive()},
        {QStringLiteral("parameters"), QVariant::fromValue(m_view)},
        {QStringLiteral("zone"), QVariant::fromValue(m_inOutButton)},
    });
    if (m_inOutButton->isChecked()) {
        displayZone(m_model->getInOut());
    }
    updateGroupedInstances();
    connect(this, &StackItem::command, this, [this, displayBuiltInEffect](const QString &action, const QVariant &value) {
        if (action == "hover") {
            pCore->setWidgetKeyBinding(value.toBool() ? i18nc("@info:status", "<b>Drag</b> effect to another timeline clip, track or project clip to copy it. <b>Alt Drag</b> to copy it to a single item in a group.") : QString());
        } else if (action == "zoneIn" || action == "zoneOut") {
            updateEffectZone(action == "zoneIn", value.toInt());
        } else if (action == "region") {
            const auto url = value.toUrl();
            KRecentDirs::add(QStringLiteral(":WunjoClipFolder"), url.adjusted(QUrl::RemoveFilename).toLocalFile());
            Q_EMIT createRegion(m_model->row(), url);
        } else if (action == QLatin1String("collapse")) {
            m_collapse->trigger();
        } else if (action == QLatin1String("all")) {
            Q_EMIT collapseAllEffects(!isCollapsed());
        } else if (action == QLatin1String("active")) {
            Q_EMIT activateEffect(m_model->row());
        } else if (action == QLatin1String("drag")) {
            Q_EMIT dragRequested(value.toBool());
        } else if (action == QLatin1String("keys")) {
            m_keyframesButton->trigger();
        } else if (action == QLatin1String("toggle")) {
            m_enabledButton->trigger();
        } else if (action == QLatin1String("info")) {
            const auto id = m_model->getAssetId();
            pCore->openDocumentationLink(QUrl(AssetListWidget::buildLink(id, EffectsRepository::get()->getType(id))));
        } else if (action == QLatin1String("up")) {
            slotEffectUp();
        } else if (action == QLatin1String("down")) {
            slotEffectDown();
        } else if (action == QLatin1String("delete")) {
            if (displayBuiltInEffect) {
                slotResetEffect();
            } else {
                slotDeleteEffect();
            }
        }
    });
    connect(m_keyframesButton, &KDualAction::activeChanged, this, [this](bool active) { setField("hiddenKeys", active); });
    connect(m_enabledButton, &KDualAction::activeChanged, this, [this](bool active) { setField("disabled", active); });
    connect(m_view, &AssetParameterView::saveEffect, this, [this] { slotSaveEffect(); });
    if (displayBuiltInEffect) {
        connect(m_model.get(), &AssetParameterModel::enabledChange, this, [this](bool enable) {
            if (m_model->isAssetEnabled() != enable) {
                m_model->setAssetEnabled(enable, false);
                pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(needsMonitorEffectScene());
            }
            // Update asset names
            Q_EMIT effectNamesUpdated();
        });
        if (effectId == QLatin1String("qtblend")) {
            connect(pCore.get(), &Core::enableBuildInTransform, this, &CollapsibleEffectView::enableAndExpand, Qt::QueuedConnection);
        }
    }

}

CollapsibleEffectView::~CollapsibleEffectView()
{
    if (m_inOutButton->isChecked()) {
        // clear effects zone
        Q_EMIT showEffectZone(m_model->getOwnerId(), {0, 0}, false);
    }
}

void CollapsibleEffectView::updateGroupedInstances()
{
    int groupedInstances = 0;
    if (WunjoSettings::applyEffectParamsToGroup()) {
        groupedInstances = pCore->getAssetGroupedInstance(m_model->getOwnerId(), m_model->getAssetId());
    }
    setField("instances", groupedInstances);
}

void CollapsibleEffectView::slotCreateGroup()
{
    Q_EMIT createGroup(m_model);
}

void CollapsibleEffectView::slotCreateRegion()
{
    auto dialogFilter = FileFilter::Builder().setCategories({FileFilter::AllSupported, FileFilter::All}).toQFilter();
    QString clipFolder = KRecentDirs::dir(QStringLiteral(":WunjoClipFolder"));
    if (clipFolder.isEmpty()) {
        clipFolder = QDir::homePath();
    }
    if (!QFileInfo::exists(clipFolder)) {
        clipFolder = QStandardPaths::writableLocation(QStandardPaths::MoviesLocation);
    }
    setField("regionFolder", QUrl::fromLocalFile(clipFolder));
    setField("regionFilters", dialogFilter.split(QStringLiteral(";;")));
    setField("choosingRegion", true);
}

void CollapsibleEffectView::slotUnGroup()
{
    Q_EMIT unGroup(this);
}

bool CollapsibleEffectView::isActive() const
{
    return m_isActive;
}

void CollapsibleEffectView::slotActivateEffect(bool active)
{
    m_isActive = active;
    setField("active", active);
    bool outside = !active;
    if (active) {
        pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(needsMonitorEffectScene());
        if (m_view->keyframesAllowed()) {
            outside = !pCore->itemContainsPos(m_model->getOwnerId(), pCore->getMonitor(m_model->monitorId)->position());
        }
    }
    Q_EMIT m_view->initKeyframeView(active, outside);
    if (m_inOutButton->isChecked()) {
        QPair<int, int> inOut = m_model->getInOut();
        int trimIn = pCore->getItemIn(m_model->getOwnerId());
        inOut.first -= trimIn;
        inOut.second -= trimIn;
        Q_EMIT showEffectZone(m_model->getOwnerId(), inOut, true);
    } else {
        Q_EMIT showEffectZone(m_model->getOwnerId(), {0, 0}, false);
    }
}

void CollapsibleEffectView::slotDisable(bool disable)
{
    QString effectId = m_model->getAssetId();
    QString effectName = EffectsRepository::get()->getName(effectId);
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    std::static_pointer_cast<AbstractEffectItem>(m_model)->markEnabled(!disable, undo, redo, false);
    if (WunjoSettings::applyEffectParamsToGroup()) {
        pCore->applyEffectDisableToGroup(m_model->getOwnerId(), effectId, disable, undo, redo);
    }
    redo();
    pCore->pushUndo(undo, redo, disable ? i18n("Disable %1", effectName) : i18n("Enable %1", effectName));
    pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(needsMonitorEffectScene());
    if (!disable) {
        disable = !pCore->itemContainsPos(m_model->getOwnerId(), pCore->getMonitor(m_model->monitorId)->position());
    }
    Q_EMIT m_view->initKeyframeView(!disable, disable);
    Q_EMIT activateEffect(m_model->row());
}

void CollapsibleEffectView::updateScene()
{
    pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(needsMonitorEffectScene());
    bool contains = pCore->itemContainsPos(m_model->getOwnerId(), pCore->getMonitor(m_model->monitorId)->position());
    Q_EMIT m_view->initKeyframeView(m_model->isAssetEnabled(), !contains);
}

void CollapsibleEffectView::slotDeleteEffect()
{
    Q_EMIT deleteEffect(m_model);
}

void CollapsibleEffectView::slotEffectUp()
{
    Q_EMIT moveEffect(qMax(0, m_model->row() - 1), m_model);
}

void CollapsibleEffectView::slotEffectDown()
{
    Q_EMIT moveEffect(m_model->row() + 2, m_model);
}

void CollapsibleEffectView::slotSaveEffect(const QString title, const QString description)
{
    auto *owner = ownerWindow();
    const auto entry = StackDialog::edit(owner, StackDialog::Form::Effect, {title, description});
    if (!entry) {
        return;
    }
    const QString name = entry->name;
    const QString path = StackDialog::effectPath(owner, name);
    if (path.isEmpty()) {
        return;
    }
    QDomDocument doc;
    // Get base effect xml
    QString effectId = m_model->getAssetId();
    QDomElement effect = EffectsRepository::get()->getXml(effectId).cloneNode(true).toElement();
    // Adjust param values
    QVector<QPair<QString, QVariant>> currentValues = m_model->getAllParameters();
    QMap<QString, QString> values;
    for (const auto &param : std::as_const(currentValues)) {
        values.insert(param.first, param.second.toString());
    }
    QDomNodeList params = effect.elementsByTagName("parameter");
    for (int i = 0; i < params.count(); ++i) {
        const QString paramName = params.item(i).toElement().attribute("name");
        const QString paramType = params.item(i).toElement().attribute("type");
        if (paramType == QLatin1String("fixed") || !values.contains(paramName)) {
            continue;
        }
        if (paramType == QLatin1String("multiswitch")) {
            // Multiswitch param value is not updated on change, go fetch real value now
            QString val = m_model->getParamFromName(paramName).toString();
            params.item(i).toElement().setAttribute(QStringLiteral("value"), val);
            continue;
        }
        params.item(i).toElement().setAttribute(QStringLiteral("value"), values.value(paramName));
    }
    doc.appendChild(doc.importNode(effect, true));
    effect = doc.firstChild().toElement();
    effect.removeAttribute(QStringLiteral("wunjo_ix"));
    QString namedId = name;
    QString sourceId = effect.attribute("id");
    // When saving an effect as custom, it might be necessary to keep track of the original
    // effect id as it is sometimes used in Wunjo to trigger special behaviors
    if (sourceId.startsWith(QStringLiteral("fade_to_"))) {
        namedId.prepend(QStringLiteral("fade_to_"));
    } else if (sourceId.startsWith(QStringLiteral("fade_from_"))) {
        namedId.prepend(QStringLiteral("fade_from_"));
    }
    if (sourceId.startsWith(QStringLiteral("fadein"))) {
        namedId.prepend(QStringLiteral("fadein_"));
    }
    if (sourceId.startsWith(QStringLiteral("fadeout"))) {
        namedId.prepend(QStringLiteral("fadeout_"));
    }
    effect.setAttribute(QStringLiteral("id"), namedId);
    if (m_model->isBuiltIn()) {
        effect.setAttribute(QStringLiteral("buildtin"), QStringLiteral("1"));
    }
    effect.setAttribute(QStringLiteral("type"), m_model->isAudio() ? QStringLiteral("customAudio") : QStringLiteral("customVideo"));

    QDomElement effectname = effect.firstChildElement(QStringLiteral("name"));
    effect.removeChild(effectname);
    effectname = doc.createElement(QStringLiteral("name"));
    QDomText nametext = doc.createTextNode(name);
    effectname.appendChild(nametext);
    effect.insertBefore(effectname, QDomNode());
    QDomElement effectprops = effect.firstChildElement(QStringLiteral("properties"));
    effectprops.setAttribute(QStringLiteral("id"), name);
    effectprops.setAttribute(QStringLiteral("type"), QStringLiteral("custom"));

    if (!entry->description.trimmed().isEmpty()) {
        QDomElement root = doc.documentElement();
        QDomElement nodelist = root.firstChildElement("description");
        QDomElement newNodeTag = doc.createElement(QStringLiteral("description"));
        QDomText text = doc.createTextNode(entry->description);
        newNodeTag.appendChild(text);
        if (nodelist.isNull()) {
            root.appendChild(newNodeTag);
        } else {
            root.replaceChild(newNodeTag, nodelist);
        }
    }

    if (StackDialog::saveEffect(owner, path, doc)) {
        Q_EMIT reloadEffect(path);
    }
}

void CollapsibleEffectView::slotResetEffect()
{
    m_view->resetValues();
}

void CollapsibleEffectView::switchCollapsed(int row)
{
    if (row == m_model->row()) {
        m_collapse->setActive(!m_collapse->isActive());
    }
}

void CollapsibleEffectView::slotSwitch(bool collapse)
{
    m_model->setCollapsed(collapse);
    setField("collapsed", collapse);
}

void CollapsibleEffectView::adjustButtons(int ix, int max)
{
    setField("canMoveUp", ix > 0);
    setField("canMoveDown", ix < max - 1);
}

SceneType::MonitorSceneType CollapsibleEffectView::needsMonitorEffectScene() const
{
    if (!m_model->isAssetEnabled() || !m_view) {
        return SceneType::MonitorSceneDefault;
    }
    return m_view->needsMonitorEffectScene();
}

bool CollapsibleEffectView::isMovable() const
{
    return m_isMovable;
}

void CollapsibleEffectView::enableView(bool enabled)
{
    m_enabledButton->setActive(!enabled);
    if (!enabled) {
        if (WunjoSettings::disable_effect_parameters()) {
            m_view->setEnabled(false);
        }
    } else {
        m_view->setEnabled(true);
    }
}

void CollapsibleEffectView::enableHideKeyframes(bool enabled)
{
    m_keyframesButton->setActive(enabled);
    m_view->toggleKeyframes(!enabled);
}

void CollapsibleEffectView::switchInOut(bool checked)
{
    QString effectId = m_model->getAssetId();
    QString effectName = EffectsRepository::get()->getName(effectId);
    QPair<int, int> inOut = m_model->getInOut();
    slotSwitch(m_collapse->isActive());
    if (inOut.first == inOut.second || !checked) {
        ObjectId owner = m_model->getOwnerId();
        switch (owner.type) {
        case WunjoObjectType::BinClip: {
            int lastOut = m_model->filter().get_int("_wunjo_zone_out");
            if (lastOut > 0) {
                int in = m_model->filter().get_int("_wunjo_zone_in");
                inOut = {in, lastOut};
            } else {
                int in = pCore->getItemIn(owner);
                inOut = {in, in + pCore->getItemDuration(owner)};
            }
            break;
        }
        case WunjoObjectType::TimelineTrack:
        case WunjoObjectType::Master: {
            if (!checked) {
                inOut = {0, 0};
            } else {
                int lastOut = m_model->filter().get_int("_wunjo_zone_out");
                if (lastOut > 0) {
                    int in = m_model->filter().get_int("_wunjo_zone_in");
                    inOut = {in, lastOut};
                } else {
                    int in = pCore->getMonitorPosition();
                    inOut = {in, in + pCore->getDurationFromString(WunjoSettings::transition_duration())};
                }
            }
            break;
        }
        case WunjoObjectType::TimelineClip: {
            if (!checked) {
                inOut = {0, 0};
            } else {
                int lastOut = m_model->filter().get_int("_wunjo_zone_out");
                if (lastOut > 0) {
                    int in = m_model->filter().get_int("_wunjo_zone_in");
                    inOut = {in, lastOut};
                } else {
                    int clipIn = pCore->getItemPosition(owner);
                    int clipOut = clipIn + pCore->getItemDuration(owner);
                    int in = pCore->getMonitorPosition();
                    if (in > clipIn && in < clipOut) {
                        // Cursor is inside the clip, set zone from here
                        in = in - clipIn;
                    } else {
                        in = 0;
                    }
                    int out = in + pCore->getDurationFromString(WunjoSettings::transition_duration());
                    out = qBound(in, out, clipOut);
                    inOut = {in, out};
                }
            }
            break;
        }
        default:
            qDebug() << "== UNSUPPORTED ITEM TYPE FOR EFFECT RANGE: " << int(owner.type);
            break;
        }
    }
    qDebug() << "==== SWITCHING IN / OUT: " << inOut.first << "-" << inOut.second;
    if (inOut.first > -1) {
        int trimIn = pCore->getItemIn(m_model->getOwnerId());
        inOut.first += trimIn;
        inOut.second += trimIn;
        m_model->setInOut(effectName, inOut, checked, true);
        displayZone(inOut);
    }
}

void CollapsibleEffectView::updateInOut(QPair<int, int> inOut, bool withUndo)
{
    if (!m_inOutButton->isChecked()) {
        qDebug() << "=== CANNOT UPDATE ZONE ON EFFECT!!!";
        return;
    }
    QString effectId = m_model->getAssetId();
    QString effectName = EffectsRepository::get()->getName(effectId);
    if (inOut.first > -1) {
        int trimIn = 0;
        ObjectId owner = m_model->getOwnerId();
        if (owner.type == WunjoObjectType::TimelineClip) {
            int in = pCore->getItemPosition(owner);
            trimIn = pCore->getItemIn(owner);
            int duration = pCore->getItemDuration(owner);
            inOut.first -= in;
            inOut.second -= in;
            inOut.first = qBound(0, inOut.first, duration);
            inOut.second = qBound(inOut.first, inOut.second, duration);
            inOut.first += trimIn;
            inOut.second += trimIn;
        }
        m_model->setInOut(effectName, inOut, true, withUndo);
        displayZone(inOut);
    }
}

void CollapsibleEffectView::displayZone(const QPair<int, int> &range)
{
    const auto owner = m_model->getOwnerId();
    const int trim = owner.type == WunjoObjectType::TimelineClip ? pCore->getItemIn(owner) : 0;
    setField("zoneStart", range.first - trim);
    setField("zoneEnd", range.second - trim);
}

void CollapsibleEffectView::updateEffectZone(bool start, int frame)
{
    const auto owner = m_model->getOwnerId();
    const bool timelineClip = owner.type == WunjoObjectType::TimelineClip;
    if (frame < 0) {
        frame = owner.type == WunjoObjectType::BinClip ? pCore->getMonitor(Wunjo::ClipMonitor)->position() : pCore->getMonitorPosition();
        if (timelineClip) {
            frame -= pCore->getItemPosition(owner);
        }
    }
    frame = qMax(0, frame);
    if (timelineClip) {
        frame = qMin(frame, pCore->getItemDuration(owner)) + pCore->getItemIn(owner);
    }
    auto range = m_model->getInOut();
    if (start) {
        range.first = qMin(frame, range.second);
    } else {
        range.second = qMax(frame, range.first);
    }
    m_model->setInOut(EffectsRepository::get()->getName(m_model->getAssetId()), range, true, true);
    displayZone(range);
}

void CollapsibleEffectView::slotNextKeyframe()
{
    Q_EMIT m_view->nextKeyframe();
}

void CollapsibleEffectView::slotPreviousKeyframe()
{
    Q_EMIT m_view->previousKeyframe();
}

void CollapsibleEffectView::addRemoveKeyframe()
{
    Q_EMIT m_view->addRemoveKeyframe();
}

void CollapsibleEffectView::slotHideKeyframes(bool hide)
{
    m_model->setKeyframesHidden(hide);
}

void CollapsibleEffectView::sendStandardCommand(int command)
{
    Q_EMIT m_view->sendStandardCommand(command);
}

int CollapsibleEffectView::getEffectRow() const
{
    return m_model->row();
}

const QString CollapsibleEffectView::getAssetId() const
{
    return m_model->getAssetId();
}

void CollapsibleEffectView::enableAndExpand()
{
    if (m_enabledButton->isActive()) {
        m_enabledButton->setActive(false);
        slotDisable(false);
    }
    m_collapse->setActive(false);
    Q_EMIT activateEffect(m_model->row());
}

void CollapsibleEffectView::collapseEffect(bool collapse)
{
    m_collapse->setActive(collapse);
}

bool CollapsibleEffectView::isCollapsed() const
{
    return m_collapse->isActive();
}

bool CollapsibleEffectView::isBuiltIn() const
{
    return m_model->isBuiltIn();
}
