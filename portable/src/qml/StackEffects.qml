// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import org.kde.ki18n
import online.wunjo.make as Wunjo

Column {
    id: effects
    required property var host
    required property var builtins
    property var effectList
    property var rows: []
    property int rowCount: 0
    property int draggedRow: -1
    signal reveal(real top, real bottom)
    spacing: 2
    focus: true

    function revealEffect(row, highlight) {
        forceLayout()
        const index = rows.findIndex(entry => entry.row === row)
        const delegate = cards.itemAt(index)
        if (delegate) {
            reveal(delegate.y, delegate.y + delegate.height)
            if (highlight)
                rows[index].controller?.item?.highlightAdded()
        }
    }

    function navigate(step) {
        if (rows.length) {
            const active = rows.findIndex(entry => entry.controller?.item?.active)
            const next = active < 0 ? 0 : (active + step + rows.length) % rows.length
            host.command("focus", rows[next].row)
        }
    }

    function targetAt(y) {
        for (let i = 0; i < cards.count; ++i) {
            const card = cards.itemAt(i)
            if (card && y < card.y + card.height / 2)
                return { row: rows[i].row, y: card.y }
        }
        return { row: rowCount, y: height }
    }

    Keys.onUpPressed: navigate(-1)
    Keys.onDownPressed: navigate(1)
    Connections {
        target: effects.host
        function onRevealRow(row, highlight) { Qt.callLater(effects.revealEffect, row, highlight) }
    }
    Wunjo.StackSlot {
        controller: effects.builtins
        width: effects.width
    }
    Wunjo.SettingsActionButton {
        objectName: "addFirstEffect"
        width: effects.width
        visible: !effects.rows.length && !!effects.effectList
        icon.name: "list-add"
        text: KI18n.i18n("Add Effect")
        onClicked: effects.effectList.trigger()
    }
    Repeater {
        id: cards
        model: effects.rows
        delegate: Column {
            id: card
            required property var modelData
            readonly property Wunjo.EffectHeader effect: header.editor as Wunjo.EffectHeader
            width: effects.width
            Wunjo.StackSlot {
                id: header
                width: card.width
                controller: card.modelData.controller
            }
            Wunjo.StackSlot {
                color: palette.base
                width: card.width
                controller: card.effect?.parameters ?? null
                visible: !!controller?.shown && !card.effect?.collapsed
                TapHandler {
                    onPressedChanged: if (pressed && !card.effect?.active)
                        card.modelData.controller.command("active", true)
                }
            }
            HoverHandler {
                onHoveredChanged: card.modelData.controller?.command("hover", hovered)
            }
        }
    }
}
