// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Duration")
    preferredWidth: 430
    property int position: initial.position
    property int duration: initial.duration
    property int crop: initial.crop
    readonly property int endLimit: initial.end < 0 ? 2147483647 : initial.end
    readonly property int maxDuration: Math.min(endLimit - position, initial.length > 0 ? initial.length - crop : 2147483647)
    readonly property bool multiple: initial.count > 1 && !initial.grouped
    canSubmit: duration > 0 && duration <= maxDuration
    onSubmitted: {
        backend.accept({position, duration, crop, applyAll: multiple && allItems.checked, ripple: ripple.checked})
        close()
    }

    SettingsNotice {
        visible: root.multiple || ripple.checked
        showIcon: false
        text: [root.multiple ? KI18n.i18n("Editing duration for %1 clips.", root.initial.count) : "",
               ripple.checked ? KI18n.i18n("Resizing in Ripple mode.") : ""].filter(Boolean).join("\n")
    }
    component TimeField: ClipTimeField {
        relativeEditing: true
        Layout.preferredWidth: 160
        backend: root.backend
        onSubmitted: root.submit()
    }
    GridLayout {
        Layout.fillWidth: true
        columns: 2
        rowSpacing: 8
        Label { Layout.fillWidth: true; text: KI18n.i18n("Position:") }
        TimeField {
            objectName: "position"
            offset: root.initial.offset
            frame: root.position
            minimumFrame: Math.max(0, root.initial.start)
            maximumFrame: root.endLimit - root.duration
            onFrameEdited: n => root.position = n
        }
        Label { visible: root.initial.showCrop; text: KI18n.i18n("Crop start:") }
        TimeField {
            objectName: "cropStart"
            visible: root.initial.showCrop
            frame: root.crop
            minimumFrame: Math.max(0, root.crop + root.duration - (root.endLimit - root.position))
            maximumFrame: root.crop + root.duration - 1
            onFrameEdited: n => {
                root.duration += root.crop - n
                root.crop = n
            }
        }
        Label { text: KI18n.i18n("Duration:") }
        TimeField {
            objectName: "duration"
            frame: root.duration
            minimumFrame: 1
            maximumFrame: root.maxDuration
            onFrameEdited: n => root.duration = n
        }
        Label { visible: root.initial.showCrop; text: KI18n.i18n("Crop end:") }
        TimeField {
            objectName: "cropEnd"
            visible: root.initial.showCrop
            frame: root.initial.length - root.crop - root.duration
            minimumFrame: Math.max(0, root.initial.length - root.crop - root.maxDuration)
            maximumFrame: root.initial.length - root.crop - 1
            onFrameEdited: n => root.duration = root.initial.length - root.crop - n
        }
    }
    CheckBox {
        id: allItems
        visible: root.multiple
        checked: true
        text: KI18n.i18n("Apply duration to all items")
    }
    CheckBox {
        id: ripple
        visible: root.multiple && !root.initial.activeRipple
        checked: root.initial.activeRipple || (root.multiple && root.initial.ripple)
        text: KI18n.i18n("Ripple resize")
    }
}
