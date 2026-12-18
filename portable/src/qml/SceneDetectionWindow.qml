// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18nc("@title:window", "Scene Detection")
    preferredWidth: 500
    property int threshold: initial.threshold
    property int minDuration: 0
    canSubmit: subclips.checked || (markers.checked && category.currentIndex >= 0)
    onSubmitted: {
        backend.accept({threshold, minDuration, markers: markers.checked, ranges: ranges.checked,
                        category: markers.checked ? category.currentValue : -1, subclips: subclips.checked})
        close()
    }

    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 12
        rowSpacing: 8
        Label { id: thresholdLabel; text: KI18n.i18n("Change threshold") }
        RowLayout {
            Layout.fillWidth: true
            Slider {
                objectName: "thresholdSlider"
                Accessible.name: thresholdLabel.text
                Layout.fillWidth: true
                Layout.minimumWidth: 58
                from: 1
                to: 99
                stepSize: 1
                value: root.threshold
                onMoved: root.threshold = Math.round(value)
            }
            SettingsSpinBox {
                objectName: "threshold"
                from: 0
                to: 99
                implicitWidth: 78
                implicitHeight: 32
                number: root.threshold
                Accessible.name: thresholdLabel.text
                onNumberEdited: value => root.threshold = value
            }
        }
        Label { id: lengthLabel; text: KI18n.i18n("Minimum scene length:") }
        RowLayout {
            SettingsSpinBox {
                objectName: "minDuration"
                Layout.fillWidth: true
                Layout.minimumWidth: 110
                implicitHeight: 32
                to: 99999999
                number: root.minDuration
                Accessible.name: lengthLabel.text
                onNumberEdited: value => root.minDuration = value
            }
            Label { text: KI18n.i18n("frames") }
        }
        CheckBox {
            id: markers
            objectName: "markers"
            text: KI18n.i18n("Add clip markers:")
            checked: root.initial.markers
            padding: 0
        }
        MarkerCategoryField {
            id: category
            objectName: "category"
            Layout.fillWidth: true
            Layout.minimumWidth: 100
            implicitHeight: 32
            Accessible.name: markers.text
            enabled: markers.checked && count > 0
            model: root.initial.categories
        }
        CheckBox {
            id: ranges
            objectName: "ranges"
            Layout.columnSpan: 2
            text: KI18n.i18n("Create range markers")
            checked: root.initial.ranges
            enabled: markers.checked
            padding: 0
        }
        CheckBox {
            id: subclips
            objectName: "subclips"
            Layout.columnSpan: 2
            text: KI18n.i18n("Cut scenes")
            checked: root.initial.subclips
            padding: 0
        }
    }
    SettingsNotice {
        showIcon: false
        visible: !root.canSubmit
        text: KI18n.i18n("Choose a marker category or enable Cut scenes.")
    }
}
