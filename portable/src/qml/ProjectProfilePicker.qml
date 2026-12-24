// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ColumnLayout {
    id: picker

    required property var backend
    required property int fieldHeight
    readonly property bool compact: width < Math.max(470, filters.implicitWidth + 172)
    readonly property var selection: backend.selectedProfile
    property var groups: []

    signal manage(string profileId)

    function reload() {
        groups = backend.profileGroups(search.text)
    }

    Component.onCompleted: reload()

    Connections {
        target: picker.backend
        function onProfilesChanged() { picker.reload() }
        function onFiltersChanged() { picker.reload() }
    }

    spacing: 6

    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 8
        rowSpacing: 5

        SettingsField {
            id: search
            Layout.fillWidth: true
            Layout.columnSpan: picker.compact ? 2 : 1
            implicitHeight: picker.fieldHeight
            placeholderText: KI18n.i18n("Search profiles…")
            selectByMouse: true
            Accessible.name: placeholderText
            onTextEdited: picker.reload()
        }

        RowLayout {
            id: filters
            Layout.fillWidth: picker.compact
            Layout.columnSpan: picker.compact ? 2 : 1
            spacing: 6

            Label { text: KI18n.i18n("FPS") }
            EditorComboBox {
                id: fps
                implicitContentWidthPolicy: ComboBox.WidestText
                implicitHeight: picker.fieldHeight
                textRole: "label"
                valueRole: "value"
                model: picker.backend.frameRates
                currentValue: picker.backend.frameRateFilter
                Accessible.name: KI18n.i18n("Frame rate filter")
                wheelEnabled: false
                onActivated: picker.backend.setFilters(currentValue, scanning.currentIndex)
            }
            EditorComboBox {
                id: scanning
                objectName: "profileScanFilter"
                implicitContentWidthPolicy: ComboBox.WidestText
                Layout.fillWidth: picker.compact
                implicitHeight: picker.fieldHeight
                model: [KI18n.i18n("Any scan type"), KI18n.i18n("Interlaced"), KI18n.i18n("Progressive")]
                currentIndex: picker.backend.scanningFilter
                Accessible.name: KI18n.i18n("Scanning filter")
                wheelEnabled: false
                onActivated: picker.backend.setFilters(fps.currentValue, currentIndex)
            }
            SettingsActionButton {
                text: KI18n.i18n("Manage profiles…")
                icon.name: "configure"
                display: AbstractButton.IconOnly
                ToolTip.text: text
                ToolTip.visible: hovered
                enabled: !!picker.selection.id
                onClicked: picker.manage(picker.selection.id)
            }
        }
    }

    ProjectTreeList {
        id: profileList
        Layout.fillWidth: true
        Layout.preferredHeight: 7 * rowHeight + 8
        rowHeight: Math.max(26, picker.fieldHeight - 6)
        label: KI18n.i18n("Project profiles")
        emptyText: KI18n.i18n("No matching profiles")
        groups: picker.groups
        query: search.text.trim()
        leafIcon: "file"
        selection: picker.selection.id ?? ""
        onSelected: id => picker.backend.selectProfile(id)
    }

    Label {
        Layout.fillWidth: true
        visible: !!picker.selection.id
        textFormat: Text.PlainText
        wrapMode: Text.WordWrap
        text: {
            const profile = picker.selection
            if (!profile.id)
                return ""
            const details = KI18n.i18n("%1 × %2 (%3:%4), %5 fps, Pixel aspect %6, %7",
                                      profile.width, profile.height, profile.displayNumerator, profile.displayDenominator,
                                      Number(profile.fps).toLocaleString(Qt.locale(), "f", profile.fps % 1 === 0 ? 0 : 2), profile.pixelAspect, profile.colorName)
            const scanning = profile.progressive ? KI18n.i18n("Progressive")
                : profile.bottomFirst ? KI18n.i18n("Interlaced, bottom field first") : KI18n.i18n("Interlaced, top field first")
            const summary = details + ", " + scanning
            return profileList.selectedIndex >= 0 ? summary : profile.name + "\n" + summary
        }
    }
}
