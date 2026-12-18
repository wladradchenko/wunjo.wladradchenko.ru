/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Window {
    id: editor
    palette: EditorPalette {}
    required property var backend
    required property var categories
    required property int categoryId
    required property bool categoryOnly
    required property bool fixedRange
    required property bool multipleAllowed
    required property bool showPreview
    required property int maximumFrame
    required property int timelineOffset
    required property string comment
    required property int markerStart
    required property int markerEnd
    required property int interval
    property bool ranged: !categoryOnly && markerEnd > markerStart
    readonly property int fieldHeight: Math.max(32, Math.ceil(fieldMetrics.height) + 12)
    readonly property int fieldWidth: 142

    flags: Qt.Dialog
    color: systemColors.window
    minimumWidth: showPreview ? 640 : 410
    width: minimumWidth
    minimumHeight: Math.ceil(body.implicitHeight) + 32
    height: minimumHeight

    SystemPalette { id: systemColors }
    FontMetrics { id: fieldMetrics; font: commentField.font }
    Shortcut { sequence: "Escape"; onActivated: editor.close() }

    function setStart(frame) {
        markerStart = frame
        if (!ranged)
            markerEnd = frame
        else if (markerEnd <= frame)
            markerEnd = Math.min(maximumFrame, frame + 1)
        if (showPreview)
            backend.requestPreview(markerStart)
    }

    function confirm() {
        if (category.currentIndex < 0)
            return
        backend.acceptMarker(markerStart, ranged ? markerEnd : markerStart, commentField.text, category.currentValue,
                             repeated.checked ? count.value : 1, interval)
        close()
    }

    Component.onCompleted: {
        const index = categories.findIndex(choice => choice.id === categoryId)
        category.currentIndex = Math.max(0, index)
        if (showPreview)
            backend.requestPreview(markerStart)
        if (categoryOnly)
            category.forceActiveFocus()
        else {
            commentField.forceActiveFocus()
            commentField.selectAll()
        }
    }

    ColumnLayout {
        id: body
        anchors.fill: parent
        anchors.margins: 16
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 16

            Rectangle {
                visible: editor.showPreview
                Layout.preferredWidth: 216
                Layout.preferredHeight: 132
                Layout.alignment: Qt.AlignTop
                color: systemColors.base
                border.color: systemColors.mid
                radius: 4
                Image {
                    anchors.fill: parent
                    anchors.margins: 1
                    fillMode: Image.PreserveAspectFit
                    source: visible ? editor.backend.preview : ""
                    cache: false
                    Accessible.name: KI18n.i18n("Image preview")
                }
            }

            GridLayout {
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                columns: 2
                columnSpacing: 14
                rowSpacing: 6

                Label { text: KI18n.i18n("Comment"); visible: !editor.categoryOnly }
                TextField {
                    id: commentField
                    visible: !editor.categoryOnly
                    Layout.fillWidth: true
                    implicitHeight: editor.fieldHeight
                    Accessible.name: KI18n.i18n("Comment")
                    text: editor.comment
                    selectByMouse: true
                    onAccepted: editor.confirm()
                }
                Label { text: KI18n.i18n("Category") }
                MarkerCategoryField {
                    id: category
                    Layout.fillWidth: true
                    implicitHeight: editor.fieldHeight
                    Accessible.name: KI18n.i18n("Category")
                    model: editor.categories
                }

                Label { text: KI18n.i18n("Position"); visible: !editor.categoryOnly }
                MarkerTimecodeField {
                    visible: !editor.categoryOnly
                    Layout.preferredWidth: editor.fieldWidth
                    implicitHeight: editor.fieldHeight
                    Accessible.name: KI18n.i18n("Position")
                    readOnly: editor.fixedRange
                    backend: editor.backend
                    frame: editor.markerStart
                    offset: editor.timelineOffset
                    maximumFrame: editor.ranged ? editor.maximumFrame - 1 : editor.maximumFrame
                    onFrameEdited: value => editor.setStart(value)
                    onSubmitted: editor.confirm()
                }

                CheckBox {
                    visible: !editor.categoryOnly
                    enabled: !editor.fixedRange && editor.markerStart < editor.maximumFrame
                    Layout.columnSpan: 2
                    Layout.fillWidth: true
                    text: KI18n.i18n("Range Marker")
                    checked: editor.ranged
                    onToggled: {
                        editor.ranged = checked
                        editor.markerEnd = checked ? editor.markerStart + 1 : editor.markerStart
                    }
                }
                Label { text: KI18n.i18n("End Time"); visible: editor.ranged }
                MarkerTimecodeField {
                    visible: editor.ranged
                    Layout.preferredWidth: editor.fieldWidth
                    implicitHeight: editor.fieldHeight
                    Accessible.name: KI18n.i18n("End Time")
                    readOnly: editor.fixedRange
                    backend: editor.backend
                    frame: editor.markerEnd
                    offset: editor.timelineOffset
                    minimumFrame: editor.markerStart + 1
                    maximumFrame: editor.maximumFrame
                    onFrameEdited: value => { editor.markerEnd = value }
                    onSubmitted: editor.confirm()
                }
                Label { text: KI18n.i18n("Duration"); visible: editor.ranged }
                MarkerTimecodeField {
                    visible: editor.ranged
                    Layout.preferredWidth: editor.fieldWidth
                    implicitHeight: editor.fieldHeight
                    Accessible.name: KI18n.i18n("Duration")
                    readOnly: editor.fixedRange
                    backend: editor.backend
                    frame: editor.markerEnd - editor.markerStart
                    minimumFrame: 1
                    maximumFrame: editor.maximumFrame - editor.markerStart
                    onFrameEdited: value => { editor.markerEnd = editor.markerStart + value }
                    onSubmitted: editor.confirm()
                }

                CheckBox {
                    id: repeated
                    visible: editor.multipleAllowed
                    Layout.columnSpan: 2
                    Layout.fillWidth: true
                    text: KI18n.i18n("Add multiple markers")
                }
                Label { text: KI18n.i18n("Count"); visible: repeated.checked }
                NumberInput {
                    id: count
                    visible: repeated.checked
                    Layout.preferredWidth: editor.fieldWidth
                    implicitHeight: editor.fieldHeight
                    Accessible.name: KI18n.i18n("Count")
                    from: 2
                    to: 99
                    value: 2
                    editable: true
                }
                Label { text: KI18n.i18n("Interval"); visible: repeated.checked }
                MarkerTimecodeField {
                    visible: repeated.checked
                    Layout.preferredWidth: editor.fieldWidth
                    implicitHeight: editor.fieldHeight
                    Accessible.name: KI18n.i18n("Interval")
                    backend: editor.backend
                    frame: editor.interval
                    minimumFrame: 1
                    onFrameEdited: value => { editor.interval = value }
                    onSubmitted: editor.confirm()
                }
            }
        }

        DialogButtonBox {
            Layout.fillWidth: true
            Button {
                text: KI18n.i18n("Cancel")
                DialogButtonBox.buttonRole: DialogButtonBox.RejectRole
            }
            Button {
                text: KI18n.i18n("OK")
                enabled: category.currentIndex >= 0
                highlighted: true
                DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole
            }
            onAccepted: editor.confirm()
            onRejected: editor.close()
        }
    }
}
