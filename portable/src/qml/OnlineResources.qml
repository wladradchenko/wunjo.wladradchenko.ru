/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Basic as Basic
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Control {
    id: root
    required property var backend
    readonly property var state: backend.state
    readonly property int thumbnailSize: state.zoom === 0 ? 24 : Math.round(26 + state.zoom * 4)
    readonly property int fieldHeight: Math.max(32, Math.ceil(fieldFont.height) + 8)
    padding: 5

    FontMetrics { id: fieldFont; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: root.palette.window }

    component FieldBackground: Rectangle {
        required property bool focused
        radius: 4
        color: colors.base
        border.color: focused ? Kirigami.Theme.focusColor : colors.mid
    }

    component CompactTextField: TextField {
        id: input
        implicitHeight: root.fieldHeight
        topPadding: 4
        bottomPadding: 4
        verticalAlignment: TextInput.AlignVCenter
        background: FieldBackground { focused: input.activeFocus }
    }

    component CompactComboBox: EditorComboBox {
        id: combo
        implicitHeight: root.fieldHeight
        leftPadding: mirrored ? 28 : 8
        rightPadding: mirrored ? 8 : 28
        topPadding: 4
        bottomPadding: 4
        popup.width: Math.min(root.availableWidth, Math.max(width, 230))

        delegate: SettingsListItem {
            required property int index
            width: combo.popup.width
            height: root.fieldHeight
            text: combo.textAt(index)
            highlighted: combo.highlightedIndex === index
        }

        contentItem: Label {
            text: combo.displayText
            font: combo.font
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
        }

        indicator: ActionIcon {
            x: combo.mirrored ? 8 : combo.width - width - 8
            y: Math.round((combo.height - height) / 2)
            width: 14
            height: width
            source: "go-down"
        }

        background: FieldBackground { focused: combo.activeFocus }
    }

    component ActionIcon: Kirigami.Icon {
        isMask: true
        color: colors.text
    }

    component IconButton: ToolButton {
        id: tool
        required property string iconName
        required property string label
        implicitWidth: root.fieldHeight
        implicitHeight: root.fieldHeight
        display: AbstractButton.IconOnly
        Accessible.name: label
        ToolTip.delay: 500
        ToolTip.visible: hovered
        ToolTip.text: label

        contentItem: Item {
            ActionIcon {
                anchors.centerIn: parent
                width: 16
                height: width
                source: tool.iconName
            }
        }
    }

    component ResourceAction: SettingsActionButton {
        id: actionButton
        readonly property real captionWidth: Math.ceil(metrics.advanceWidth) + icon.width + spacing + leftPadding + rightPadding
        TextMetrics { id: metrics; text: actionButton.text; font: actionButton.font }
        display: actions.iconsOnly ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
        implicitWidth: actions.iconsOnly ? root.fieldHeight : captionWidth
        implicitHeight: root.fieldHeight
        horizontalPadding: 6
        Accessible.name: text
        ToolTip.text: text
        ToolTip.delay: 500
        ToolTip.visible: hovered && actions.iconsOnly
    }

    component DateField: Item {
        id: dateField
        required property bool firstDate
        readonly property string label: firstDate ? KI18n.i18nc("@info:tooltip first day of a date range", "From")
                                                  : KI18n.i18nc("@info:tooltip last day of a date range", "To")
        readonly property string currentText: firstDate ? root.state.from : root.state.to
        readonly property string isoDate: firstDate ? root.state.fromIso : root.state.toIso
        implicitHeight: root.fieldHeight

        function commit(value) {
            field.text = root.backend.setDate(firstDate, value)
        }

        CompactTextField {
            id: field
            anchors.fill: parent
            leftPadding: dateButton.mirrored ? root.fieldHeight : 8
            rightPadding: dateButton.mirrored ? 8 : root.fieldHeight
            placeholderText: dateField.label
            Accessible.name: dateField.label
            onEditingFinished: dateField.commit(text)
            Binding on text {
                when: !field.activeFocus
                value: dateField.currentText
                restoreMode: Binding.RestoreNone
            }
        }

        IconButton {
            id: dateButton
            anchors.right: mirrored ? undefined : parent.right
            anchors.left: mirrored ? parent.left : undefined
            anchors.verticalCenter: parent.verticalCenter
            iconName: "go-down"
            label: dateField.label
            onClicked: datePopup.openFor(dateField)
        }
    }

    EditorPopup {
        id: datePopup
        property DateField targetField

        function openFor(field) {
            targetField = field
            const selected = field.isoDate.split("-")
            const now = new Date()
            calendar.year = selected.length === 3 ? Number(selected[0]) : now.getFullYear()
            calendar.month = selected.length === 3 ? Number(selected[1]) - 1 : now.getMonth()
            open()
        }

        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(280, root.width - 12)
        modal: true
        focus: true
        padding: 6
        onOpened: calendarContent.forceActiveFocus(Qt.PopupFocusReason)

        contentItem: ColumnLayout {
            id: calendarContent
            spacing: 4

            Keys.onShortcutOverride: event => {
                if (event.key === Qt.Key_Escape)
                    event.accepted = true
            }
            Keys.onEscapePressed: datePopup.close()

            RowLayout {
                Layout.fillWidth: true
                IconButton {
                    iconName: "go-previous"
                    label: KI18n.i18n("Previous Month")
                    onClicked: calendar.moveMonth(-1)
                }
                Label {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    text: calendar.title
                }
                IconButton {
                    iconName: "go-next"
                    label: KI18n.i18n("Next Month")
                    onClicked: calendar.moveMonth(1)
                }
            }
            DayOfWeekRow {
                Layout.fillWidth: true
                locale: calendar.locale
            }
            MonthGrid {
                id: calendar
                Layout.fillWidth: true
                Layout.preferredHeight: 154

                function moveMonth(offset) {
                    const next = new Date(year, month + offset, 1)
                    year = next.getFullYear()
                    month = next.getMonth()
                }

                onClicked: date => {
                    datePopup.targetField.commit(Qt.formatDate(date, "yyyy-MM-dd"))
                    datePopup.close()
                }
            }
            Button {
                Layout.alignment: Qt.AlignRight
                text: KI18n.i18n("Clear")
                onClicked: {
                    datePopup.targetField.commit("")
                    datePopup.close()
                }
            }
        }
    }

    Connections {
        target: root.backend
        function onLoginRequired() {
            loginDialog.open()
        }
        function onVersionRequested(labels) {
            variants.model = labels
            variants.currentIndex = 0
            versionDialog.open()
        }
        function onAttributionRequested() {
            rememberAttribution.checked = false
            licenseDialog.open()
        }
        function onSaveRequested(destination, filters) {
            const path = destination.toString()
            saveDialog.currentFolder = path.substring(0, path.lastIndexOf("/") + 1)
            saveDialog.nameFilters = filters
            saveDialog.selectedFile = destination
            saveDialog.open()
        }
        function onNotificationRequested(title, message) {
            notification.title = title
            notificationText.text = message
            notification.open()
        }
    }

    contentItem: ColumnLayout {
        spacing: 4

        GridLayout {
            Layout.fillWidth: true
            columns: 3
            columnSpacing: 4
            rowSpacing: 4

            CompactComboBox {
                id: providers
                Layout.columnSpan: 2
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                model: root.state.providers
                currentIndex: root.state.providerIndex
                enabled: count > 0 && !root.state.searching
                Accessible.name: KI18n.i18n("Service")
                onActivated: index => root.backend.activateProvider(index)
            }
            Item {
                Layout.preferredWidth: root.fieldHeight * 2 + 4
                Layout.preferredHeight: root.fieldHeight
                IconButton {
                    anchors.right: parent.right
                    iconName: "internet-services"
                    label: KI18n.i18n("Open Service Website")
                    visible: root.state.providerUrl.length > 0
                    ToolTip.text: root.state.providerLabel
                    onClicked: root.backend.openLink(root.state.providerUrl)
                }
            }
            CompactTextField {
                id: search
                Layout.columnSpan: root.state.library ? 1 : 2
                Layout.preferredWidth: 1
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                leftPadding: 8
                rightPadding: 8
                enabled: providers.count > 0 && !root.state.searching
                placeholderText: root.state.library ? KI18n.i18n("Filter files…") : KI18n.i18n("Search...")
                Accessible.name: placeholderText
                text: root.state.query
                onTextEdited: root.backend.setQuery(text)
                onAccepted: root.backend.submitSearch()
            }
            CompactComboBox {
                visible: root.state.library
                enabled: !root.state.searching
                Layout.preferredWidth: 1
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                model: root.state.groups
                currentIndex: root.state.groupIndex
                Accessible.name: KI18n.i18n("Tool")
                onActivated: index => root.backend.setGroup(index)
            }
            RowLayout {
                spacing: 4
                IconButton {
                    iconName: "edit-clear"
                    label: KI18n.i18n("Clear Search")
                    enabled: search.enabled && search.length > 0
                    onClicked: {
                        root.backend.setQuery("")
                        search.forceActiveFocus()
                    }
                }
                IconButton {
                    objectName: "searchResources"
                    iconName: root.state.library ? "view-refresh" : "edit-find"
                    label: root.state.library ? KI18n.i18n("Refresh") : KI18n.i18n("Search")
                    enabled: search.enabled
                    onClicked: {
                        if (root.state.library)
                            root.backend.refreshLibrary()
                        else
                            root.backend.submitSearch()
                    }
                }
            }
            DateField {
                visible: root.state.library
                enabled: !root.state.searching
                firstDate: true
                Layout.preferredWidth: 1
                Layout.fillWidth: true
            }
            DateField {
                visible: root.state.library
                enabled: !root.state.searching
                firstDate: false
                Layout.preferredWidth: 1
                Layout.fillWidth: true
            }
        }

        Rectangle {
            Layout.fillWidth: true
            visible: root.state.note.length > 0
            implicitHeight: noteRow.implicitHeight + 6
            radius: 3
            color: root.state.warning ? Qt.tint(colors.window, "#28855b1d") : colors.alternateBase

            RowLayout {
                id: noteRow
                anchors.fill: parent
                anchors.margins: 3
                Label {
                    Layout.fillWidth: true
                    text: root.state.note
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    maximumLineCount: 3
                    elide: Text.ElideRight
                    ToolTip.visible: noteHover.hovered && truncated
                    ToolTip.text: text
                    HoverHandler { id: noteHover }
                }
                Button {
                    visible: root.state.searching || root.state.importPending
                    text: KI18n.i18n("Abort")
                    onClicked: {
                        if (root.state.searching)
                            root.backend.cancelSearch()
                        else
                            root.backend.cancelImport()
                    }
                }
            }
        }

        Rectangle {
            id: resultsArea
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 46
            color: colors.base
            border.color: colors.mid
            radius: 3

            ListView {
                id: listing
                anchors.fill: parent
                anchors.margins: 1
                anchors.rightMargin: resultsScroll.width + 5
                model: root.backend.results
                clip: true
                keyNavigationEnabled: false
                currentIndex: root.state.selectedRow
                activeFocusOnTab: true
                Accessible.name: KI18n.i18n("Search Results")
                boundsBehavior: Flickable.StopAtBounds
                delegate: ResultRow { width: listing.width }
                onHeightChanged: {
                    if (currentIndex >= 0)
                        positionViewAtIndex(currentIndex, ListView.Contain)
                }
                ScrollBar.vertical: ScrollBar {
                    id: resultsScroll
                    parent: resultsArea
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: 2
                    policy: ScrollBar.AsNeeded
                }
                Keys.onPressed: event => {
                    let row = currentIndex
                    switch (event.key) {
                    case Qt.Key_Up: row--; break
                    case Qt.Key_Down: row++; break
                    case Qt.Key_PageUp: row -= Math.max(1, Math.floor(height / 45)); break
                    case Qt.Key_PageDown: row += Math.max(1, Math.floor(height / 45)); break
                    case Qt.Key_Home: row = 0; break
                    case Qt.Key_End: row = count - 1; break
                    case Qt.Key_Return:
                    case Qt.Key_Enter:
                        root.backend.activateRow(row)
                        event.accepted = true
                        return
                    default: return
                    }
                    if (count > 0) {
                        root.backend.select(Math.max(0, Math.min(count - 1, row)))
                        positionViewAtIndex(root.state.selectedRow, ListView.Contain)
                    }
                    event.accepted = true
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            visible: root.state.pageCount > 1
            spacing: 2
            Label { text: KI18n.i18n("Page") }
            Basic.SpinBox {
                id: pageNumber
                Layout.preferredWidth: 73
                implicitHeight: root.fieldHeight
                topPadding: 2
                bottomPadding: 2
                leftPadding: mirrored ? 22 : 6
                rightPadding: mirrored ? 6 : 22
                from: 1
                to: root.state.pageCount
                value: root.state.page
                editable: true
                enabled: !root.state.searching
                Accessible.name: KI18n.i18n("Page")
                onValueModified: root.backend.goToPage(value)

                background: FieldBackground { focused: pageNumber.activeFocus }

                up.indicator: ActionIcon {
                    x: pageNumber.mirrored ? 3 : pageNumber.width - width - 3
                    y: 1
                    width: 16
                    height: (pageNumber.height - 2) / 2
                    source: "go-up"
                    opacity: pageNumber.up.hovered ? 1 : .7
                }
                down.indicator: ActionIcon {
                    x: pageNumber.mirrored ? 3 : pageNumber.width - width - 3
                    y: pageNumber.height - height - 1
                    width: 16
                    height: (pageNumber.height - 2) / 2
                    source: "go-down"
                    opacity: pageNumber.down.hovered ? 1 : .7
                }
            }
            Label {
                Layout.fillWidth: true
                text: KI18n.i18nc("current page out of the total number of pages", "of %1", root.state.pageCount)
            }
        }

        RowLayout {
            id: actions
            Layout.fillWidth: true
            spacing: 2
            // Keep room for the three tools and a usable zoom slider.
            readonly property real toolsWidth: root.fieldHeight * 3 + 60 + spacing * (preview.visible ? 5 : 4)
            readonly property bool iconsOnly: root.availableWidth < toolsWidth + importButton.captionWidth
                                              + (preview.visible ? preview.captionWidth : 0)
            IconButton {
                iconName: "zoom-out"
                label: KI18n.i18n("Zoom Out")
                enabled: root.state.zoom > 0
                onClicked: root.backend.setZoom(root.state.zoom - 1)
            }
            Basic.Slider {
                id: thumbnailZoom
                Layout.fillWidth: true
                Layout.minimumWidth: 26
                from: 0
                to: 15
                stepSize: 1
                value: root.state.zoom
                Accessible.name: KI18n.i18n("Thumbnail Size")
                onMoved: root.backend.setZoom(Math.round(value))

                handle: Rectangle {
                    implicitWidth: 14
                    implicitHeight: 14
                    x: thumbnailZoom.leftPadding + thumbnailZoom.visualPosition * (thumbnailZoom.availableWidth - width)
                    y: Math.round((thumbnailZoom.height - height) / 2)
                    radius: width / 2
                    color: thumbnailZoom.pressed ? colors.highlight : colors.window
                    border.color: thumbnailZoom.activeFocus ? Kirigami.Theme.focusColor : colors.mid
                }
            }
            IconButton {
                iconName: "zoom-in"
                label: KI18n.i18n("Zoom In")
                enabled: root.state.zoom < 15
                onClicked: root.backend.setZoom(root.state.zoom + 1)
            }
            IconButton {
                iconName: "dialog-information"
                label: KI18n.i18n("File Details")
                enabled: root.state.selectedRow >= 0
                onClicked: detailsDialog.open()
            }
            ResourceAction {
                id: preview
                objectName: "previewResource"
                icon.name: "media-playback-start"
                text: KI18n.i18n("Preview")
                visible: root.state.library || root.state.canPreview
                enabled: root.state.canPreview
                onClicked: root.backend.previewSelected()
            }
            ResourceAction {
                id: importButton
                objectName: "importResource"
                icon.name: "document-import"
                text: KI18n.i18n("Import")
                enabled: root.state.canImport
                onClicked: root.backend.importSelected()
            }
        }
    }

    EditorDialog {
        id: detailsDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(root.width - 20, 460)
        modal: true
        focus: true
        title: KI18n.i18n("File Details")
        standardButtons: Dialog.Close
        onOpened: {
            detailsScroll.contentY = 0
            detailsContent.forceActiveFocus(Qt.PopupFocusReason)
        }

        contentItem: ColumnLayout {
            id: detailsContent
            spacing: 6
            Keys.onShortcutOverride: event => {
                if (event.key === Qt.Key_Escape)
                    event.accepted = true
            }
            Keys.onEscapePressed: detailsDialog.close()

            Flickable {
                id: detailsScroll
                Layout.fillWidth: true
                Layout.preferredHeight: Math.min(detailsText.height, Math.max(64, root.height - 128))
                clip: true
                contentWidth: width
                contentHeight: detailsText.height
                boundsBehavior: Flickable.StopAtBounds

                Label {
                    id: detailsText
                    width: detailsScroll.width - detailsBar.width - 6
                    wrapMode: Text.Wrap
                    textFormat: Text.RichText
                    text: root.state.details.replace(/<a /gi, '<a style="color:' + colors.text + ';" ')
                    onLinkActivated: link => root.backend.openLink(link)
                }

                ScrollBar.vertical: ScrollBar {
                    id: detailsBar
                    policy: ScrollBar.AsNeeded
                }
            }
            LinkLabel {
                Layout.fillWidth: true
                visible: text.length > 0
                text: root.state.license
                link: root.state.licenseUrl
                wrapMode: Text.Wrap
                ToolTip.visible: licenseHover.hovered
                ToolTip.text: root.state.licenseTip
                HoverHandler { id: licenseHover }
            }
        }
    }

    component LinkLabel: Label {
        id: linkLabel
        required property string link
        color: link.length > 0 ? Kirigami.Theme.linkColor : colors.text
        textFormat: Text.PlainText
        font.underline: link.length > 0
        Accessible.role: link.length > 0 ? Accessible.Link : Accessible.StaticText
        activeFocusOnTab: link.length > 0
        TapHandler {
            enabled: linkLabel.link.length > 0
            onTapped: root.backend.openLink(linkLabel.link)
        }
        Keys.onReturnPressed: root.backend.openLink(link)
    }

    component ResultRow: Item {
        id: entry
        required property int index
        required property string entryTitle
        required property string entrySubtitle
        required property string entryIcon
        required property string imageKey
        required property int imageRevision

        readonly property bool selected: index === root.state.selectedRow
        // Titles supplied by providers can contain embedded line breaks.
        readonly property string titleLine: entryTitle.replace(/[\r\n\u2028\u2029]+/g, " ")
        readonly property string subtitleLine: entrySubtitle.replace(/[\r\n\u2028\u2029]+/g, " ")
        readonly property int pictureWidth: Math.min(root.thumbnailSize, width * .35)
        height: Math.max(entrySubtitle.length > 0 ? Math.ceil(fieldFont.height) * 2 + 9 : 36,
                         Math.round(pictureWidth * .56) + 10)
        Accessible.role: Accessible.ListItem
        Accessible.name: entryTitle
        Accessible.selected: selected

        Rectangle {
            anchors.fill: parent
            anchors.margins: 1
            radius: 3
            color: entry.selected ? colors.highlight : entry.index % 2 || hovered.hovered ? colors.alternateBase : colors.base
        }
        RowLayout {
            anchors.fill: parent
            anchors.margins: 4
            spacing: 6
            Item {
                Layout.preferredWidth: entry.pictureWidth
                Layout.fillHeight: true
                Image {
                    anchors.centerIn: parent
                    width: parent.width
                    height: parent.height
                    visible: entry.imageRevision > 0
                    cache: false
                    source: visible ? root.backend.imagePrefix + entry.imageKey + "/" + entry.imageRevision : ""
                    sourceSize: Qt.size(192, 110)
                    fillMode: Image.PreserveAspectFit
                }
                ActionIcon {
                    anchors.centerIn: parent
                    width: 24
                    height: width
                    source: entry.entryIcon
                    visible: entry.imageRevision === 0
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 1
                Label {
                    Layout.fillWidth: true
                    id: rowTitle
                    text: entry.titleLine
                    textFormat: Text.PlainText
                    font.bold: true
                    color: entry.selected ? colors.highlightedText : colors.text
                    elide: Text.ElideRight
                }
                Label {
                    Layout.fillWidth: true
                    id: rowSubtitle
                    text: entry.subtitleLine
                    textFormat: Text.PlainText
                    opacity: .8
                    color: entry.selected ? colors.highlightedText : colors.text
                    visible: text.length > 0
                    elide: Text.ElideRight
                }
            }
        }
        TapHandler {
            id: selectRow
            onTapped: {
                root.backend.select(entry.index)
                listing.forceActiveFocus(Qt.MouseFocusReason)
            }
            onDoubleTapped: root.backend.activateRow(entry.index)
        }
        DragHandler {
            id: dragRow
            enabled: root.state.library
            target: null
            onActiveChanged: {
                if (active)
                    root.backend.startDrag(entry.index)
            }
        }
        HoverHandler { id: hovered }
        Basic.ToolTip {
            id: description
            objectName: "resourceDescription"
            delay: 650
            visible: hovered.hovered && !selectRow.pressed && !dragRow.active && !listing.moving
                     && (rowTitle.truncated || rowSubtitle.truncated)
            width: Math.max(0, Math.min(400, listing.width - 8))
            padding: 9
            text: entry.entryTitle + (entry.entrySubtitle.length ? "\n" + entry.entrySubtitle : "")
            contentItem: Label {
                text: description.text
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                maximumLineCount: 6
                elide: Text.ElideRight
                color: colors.text
            }
            background: Rectangle {
                radius: 4
                color: colors.base
                border.color: colors.mid
            }
        }
    }

    component ImportDialog: EditorDialog {
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(Math.max(220, root.width - 10), 345)
        modal: true
        focus: true
        onRejected: root.backend.cancelImport()
    }

    ImportDialog {
        id: loginDialog
        title: KI18n.i18n("Login Required")
        standardButtons: Dialog.Ok | Dialog.Cancel
        onAccepted: root.backend.authorizeImport()
        contentItem: ColumnLayout {
            Label {
                Layout.fillWidth: true
                text: KI18n.i18n("Login is required to download this item.\nYou will be redirected to the login page now.")
                wrapMode: Text.Wrap
            }
        }
    }

    ImportDialog {
        id: versionDialog
        title: KI18n.i18nc("@title:window", "Choose File Version")
        standardButtons: Dialog.Ok | Dialog.Cancel
        onAccepted: root.backend.chooseVersion(variants.currentIndex)
        contentItem: ColumnLayout {
            Label {
                Layout.fillWidth: true
                text: KI18n.i18n("Please choose the version you want to download")
                wrapMode: Text.Wrap
            }
            EditorComboBox {
                id: variants
                Layout.fillWidth: true
            }
        }
    }

    ImportDialog {
        id: licenseDialog
        title: KI18n.i18n("License Attribution")
        contentItem: ColumnLayout {
            Label {
                Layout.fillWidth: true
                text: KI18n.i18n("Be aware that the usage of the resource is maybe restricted by license terms or law!\nDo you want to add license attribution to your Project Notes?")
                wrapMode: Text.Wrap
            }
            CheckBox {
                id: rememberAttribution
                text: KI18n.i18n("Remember this decision")
            }
        }
        footer: DialogButtonBox {
            Button {
                text: KI18n.i18n("Add")
                DialogButtonBox.buttonRole: DialogButtonBox.ActionRole
                onClicked: {
                    licenseDialog.close()
                    root.backend.confirmAttribution(true, rememberAttribution.checked)
                }
            }
            Button {
                text: KI18n.i18nc("@action:button", "Continue without")
                DialogButtonBox.buttonRole: DialogButtonBox.ActionRole
                onClicked: {
                    licenseDialog.close()
                    root.backend.confirmAttribution(false, rememberAttribution.checked)
                }
            }
        }
    }

    Dialogs.FileDialog {
        id: saveDialog
        title: KI18n.i18n("Save Online Resource")
        fileMode: Dialogs.FileDialog.SaveFile
        onAccepted: root.backend.saveStockFile(selectedFile)
        onRejected: root.backend.cancelImport()
    }

    EditorDialog {
        id: notification
        anchors.centerIn: parent
        width: Math.min(Math.max(220, root.width - 10), 345)
        modal: true
        standardButtons: Dialog.Ok
        contentItem: Label {
            id: notificationText
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
    }
}
