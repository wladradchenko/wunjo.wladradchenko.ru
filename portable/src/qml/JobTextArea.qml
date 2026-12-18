// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Layouts
import QtQuick.Controls

ScrollView {
    id: root
    property alias text: field.text
    property alias placeholderText: field.placeholderText
    property alias readOnly: field.readOnly
    required property string label
    signal edited(string value)
    Layout.fillWidth: true
    Layout.minimumWidth: 80
    implicitHeight: 72
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
    TextArea {
        id: field
        objectName: root.objectName + "Input"
        Accessible.name: root.label
        padding: 8
        rightPadding: 22
        selectByMouse: true
        wrapMode: TextEdit.Wrap
        textFormat: TextEdit.PlainText
        onTextChanged: if (activeFocus && !readOnly) root.edited(text)
    }
}
