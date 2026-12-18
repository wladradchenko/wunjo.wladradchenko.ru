// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.TextField {
    id: widget
    leftPadding: 8
    rightPadding: 8
    background: Surface {
        implicitWidth: 100
        implicitHeight: 32
        control: widget
        field: true
    }
}
