// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.Button {
    id: widget
    padding: 6
    horizontalPadding: 10
    icon.width: 16
    icon.height: 16
    icon.color: checked ? palette.link : palette.buttonText
    background: Surface {
        implicitWidth: 72
        implicitHeight: 32
        control: widget
        flat: widget.flat
        selected: widget.checked
        pressed: widget.down
    }
}
