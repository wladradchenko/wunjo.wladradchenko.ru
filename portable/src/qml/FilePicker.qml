// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Dialogs

FileDialog {
    required property bool multiple
    fileMode: multiple ? FileDialog.OpenFiles : FileDialog.OpenFile
}
