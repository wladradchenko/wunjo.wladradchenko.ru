// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Dialogs

FileDialog {
    property bool saving: false
    property bool multiple: false
    property url suggestedFile
    readonly property int filterIndex: selectedNameFilter.index

    fileMode: saving ? FileDialog.SaveFile : multiple ? FileDialog.OpenFiles : FileDialog.OpenFile
    // Set the suggestion only once, after SaveFile mode permits a new path.
    Component.onCompleted: if (saving && suggestedFile.toString()) selectedFile = suggestedFile
}
