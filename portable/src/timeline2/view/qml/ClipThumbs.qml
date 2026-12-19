/*
    SPDX-FileCopyrightText: 2018 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick 2.15

import online.wunjo.make as K

Row {
    id: thumbRow
    anchors.fill: parent
    visible: !parentClip.isAudio
    clip: true
    // On Qt 6.10.x, using Clip type creates a dependency loop between Clip and ClipThumbs.
    // When increasing the Qt dependency, we can revert to use :
    // required property Clip parentClip
    required property var parentClip
    property real initialSpeed: 1
    opacity: parentClip.clipState === K.PlaylistState.Disabled ? 0.2 : 1
    property bool fixedThumbs: parentClip.itemType === K.ClipType.Image || parentClip.itemType === K.ClipType.Text || parentClip.itemType === K.ClipType.TextTemplate
    property int thumbWidth: height * K.Core.getCurrentDar()
    property bool enableCache: parentClip.itemType === K.ClipType.Video || parentClip.itemType === K.ClipType.AV

    Repeater {
        id: thumbRepeater
        model: {
            switch (thumbRow.parentClip.parentTrack?.trackThumbsFormat) {
            case 0: // In and out frames, if both fit
                return parent.width > thumbRow.thumbWidth ? 2 : 1
            case 1: // All frames
                return thumbRow.thumbWidth > 0 ? Math.ceil(parent.width / thumbRow.thumbWidth) : 0
            case 2: // In frame only
                return 1
            default: // No thumbnails
                return 0
            }
        }
        property int startFrame: thumbRow.parentClip.inPoint
        property int endFrame: thumbRow.parentClip.outPoint
        property real imageWidth: Math.max(thumbRow.thumbWidth, parent.width / Math.max(1, count))
        property int thumbStartFrame: thumbRow.fixedThumbs ? 0 :
                                                    (thumbRow.parentClip.speed >= 0)
                                                    ? Math.round(thumbRow.parentClip.inPoint * thumbRow.initialSpeed)
                                                    : Math.round((thumbRow.parentClip.maxDuration - thumbRow.parentClip.inPoint) * -thumbRow.initialSpeed - 1)
        property int thumbEndFrame: thumbRow.fixedThumbs ? 0 :
                                                  (thumbRow.parentClip.speed >= 0)
                                                  ? Math.round(thumbRow.parentClip.outPoint * thumbRow.initialSpeed)
                                                  : Math.round((thumbRow.parentClip.maxDuration - thumbRow.parentClip.outPoint) * -thumbRow.initialSpeed - 1)

        Image {
            id: thumbImage
            required property int index
            width: thumbRepeater.imageWidth
            height: thumbRow.height
            fillMode: Image.PreserveAspectFit
            asynchronous: true
            cache: thumbRow.enableCache
            //sourceSize.width: width
            //sourceSize.height: height
            property int currentThumbFrame: thumbRow.fixedThumbs
                                       ? 0
                                       : thumbRepeater.count < 3
                                         ? (index === 0 ? thumbRepeater.thumbStartFrame : thumbRepeater.thumbEndFrame)
                                         : Math.floor(thumbRow.parentClip.inPoint * thumbRow.initialSpeed
                                                      + Math.round(index * width / thumbRow.parentClip.timeline.scaleFactor) * thumbRow.parentClip.speed)
            horizontalAlignment: thumbRepeater.count < 3
                                 ? (index === 0 ? Image.AlignLeft : Image.AlignRight)
                                 : Image.AlignLeft
            source: {
                const clip = thumbRow.parentClip
                if (thumbRepeater.count >= 3 && (index * width < clip.scrollStart - width || index * width > clip.scrollStart + clip.viewportWidth))
                    return ""
                return `${clip.baseThumbPath}${currentThumbFrame}`
            }
            onStatusChanged: {
                if (status === Image.Ready && (index === 0  || index === thumbRepeater.count - 1)) {
                    thumbPlaceholder.source = source
                }
            }
            Image {
                id: thumbPlaceholder
                visible: parent.status != Image.Ready && (thumbImage.index === 0  || thumbImage.index === thumbRepeater.count - 1)
                anchors.left: parent.left
                anchors.leftMargin: thumbImage.index < thumbRepeater.count - 1 ? 0 : parent.width - thumbRow.thumbWidth - 1
                width: parent.width
                height: parent.height
                horizontalAlignment: Image.AlignLeft
                fillMode: Image.PreserveAspectFit
                asynchronous: true
            }
            Rectangle {
                visible: thumbRepeater.count < 3
                anchors.left: parent.left
                anchors.leftMargin: thumbImage.index === 0 ? thumbRow.thumbWidth: parent.width - thumbRow.thumbWidth - 1
                color: thumbRow.parentClip.color.darker()
                width: 2
                height: parent.height
            }
        }
    }
}
