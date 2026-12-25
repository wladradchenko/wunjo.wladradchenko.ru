// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtTest
import QtQuick3D
import QtQuick3D.AssetUtils
import QtQuick.Timeline

TestCase {
    name: "CraftQuick3D"

    RuntimeLoader {
        id: loader
        source: "slide.gltf"
    }

    function test_seekImportedAnimation() {
        compare(loader.status, RuntimeLoader.Success, loader.errorString)
        // A build without Timeline still imports the triangle successfully.
        const animation = findChild(loader, "Slide")
        verify(animation instanceof TimelineAnimation, "RuntimeLoader did not create the glTF animation")
        animation.stop()
        const timeline = animation.target
        verify(timeline instanceof Timeline)
        verify(timeline.keyframeGroups.length > 0)
        const triangle = timeline.keyframeGroups[0].target
        verify(triangle instanceof Node)
        timeline.currentFrame = 500
        fuzzyCompare(triangle.x, 1, 0.001)
        timeline.currentFrame = 0
        fuzzyCompare(triangle.x, 0, 0.001)
    }
}
