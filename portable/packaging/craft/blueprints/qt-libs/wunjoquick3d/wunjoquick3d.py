# SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
# SPDX-License-Identifier: BSD-2-Clause

"""Give the animation-enabled Qt Quick 3D build its own Craft package identity."""

import info
from Blueprints.CraftPackageObject import CraftPackageObject
from VersionInfo import VersionInfo

qt6 = CraftPackageObject.get("libs/qt6")


class subinfo(info.infoclass):
    def setTargets(self):
        self.versionInfo = VersionInfo(subinfo=self, fileName=qt6.filePath / "version.ini")
        self.versionInfo.setDefaultValues(packageName="qtquick3d")
        self.defaultTarget = CraftPackageObject.get("libs/qt6/qtbase").subinfo.buildTarget

    def setDependencies(self):
        self.runtimeDependencies["libs/qt6/qtbase"] = None
        self.runtimeDependencies["libs/qt6/qtdeclarative"] = None
        self.runtimeDependencies["libs/qt6/qtshadertools"] = None
        self.runtimeDependencies["qt-libs/qtquicktimeline"] = None


class Package(qt6.pattern):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # KDE's prebuilt AssetUtils omits animation support. Make Qt's optional
        # lookup mandatory so a missing Timeline cannot silently disable it.
        self.subinfo.options.package.disableBinaryCache = True
        self.subinfo.options.configure.args += ["-DCMAKE_REQUIRE_FIND_PACKAGE_Qt6QuickTimeline=ON"]
