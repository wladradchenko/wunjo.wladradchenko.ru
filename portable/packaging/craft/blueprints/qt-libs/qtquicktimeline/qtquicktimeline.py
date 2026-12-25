# SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
# SPDX-License-Identifier: BSD-2-Clause

"""Build Qt Quick Timeline with the same Qt release and toolchain as Craft."""

import info
from Blueprints.CraftPackageObject import CraftPackageObject
from VersionInfo import VersionInfo

qt6 = CraftPackageObject.get("libs/qt6")


class subinfo(info.infoclass):
    def setTargets(self):
        self.versionInfo = VersionInfo(subinfo=self, fileName=qt6.filePath / "version.ini")
        self.versionInfo.setDefaultValues()
        self.defaultTarget = CraftPackageObject.get("libs/qt6/qtbase").subinfo.buildTarget

    def setDependencies(self):
        self.runtimeDependencies["libs/qt6/qtbase"] = None
        self.runtimeDependencies["libs/qt6/qtdeclarative"] = None


class Package(qt6.pattern):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.subinfo.options.package.disableBinaryCache = True
