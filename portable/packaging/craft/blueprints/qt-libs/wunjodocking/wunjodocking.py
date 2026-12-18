# SPDX-License-Identifier: BSD-2-Clause
"""KDDockWidgets with the Qt Quick frontend and the inactive tab fix used by Wunjo."""

import info
from Package.CMakePackageBase import CMakePackageBase
from Utils import CraftHash


class subinfo(info.infoclass):
    def setTargets(self):
        version = "2.4.1"
        self.defaultTarget = version
        self.targets[version] = f"https://github.com/KDAB/KDDockWidgets/releases/download/v{version}/kddockwidgets-{version}.tar.gz"
        self.targetInstSrc[version] = f"KDDockWidgets-{version}"
        self.targetDigests[version] = (["5cd9495d9316cf6cc937bb328a7fd491c3248ef2469cfa42511f1039f6148aca"], CraftHash.HashAlgorithm.SHA256)
        self.patchToApply[version] = [("../../../../../tests/quickworkspace/kddockwidgets-2.4.patch", 1)]
        self.description = "KDDockWidgets with the Qt Quick frontend"

    def setDependencies(self):
        self.runtimeDependencies["libs/qt/qtbase"] = None
        self.runtimeDependencies["libs/qt/qtdeclarative"] = None


class Package(CMakePackageBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.subinfo.options.configure.args += [
            "-DKDDockWidgets_QT6=ON",
            "-DKDDockWidgets_FRONTENDS=qtquick",
            "-DKDDockWidgets_NO_SPDLOG=ON",
            "-DKDDockWidgets_EXAMPLES=OFF",
        ]
