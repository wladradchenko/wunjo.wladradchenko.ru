// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QImage>

class QDomDocument;

namespace ProjectCover {
void embed(QDomDocument &scene, const QImage &frame, const QSize &displaySize);
QImage read(const QString &path);
}
