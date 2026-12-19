// SPDX-License-Identifier: GPL-3.0-only
#include "motionselection.h"

using namespace Qt::StringLiterals;

QVariantList MotionSelection::load(const QImage &image, const QJsonObject &colors)
{
    m_image = image.convertToFormat(QImage::Format_ARGB32);
    m_elements.clear();
    QHash<QRgb, QRect> bounds;
    for (auto it = colors.begin(); it != colors.end(); ++it) {
        m_elements.insert(0xff000000u | QRgb(it.value().toInt()), it.key());
    }
    for (int y = 0; y < m_image.height(); ++y) {
        const auto *row = reinterpret_cast<const QRgb *>(m_image.constScanLine(y));
        for (int x = 0; x < m_image.width(); ++x) {
            if (m_elements.contains(row[x])) {
                bounds[row[x]] |= QRect(x, y, 1, 1);
            }
        }
    }
    QVariantList elements;
    const double width = m_image.width();
    const double height = m_image.height();
    for (auto it = colors.begin(); it != colors.end(); ++it) {
        const QRect rect = bounds.value(0xff000000u | QRgb(it.value().toInt()));
        if (!rect.isEmpty()) {
            elements.append(QVariantMap{{u"id"_s, it.key()}, {u"x"_s, rect.x() / width}, {u"y"_s, rect.y() / height},
                                        {u"width"_s, rect.width() / width}, {u"height"_s, rect.height() / height}});
        }
    }
    return elements;
}

QString MotionSelection::pick(double x, double y) const
{
    if (m_image.isNull() || !(x >= 0 && y >= 0 && x < 1 && y < 1)) {
        return {};
    }
    return m_elements.value(m_image.pixel(int(x * m_image.width()), int(y * m_image.height())));
}
