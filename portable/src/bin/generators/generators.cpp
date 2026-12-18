/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "generators.h"
#include "core.h"
#include "doc/kthumb.h"
#include "wunjosettings.h"
#include "klocalizedstring.h"
#include "profiles/profilemodel.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "assets/view/assetparameterview.hpp"
#include "dialogs/userprompt.h"
#include "project/dialogs/projectdialog.h"
#include "xml/xml.hpp"

#include <QBuffer>
#include <QDir>
#include <QDomDocument>
#include "widgets/menumodel.h"
#include <QStandardPaths>

#include <KRecentDirs>
#include <memory>
#include <mlt++/MltConsumer.h>
#include <mlt++/MltProducer.h>
#include <mlt++/MltProfile.h>
#include <mlt++/MltTractor.h>

using namespace Qt::StringLiterals;

Generators::Generators(const QString &path)
    : ClipDuration(pCore->timecode(), WunjoSettings::frametimecode())
{
    QDomDocument doc;
    if (!Xml::docContentFromFile(doc, path, false)) {
        return;
    }
    QDomElement base = doc.documentElement();
    if (base.tagName() != u"generator") {
        return;
    }
    const auto tag = base.attribute(u"tag"_s);
    m_producer = std::make_unique<Mlt::Producer>(pCore->getProjectProfile(), tag.toUtf8().constData());
    if (!m_producer->is_valid()) {
        return;
    }
    m_refreshDuration = base.hasAttribute(u"updateonduration"_s);
    if (base.attribute(u"type"_s).contains(u"audio")) {
        m_audioCondition.insert(u"audio"_s, {});
    } else {
        for (auto param = base.firstChildElement(u"parameter"_s); !param.isNull(); param = param.nextSiblingElement(u"parameter"_s)) {
            if (param.hasAttribute(u"audio"_s)) {
                m_audioCondition.insert(param.attribute(u"name"_s), param.attribute(u"audio"_s).split(QLatin1Char(';'), Qt::SkipEmptyParts));
            }
        }
    }
    auto properties = std::make_unique<Mlt::Properties>(m_producer->get_properties());
    auto model = std::make_shared<AssetParameterModel>(std::move(properties), base, tag, ObjectId());
    m_view = std::make_unique<AssetParameterView>(this);
    m_view->setModel(model, QSize(1920, 1080));
    connect(model.get(), &AssetParameterModel::modelChanged, this, &Generators::updateProducer);
    const int frames = qMax(1, pCore->timecode().getFrameCount(WunjoSettings::color_duration()));
    const auto folder = KRecentDirs::dir(u":WunjoClipFolder"_s);
    m_initial = {{u"title"_s, i18n(base.firstChildElement(u"name"_s).text().toUtf8().constData())},
                 {u"duration"_s, frames},
                 {u"parameters"_s, QVariant::fromValue(m_view.get())},
                 {u"folder"_s, QUrl::fromLocalFile(folder.isEmpty() ? QDir::homePath() : folder)}};
    if (m_refreshDuration) {
        updateDuration(frames);
    } else {
        updateProducer();
    }
}

Generators::~Generators() = default;

QUrl Generators::run(QWindow *owner)
{
    if (!m_view) {
        Prompt::error(owner, i18n("Cannot load generator"));
        return {};
    }
    ProjectDialog::exec(Core::sharedQmlEngine(), owner, u"GeneratorWindow"_s, this);
    return m_saved;
}

void Generators::updateProducer()
{
    const auto size = pCore->getCurrentFrameSize().scaled(960, 540, Qt::KeepAspectRatio);
    const QImage frame = KThumb::getFrame(m_producer.get(), 0, size.width(), size.height());
    QBuffer buffer;
    buffer.open(QIODevice::WriteOnly);
    frame.save(&buffer, "PNG");
    m_preview = QUrl::fromEncoded(QByteArray("data:image/png;base64,").append(buffer.data().toBase64()));
    Q_EMIT previewChanged();
}

// static
void Generators::getGenerators(const QStringList &producers, MenuModel *menu)
{
    const QStringList generatorFolders =
        QStandardPaths::locateAll(QStandardPaths::AppDataLocation, QStringLiteral("generators"), QStandardPaths::LocateDirectory);
    const QStringList filters = QStringList() << QStringLiteral("*.xml");
    QStringList parsedGenerators;
    for (const QString &folder : generatorFolders) {
        QDir directory(folder);
        const QStringList filenames = directory.entryList(filters, QDir::Files);
        for (const QString &fname : filenames) {
            if (parsedGenerators.contains(fname)) {
                continue;
            }
            parsedGenerators << fname;
            QPair<QString, QString> result = parseGenerator(directory.absoluteFilePath(fname), producers);
            if (!result.first.isEmpty()) {
                QAction *action = menu->addAction(i18n(result.first.toUtf8().data()));
                action->setData(result.second);
            }
        }
    }
}

// static
QPair<QString, QString> Generators::parseGenerator(const QString &path, const QStringList &producers)
{
    QPair<QString, QString> result;
    QDomDocument doc;
    if (!Xml::docContentFromFile(doc, path, false)) {
        return result;
    }

    QDomElement base = doc.documentElement();
    if (base.tagName() == QLatin1String("generator")) {
        QString generatorTag = base.attribute(QStringLiteral("tag"));
        if (producers.contains(generatorTag)) {
            result.first = base.firstChildElement(QStringLiteral("name")).text();
            result.second = path;
        }
    }
    return result;
}

void Generators::updateDuration(int duration)
{
    if (m_refreshDuration && duration > 0) {
        m_producer->set("length", duration);
        m_producer->set_in_and_out(0, duration - 1);
        updateProducer();
    }
}

bool Generators::save(const QUrl &url, int duration)
{
    if (!m_view || !url.isLocalFile() || duration < 1) {
        return false;
    }
    Mlt::Tractor tractor(pCore->getProjectProfile());
    Mlt::Playlist playlist(pCore->getProjectProfile());
    m_producer->set("length", duration);
    m_producer->set_in_and_out(0, duration - 1);
    playlist.append(*m_producer);
    tractor.set_track(playlist, 0);
    if (!hasAudio()) {
        Mlt::Producer track(tractor.track(0));
        track.set("hide", 2);
    }
    QReadLocker lock(&pCore->xmlMutex);
    Mlt::Consumer output(pCore->getProjectProfile(), "xml", url.toLocalFile().toUtf8().constData());
    if (!output.is_valid() || output.connect(tractor) != 0 || output.run() != 0 || QFileInfo(url.toLocalFile()).size() <= 0) {
        return false;
    }
    m_saved = url;
    return true;
}

bool Generators::hasAudio() const
{
    for (auto it = m_audioCondition.cbegin(); it != m_audioCondition.cend(); ++it) {
        if (it.value().isEmpty() || it.value().contains(QString::fromUtf8(m_producer->get(it.key().toUtf8().constData())))) {
            return true;
        }
    }
    return false;
}
