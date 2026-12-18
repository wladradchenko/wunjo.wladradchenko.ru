/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-FileCopyrightText: 2022 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "renderpresetrepository.hpp"
#include "wunjo_debug.h"
#include "wunjosettings.h"
#include "renderpresetmodel.hpp"
#include "xml/xml.hpp"
#include <KLocalizedString>
#include <QSaveFile>
#include <QDir>
#include <QStandardPaths>
#include <algorithm>
#include <mlt++/MltConsumer.h>
#include <mlt++/MltProfile.h>

namespace {
bool writeProfiles(const QString &path, const QDomDocument &doc, QString &error)
{
    QSaveFile file(path);
    const QByteArray xml = doc.toByteArray();
    if (!file.open(QIODevice::WriteOnly) || file.write(xml) != xml.size() || !file.commit()) {
        error = i18n("Cannot write to file %1", path);
        return false;
    }
    return true;
}

QString customProfilesPath()
{
    return QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/export/customprofiles.xml");
}

bool removeProfile(QDomElement root, const QString &name)
{
    for (auto node = root.firstChildElement("profile"); !node.isNull(); node = node.nextSiblingElement("profile")) {
        if (node.attribute("name") == name) {
            root.removeChild(node);
            return true;
        }
    }
    return false;
}
}

std::unique_ptr<RenderPresetRepository> RenderPresetRepository::instance;
std::once_flag RenderPresetRepository::m_onceFlag;
std::vector<std::pair<int, QString>> RenderPresetRepository::colorProfiles{{601, QStringLiteral("ITU-R BT.601")},
                                                                           {709, QStringLiteral("ITU-R BT.709")},
                                                                           {240, QStringLiteral("SMPTE ST240")},
                                                                           {9, QStringLiteral("ITU-R BT.2020")},
                                                                           {10, QStringLiteral("ITU-R BT.2020")}};
QStringList RenderPresetRepository::m_acodecsList;
QStringList RenderPresetRepository::m_vcodecsList;
QStringList RenderPresetRepository::m_supportedFormats;
static std::map<QString, QString> categoryMap{{QStringLiteral("Generic (HD for web, mobile devices...)"), QStringLiteral("generic")},
                                              {QStringLiteral("Ultra-High Definition (4K)"), QStringLiteral("4k")},
                                              {QStringLiteral("Video with Alpha"), QStringLiteral("alpha")},
                                              {QStringLiteral("Old-TV definition (DVD...)"), QStringLiteral("sd")},
                                              {QStringLiteral("Hardware Accelerated (experimental)"), QStringLiteral("hw")},
                                              {QStringLiteral("Audio only"), QStringLiteral("audio")},
                                              {QStringLiteral("Images sequence"), QStringLiteral("image")},
                                              {QStringLiteral("Custom"), QStringLiteral("custom")},
                                              {QStringLiteral("10 Bit"), QStringLiteral("10bit")},
                                              {QStringLiteral("Lossless/HQ"), QStringLiteral("lossless")}};

RenderPresetRepository::RenderPresetRepository()
{
    refresh();
}

std::unique_ptr<RenderPresetRepository> &RenderPresetRepository::get()
{
    std::call_once(m_onceFlag, [] { instance.reset(new RenderPresetRepository()); });
    return instance;
}

// static
void RenderPresetRepository::checkCodecs(bool forceRefresh)
{
    if (!(m_acodecsList.isEmpty() || m_vcodecsList.isEmpty() || m_supportedFormats.isEmpty() || forceRefresh)) {
        return;
    }
    Mlt::Profile p;
    auto *consumer = new Mlt::Consumer(p, "avformat");
    if (consumer) {
        consumer->set("vcodec", "list");
        consumer->set("acodec", "list");
        consumer->set("f", "list");
        consumer->start();
        consumer->stop();
        m_vcodecsList.clear();
        Mlt::Properties vcodecs(mlt_properties(consumer->get_data("vcodec")));
        m_vcodecsList.reserve(vcodecs.count());
        for (int i = 0; i < vcodecs.count(); ++i) {
            m_vcodecsList << QString(vcodecs.get(i));
        }
        m_acodecsList.clear();
        Mlt::Properties acodecs(mlt_properties(consumer->get_data("acodec")));
        m_acodecsList.reserve(acodecs.count());
        for (int i = 0; i < acodecs.count(); ++i) {
            m_acodecsList << QString(acodecs.get(i));
        }
        m_supportedFormats.clear();
        Mlt::Properties formats(mlt_properties(consumer->get_data("f")));
        m_supportedFormats.reserve(formats.count());
        for (int i = 0; i < formats.count(); ++i) {
            m_supportedFormats << QString(formats.get(i));
        }
        delete consumer;
    }
}

void RenderPresetRepository::refresh(bool fullRefresh)
{
    m_loadError.clear();
    QWriteLocker locker(&m_mutex);
    if (fullRefresh) {
        // Reset all profiles
        m_profiles.clear();
        m_profileCategories.clear();
    }
    // Ensure MLT presets categories exist
    m_profileCategories = {{QStringLiteral("custom"), i18nc("Custom render preset category", "Custom")},
                           {QStringLiteral("10bit"), i18nc("10 Bit color depth category", "10 Bit")},
                           {QStringLiteral("lossless"), i18nc("Lossless rendering category", "Lossless/HQ")}};

    // Local render presets
    QString exportFolder = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/export/");
    QDir directory(exportFolder);
    QStringList fileList = directory.entryList({QStringLiteral("*.xml")}, QDir::Files);

    // Parse our xml profile
    QString exportFile = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("export/profiles.xml"));
    parseFile(exportFile, false);

    // Parse some MLT's profiles
    parseMltPresets();

    // customprofiles needs to be read last
    fileList.removeAll(QStringLiteral("customprofiles.xml"));

    // Parse imported presets
    for (const QString &filename : std::as_const(fileList)) {
        parseFile(directory.absoluteFilePath(filename), true);
    }

    // Parse customprofiles.xml last so custom profiles always override
    // all other profiles
    if (directory.exists(QStringLiteral("customprofiles.xml"))) {
        parseFile(directory.absoluteFilePath(QStringLiteral("customprofiles.xml")), true);
    }
}

void RenderPresetRepository::parseFile(const QString &exportFile, bool editable)
{
    qDebug() << ":::::PARSING FILE: " << exportFile << "\n_______________________";
    QDomDocument doc;
    if (!Xml::docContentFromFile(doc, exportFile, false)) {
        return;
    }
    QDomElement documentElement;
    QDomNodeList groups = doc.elementsByTagName(QStringLiteral("group"));

    if (editable || groups.isEmpty()) {
        QDomElement profiles = doc.documentElement();
        if (editable && profiles.attribute(QStringLiteral("version"), nullptr).toInt() < 1) {
            // this is an old profile version, update it
            QDomDocument newdoc;
            QDomElement newprofiles = newdoc.createElement(QStringLiteral("profiles"));
            newprofiles.setAttribute(QStringLiteral("version"), 1);
            newdoc.appendChild(newprofiles);
            QDomNodeList profilelist = doc.elementsByTagName(QStringLiteral("profile"));
            for (int i = 0; i < profilelist.count(); ++i) {
                QString category = i18nc("Category Name", "Custom");
                QString ext;
                QDomNode parent = profilelist.at(i).parentNode();
                if (!parent.isNull()) {
                    QDomElement parentNode = parent.toElement();
                    if (parentNode.hasAttribute(QStringLiteral("name"))) {
                        category = parentNode.attribute(QStringLiteral("name"));
                    }
                    ext = parentNode.attribute(QStringLiteral("extension"));
                }
                if (!profilelist.at(i).toElement().hasAttribute(QStringLiteral("category"))) {
                    profilelist.at(i).toElement().setAttribute(QStringLiteral("category"), category);
                }
                if (!ext.isEmpty()) {
                    profilelist.at(i).toElement().setAttribute(QStringLiteral("extension"), ext);
                }
                QDomNode n = profilelist.at(i).cloneNode();
                newprofiles.appendChild(newdoc.importNode(n, true));
            }
            if (!writeProfiles(exportFile, newdoc, m_loadError)) {
                return;
            }
            // now that we fixed the file, run this function again
            parseFile(exportFile, editable);
            return;
        }

        QDomNode node = doc.elementsByTagName(QStringLiteral("profile")).at(0);
        if (node.isNull()) {
            return;
        }
        int count = 1;
        while (!node.isNull()) {
            QDomElement profile = node.toElement();
            QString category = profile.attribute(QStringLiteral("category"));
            if (!m_profileCategories.contains(category)) {
                // Probably an old profile version without group id, try to map
                if (!category.isEmpty() && categoryMap.count(category) > 0) {
                    category = categoryMap.at(category);
                }
                if (!category.isEmpty() && !m_profileCategories.contains(category)) {
                    // Check if the category name was translated
                    for (auto &c : categoryMap) {
                        if (i18n(c.first.toUtf8().constData()) == category) {
                            category = c.second;
                            break;
                        }
                    }
                }
                if (category.isEmpty()) {
                    category = QStringLiteral("custom");
                }
            }
            std::unique_ptr<RenderPresetModel> model(new RenderPresetModel(profile, exportFile, editable, category));
            if (model->isValid()) {
                if (m_profiles.count(model->name()) == 0) {
                    m_profiles.insert(std::make_pair(model->name(), std::move(model)));
                } else if (editable) {
                    // Editable items should override existing items
                    m_profiles.erase(model->name());
                    m_profiles.insert(std::make_pair(model->name(), std::move(model)));
                }
            } else {
                qWarning() << "-- IGNORING MALICIOUS RENDER PROFILE: " << model->name() << " AT: " << exportFile;
            }
            node = doc.elementsByTagName(QStringLiteral("profile")).at(count);
            count++;
        }

        return;
    }

    int i = 0;

    while (!groups.item(i).isNull()) {
        documentElement = groups.item(i).toElement();
        QString groupId = documentElement.attribute("id");
        if (!m_profileCategories.contains(groupId)) {
            QString groupName = Xml::getSubTagContent(documentElement, QStringLiteral("name"));
            if (groupName.isEmpty()) {
                groupName = i18nc("Custom render preset category name", "Custom");
            } else {
                // Ensure render categories are translated
                groupName = i18n(groupName.toUtf8().constData());
            }
            m_profileCategories.insert(groupId, groupName);
        }
        QString renderer = documentElement.attribute(QStringLiteral("renderer"), QString());

        QDomNode n = groups.item(i).firstChild();
        while (!n.isNull()) {
            if (n.toElement().tagName() != QLatin1String("profile")) {
                n = n.nextSibling();
                continue;
            }
            QDomElement profile = n.toElement();
            std::unique_ptr<RenderPresetModel> model(new RenderPresetModel(profile, exportFile, editable, groupId, renderer));
            if (!model->isValid()) {
                qWarning() << "-- IGNORING MALICIOUS RENDER PROFILE: " << model->name() << " AT: " << exportFile;
            } else if (m_profiles.count(model->name()) == 0) {
                m_profiles.insert(std::make_pair(model->name(), std::move(model)));
            }
            n = n.nextSibling();
        }
        ++i;
    }
}

QMap<QString, QString> RenderPresetRepository::getAllCategories()
{
    return m_profileCategories;
}

void RenderPresetRepository::parseMltPresets()
{
    QDir root(WunjoSettings::mltpath());
    if (!root.cd(QStringLiteral("../presets/consumer/avformat"))) {
        // Cannot find MLT's presets directory
        qCWarning(WUNJO_LOG) << " / / / WARNING, cannot find MLT's preset folder";
        return;
    }
    if (root.exists(QStringLiteral("lossless"))) {
        QDir baseDir = root.absoluteFilePath(QStringLiteral("lossless"));
        const QStringList profiles = baseDir.entryList(QDir::Files, QDir::Name);
        for (const QString &prof : profiles) {
            std::unique_ptr<RenderPresetModel> model(new RenderPresetModel(QStringLiteral("lossless"), baseDir.absoluteFilePath(prof), prof,
                                                                           QStringLiteral("properties=lossless/%1").arg(prof), true));
            if (model->isValid() && m_profiles.count(model->name()) == 0) {
                m_profiles.insert(std::make_pair(model->name(), std::move(model)));
            }
        }
    }
    if (root.exists(QStringLiteral("ten_bit"))) {
        QString groupName = i18n("10 Bit");
        QDir baseDir = root.absoluteFilePath(QStringLiteral("ten_bit"));
        const QStringList profiles = baseDir.entryList(QDir::Files, QDir::Name);
        for (const QString &prof : profiles) {
            std::unique_ptr<RenderPresetModel> model(
                new RenderPresetModel(QStringLiteral("10bit"), baseDir.absoluteFilePath(prof), prof, QStringLiteral("properties=ten_bit/%1").arg(prof), true));
            if (m_profiles.count(model->name()) == 0) {
                m_profiles.insert(std::make_pair(model->name(), std::move(model)));
            }
        }
    }
    if (root.exists(QStringLiteral("stills"))) {
        QString groupName = i18n("Images sequence");
        QDir baseDir = root.absoluteFilePath(QStringLiteral("stills"));
        QStringList profiles = baseDir.entryList(QDir::Files, QDir::Name);
        for (const QString &prof : std::as_const(profiles)) {
            std::unique_ptr<RenderPresetModel> model(
                new RenderPresetModel(QStringLiteral("image"), baseDir.absoluteFilePath(prof), prof, QStringLiteral("properties=stills/%1").arg(prof), false));
            m_profiles.insert(std::make_pair(model->name(), std::move(model)));
        }
        // Add GIF as image sequence
        std::unique_ptr<RenderPresetModel> model(new RenderPresetModel(QStringLiteral("image"), root.absoluteFilePath(QStringLiteral("GIF")),
                                                                       QStringLiteral("GIF"), QStringLiteral("properties=GIF"), false));
        if (m_profiles.count(model->name()) == 0) {
            m_profiles.insert(std::make_pair(model->name(), std::move(model)));
        }
    }
}

QVector<QString> RenderPresetRepository::getAllPresets() const
{
    QReadLocker locker(&m_mutex);

    QVector<QString> list;
    std::transform(m_profiles.begin(), m_profiles.end(), std::inserter(list, list.begin()), [](const auto &corresp) { return corresp.first; });
    std::sort(list.begin(), list.end());
    return list;
}

std::unique_ptr<RenderPresetModel> &RenderPresetRepository::getPreset(const QString &name)
{
    QReadLocker locker(&m_mutex);
    if (!presetExists(name)) {
        // TODO
        qCWarning(WUNJO_LOG) << "//// WARNING: profile not found: " << name << ". Returning default h264 profile instead.";
        QString default_profile = QStringLiteral("MP4-H264/AAC");
        if (m_profiles.count(default_profile) == 0) {
            qCWarning(WUNJO_LOG) << "//// WARNING: default profile not found: " << default_profile << ". Returning random profile instead.";
            return (*(m_profiles.begin())).second;
        }
        return m_profiles.at(default_profile);
    }
    return m_profiles.at(name);
}

bool RenderPresetRepository::presetExists(const QString &name) const
{
    QReadLocker locker(&m_mutex);
    return m_profiles.count(name) > 0;
}

QString RenderPresetRepository::savePreset(RenderPresetModel *preset, const QString &oldName, QString &error)
{
    const auto path = customProfilesPath();
    QDomDocument doc;
    if (QFileInfo::exists(path) && !Xml::docContentFromFile(doc, path, false)) {
        error = i18n("Cannot read file %1", path);
        return {};
    }
    auto root = doc.documentElement();
    if (root.isNull()) {
        root = doc.createElement("profiles");
        root.setAttribute("version", 1);
        doc.appendChild(root);
    }
    // A rename and replacement must reach disk in a single commit.
    if (!oldName.isEmpty() && oldName != preset->name()) {
        removeProfile(root, oldName);
    }
    const QString name = preset->name();
    removeProfile(root, name);
    root.appendChild(doc.importNode(preset->toXml(), true));
    QDir().mkpath(QFileInfo(path).absolutePath());
    if (!writeProfiles(path, doc, error)) {
        return {};
    }
    refresh(true);
    return name;
}

bool RenderPresetRepository::deletePreset(const QString &name, QString &error)
{
    const auto path = customProfilesPath();
    QDomDocument doc;
    if (!presetExists(name) || !getPreset(name)->editable() || !Xml::docContentFromFile(doc, path, false)
        || !removeProfile(doc.documentElement(), name)) {
        error = i18n("Cannot remove preset %1", name);
        return false;
    }
    if (!writeProfiles(path, doc, error)) {
        return false;
    }
    refresh(true);
    return true;
}
