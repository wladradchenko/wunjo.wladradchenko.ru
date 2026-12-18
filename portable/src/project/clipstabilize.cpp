/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-FileCopyrightText: 2011 Marco Gittler <marco@gitma.de>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "clipstabilize.h"
#include "assets/model/assetparametermodel.hpp"
#include "assets/view/assetparameterview.hpp"
#include "core.h"
#include "dialogs/projectdialog.h"
#include "effects/effectsrepository.hpp"
#include "mainwindow.h"

#include <KLocalizedString>
#include <KMessageWidget>
#include <QStandardPaths>
#include <mlt++/Mlt.h>

std::optional<ClipStabilize::Parameters> ClipStabilize::requestParameters()
{
    const QString filterName = QStringLiteral("vidstab");
    const auto &repository = EffectsRepository::get();
    auto filter = repository->exists(filterName) ? repository->getEffect(filterName) : nullptr;
    if (!filter || !filter->is_valid()) {
        pCore->displayBinMessage(i18n("The vidstab filter is not available."), KMessageWidget::Warning);
        return std::nullopt;
    }

    auto properties = std::make_unique<Mlt::Properties>(filter->get_properties());
    auto model = std::make_shared<AssetParameterModel>(std::move(properties), repository->getXml(filterName), filterName, ObjectId());
    const QString presetFile = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/effects/presets/vidstab.json");
    const auto last = model->loadPreset(presetFile, i18n("Last setting"));
    if (!last.isEmpty()) {
        model->setParameters(last);
    }
    AssetParameterView view;
    view.setModel(model, QSize(1920, 1080));
    bool accepted = false;
    QObject::connect(&view, &StackItem::command, &view, [&accepted](const QString &command) {
        if (command == QLatin1String("configure")) {
            pCore->window()->manageClipJobs(AbstractTask::STABILIZEJOB);
        } else if (command == QLatin1String("accept")) {
            accepted = true;
        }
    });
    ProjectDialog::exec(Core::sharedQmlEngine(), pCore->window()->editorWindow(), QStringLiteral("StabilizeWindow"), &view);
    if (!accepted) {
        return std::nullopt;
    }
    const auto fields = model->getAllParameters();
    return Parameters(fields.cbegin(), fields.cend());
}
