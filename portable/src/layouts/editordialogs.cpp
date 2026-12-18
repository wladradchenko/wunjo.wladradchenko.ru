// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "editordialogs.h"
#include "core.h"
#include "dialogs/userprompt.h"
#include "project/dialogs/filepicker.h"
#include "project/dialogs/projectdialog.h"
#include <KAboutData>
#include <KConfigGroup>
#include <KLocalizedString>
#include <KNotifyConfig>
#include <KSharedConfig>
#include <QAccessible>
#include <QFileInfo>
#include <QGuiApplication>
#include <QKeyEvent>
#include <QQuickItem>
#include <QQuickWindow>
#include <QStandardPaths>
#include <QTimer>

using namespace Qt::StringLiterals;

namespace {
class NotificationSettings final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList events READ events CONSTANT)
public:
    QVariantList events() const
    {
        QVariantList rows;
        const KConfig defaults(QStandardPaths::locate(QStandardPaths::GenericDataLocation, u"knotifications6/wunjo.notifyrc"_s), KConfig::SimpleConfig);
        const auto groups = defaults.groupList();
        for (const auto &group : groups) {
            if (!group.startsWith(u"Event/"_s)) continue;
            const auto id = group.mid(6);
            const KNotifyConfig event(u"wunjo"_s, id);
            const auto actions = event.readEntry(u"Action"_s).split(u'|');
            rows << QVariantMap{{u"id"_s, id}, {u"name"_s, event.readEntry(u"Name"_s)}, {u"description"_s, event.readEntry(u"Comment"_s)},
                                {u"popup"_s, actions.contains(u"Popup"_s)}, {u"play"_s, actions.contains(u"Sound"_s)},
                                {u"sound"_s, event.readPathEntry(u"Sound"_s)}};
        }
        return rows;
    }

    Q_INVOKABLE QString browse(const QString &path) const
    {
        return FilePicker::open(i18n("Choose a sound"), path, i18n("Audio files (*.ogg *.oga *.wav *.mp3 *.flac);;All files (*)"));
    }

    Q_INVOKABLE QUrl preview(const QString &sound) const
    {
        if (QFileInfo(sound).isFile()) return QUrl::fromLocalFile(sound);
        const auto theme = KSharedConfig::openConfig(u"kdeglobals"_s)->group(u"Sounds"_s).readEntry("Theme", u"ocean"_s);
        for (const auto &name : {theme, u"freedesktop"_s}) {
            for (const auto &ext : {u".oga"_s, u".ogg"_s, u".wav"_s}) {
                const auto path = QStandardPaths::locate(QStandardPaths::GenericDataLocation, u"sounds/"_s + name + u"/stereo/"_s + sound + ext);
                if (!path.isEmpty()) return QUrl::fromLocalFile(path);
            }
        }
        return {};
    }

    Q_INVOKABLE bool apply(const QVariantList &rows)
    {
        KConfig config(u"wunjo.notifyrc"_s, KConfig::NoGlobals);
        for (const auto &row : rows) {
            const auto values = row.toMap();
            const auto id = values.value(u"id"_s).toString();
            const KNotifyConfig event(u"wunjo"_s, id);
            auto group = config.group(u"Event/"_s + id);
            auto actions = event.readEntry(u"Action"_s).split(u'|', Qt::SkipEmptyParts);
            actions.removeAll(u"None"_s);
            for (const auto &action : {u"Sound"_s, u"Popup"_s}) {
                const bool enabled = values.value(action == u"Sound" ? u"play"_s : u"popup"_s).toBool();
                if (!enabled) actions.removeAll(action);
                else if (!actions.contains(action)) actions.append(action);
            }
            const auto updated = actions.isEmpty() ? u"None"_s : actions.join(u'|');
            if (updated != event.readEntry(u"Action"_s)) group.writeEntry("Action", updated);
            const auto sound = values.value(u"sound"_s).toString();
            if (sound != event.readPathEntry(u"Sound"_s)) group.writePathEntry("Sound", sound);
        }
        if (!config.sync()) return false;
        KNotifyConfig::reparseSingleConfiguration(u"wunjo"_s);
        return true;
    }
};

class About final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool kde MEMBER kde CONSTANT)
    Q_PROPERTY(KAboutData app READ app CONSTANT)
    Q_PROPERTY(QString issueTracker READ issueTracker CONSTANT)
public:
    explicit About(bool showKde) : kde(showKde) {}
    KAboutData app() const { return KAboutData::applicationData(); }
    QString issueTracker() const { return app().bugAddress(); }
    const bool kde;
};

class ContextHelp final : public QObject
{
public:
    explicit ContextHelp(QWindow *owner) : QObject(owner)
    {
        QGuiApplication::setOverrideCursor(Qt::WhatsThisCursor);
        qApp->installEventFilter(this);
    }
    ~ContextHelp() override { if (m_active) QGuiApplication::restoreOverrideCursor(); }

private:
    bool eventFilter(QObject *object, QEvent *event) override
    {
        if (event->type() == QEvent::ShortcutOverride && static_cast<QKeyEvent *>(event)->key() == Qt::Key_Escape) {
            event->accept();
            return true;
        }
        const bool escape = event->type() == QEvent::KeyPress && static_cast<QKeyEvent *>(event)->key() == Qt::Key_Escape;
        auto *window = qobject_cast<QQuickWindow *>(object);
        if (!escape && (!window || event->type() != QEvent::MouseButtonPress)) return false;
        qApp->removeEventFilter(this);
        QGuiApplication::restoreOverrideCursor();
        m_active = false;
        deleteLater();
        if (escape) return true;
        const auto pos = static_cast<QMouseEvent *>(event)->position();
        auto *item = window->contentItem();
        while (auto *child = item->childAt(item->mapFromScene(pos).x(), item->mapFromScene(pos).y())) item = child;
        QString text;
        while (item && text.isEmpty()) {
            if (auto *info = QAccessible::queryAccessibleInterface(item)) {
                text = info->text(QAccessible::Help);
                if (text.isEmpty()) text = info->text(QAccessible::Description);
                if (text.isEmpty()) text = info->text(QAccessible::Name);
            }
            item = item->parentItem();
        }
        QTimer::singleShot(0, window, [window, text] {
            Prompt::information(window, text.isEmpty() ? i18n("No help is available for this item.") : text.toHtmlEscaped(), i18n("What's This?"));
        });
        return true;
    }
    bool m_active{true};
};
}

void EditorDialogs::contextHelp(QWindow *owner)
{
    if (!QGuiApplication::overrideCursor() || QGuiApplication::overrideCursor()->shape() != Qt::WhatsThisCursor) {
        new ContextHelp(owner);
    }
}

void EditorDialogs::about(QWindow *owner, bool kde)
{
    ProjectDialog::open(Core::sharedQmlEngine(), owner, owner, u"EditorAboutWindow"_s, std::make_unique<About>(kde));
}

void EditorDialogs::notifications(QWindow *owner)
{
    ProjectDialog::open(Core::sharedQmlEngine(), owner, owner, u"NotificationWindow"_s, std::make_unique<NotificationSettings>(), {}, Qt::ApplicationModal);
}

#include "editordialogs.moc"
