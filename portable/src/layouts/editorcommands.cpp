// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "editorcommands.h"
#include "keysequencehandler.h"

#include <KActionCategory>
#include <KActionCollection>
#include <KFuzzyMatcher>
#include <KLocalizedString>
#include <algorithm>
#include <QAction>
#include <QKeyEvent>
#include <QShortcut>
#include <QTimer>
#include <QWindow>
#include <utility>

using namespace Qt::StringLiterals;

// KActionCollection::changed also covers takeAction(), which can leave the
// previous QAction alive. Group batches of insertions into one reconciliation.
class EditorCommands::WindowShortcuts final : public QObject
{
public:
    WindowShortcuts(KActionCollection *collection, QWindow *window)
        : QObject(window)
        , m_collection(collection)
        , m_window(window)
    {
        m_refresh.setSingleShot(true);
        connect(&m_refresh, &QTimer::timeout, this, &WindowShortcuts::sync);
        connect(collection, &KActionCollection::changed, this, [this] { m_refresh.start(); });
        sync();
    }

    ~WindowShortcuts() override { qDeleteAll(m_bindings); }

private:
    void sync()
    {
        const auto actions = m_collection->actions();
        QSet<QAction *> current(actions.cbegin(), actions.cend());
        for (auto it = m_bindings.begin(); it != m_bindings.end();) {
            auto *action = it.key();
            if (current.remove(action)) {
                ++it;
            } else {
                disconnect(action, nullptr, this, nullptr);
                delete it.value();
                it = m_bindings.erase(it);
            }
        }
        for (auto *action : current) {
            m_bindings.insert(action, nullptr);
            connect(action, &QAction::changed, this, [this, action] { update(action); });
            connect(action, &QObject::destroyed, this, [this, action] { delete m_bindings.take(action); });
            update(action);
        }
    }

    void update(QAction *action)
    {
        auto &shortcut = m_bindings[action];
        auto keys = action->shortcuts();
        keys.removeAll(QKeySequence());
        if (keys.isEmpty()) {
            delete std::exchange(shortcut, nullptr);
            return;
        }
        if (!shortcut) {
            shortcut = new QShortcut(m_window);
            connect(shortcut, &QShortcut::activated, action, [this, action] {
                if (m_collection->action(action->objectName()) == action) {
                    action->trigger();
                }
            });
        }
        if (shortcut->keys() != keys) {
            shortcut->setKeys(keys);
        }
        shortcut->setAutoRepeat(action->autoRepeat());
        shortcut->setEnabled(action->isEnabled() && action->isVisible());
    }

    KActionCollection *const m_collection;
    QWindow *const m_window;
    QHash<QAction *, QShortcut *> m_bindings;
    QTimer m_refresh;
};

EditorCommands::EditorCommands()
{
    setXMLFile(u"ui.rc"_s, false, false);
    category(u"monitor"_s, i18n("Monitor"));
    category(u"addclip"_s, i18n("Add Clip"));
    category(u"guidecategorynumber"_s, i18n("Add Marker by Category Number"));
    category(u"navandplayback"_s, i18n("Navigation and Playback"));
    category(u"bintags"_s, i18n("Bin Tags"));
}

void EditorCommands::loadLayout()
{
    const auto file = xmlFile();
    loadStandardsXmlFile();
    setXMLFile(file, true);
}

EditorCommands::~EditorCommands()
{
    delete m_shortcuts.data();
}

KActionCategory *EditorCommands::category(const QString &id, const QString &label)
{
    auto &group = m_categories[id];
    if (!group) {
        group = new KActionCategory(label, actionCollection());
    }
    return group;
}

QList<QAction *> EditorCommands::categoryActions(const QString &id) const
{
    auto *group = m_categories.value(id);
    return group ? group->actions() : QList<QAction *>{};
}

void EditorCommands::add(const QString &id, QAction *action, const QKeySequence &shortcut, KActionCategory *category)
{
    if (category) {
        category->addAction(id, action);
    } else {
        actionCollection()->addAction(id, action);
    }
    actionCollection()->setDefaultShortcut(action, shortcut);
    m_mappable.insert(id);
}

void EditorCommands::add(const QString &id, QAction *action, const QKeySequence &shortcut, const QString &category)
{
    add(id, action, shortcut, m_categories.value(category));
}

QAction *EditorCommands::add(const QString &id, const QString &text, const QObject *receiver, const char *member, const QIcon &icon,
                             const QKeySequence &shortcut, KActionCategory *category)
{
    auto *command = new QAction(icon, text, actionCollection());
    add(id, command, shortcut, category);
    QObject::connect(command, SIGNAL(triggered(bool)), receiver, member);
    return command;
}

QAction *EditorCommands::add(const QString &id, const QString &text, const QObject *receiver, const char *member, const QIcon &icon,
                             const QKeySequence &shortcut, const QString &category)
{
    return add(id, text, receiver, member, icon, shortcut, m_categories.value(category));
}

QMap<QString, QString> EditorCommands::mappableActions() const
{
    QMap<QString, QString> result;
    const auto actions = actionCollection()->actions();
    for (auto *action : actions) {
        if (m_mappable.contains(action->objectName())) {
            result.insert(KLocalizedString::removeAcceleratorMarker(action->text()), action->objectName());
        }
    }
    return result;
}

QVariantList EditorCommands::search(const QString &query) const
{
    struct Match {
        QAction *action;
        QString label;
        int score;
    };
    const auto pattern = query.trimmed();
    const auto actions = actionCollection()->actions();
    QList<Match> matches;
    matches.reserve(actions.size());
    for (auto *action : actions) {
        if (!action->isEnabled() || !action->isVisible() || action->isSeparator() || action->objectName() == u"open_kcommand_bar") {
            continue;
        }
        auto label = KLocalizedString::removeAcceleratorMarker(action->text()).trimmed();
        if (label.isEmpty()) {
            continue;
        }
        // Show commands with shortcuts ahead of numeric presets until the user starts typing.
        int score = action->shortcut().isEmpty() ? 0 : 1;
        if (!pattern.isEmpty()) {
            const auto match = KFuzzyMatcher::match(pattern, label);
            if (!match.matched) {
                continue;
            }
            score = match.score;
        }
        matches.append({action, std::move(label), score});
    }
    std::stable_sort(matches.begin(), matches.end(), [](const Match &left, const Match &right) {
        return left.score != right.score ? left.score > right.score : QString::compare(left.label, right.label, Qt::CaseInsensitive) < 0;
    });
    QVariantList rows;
    rows.reserve(matches.size());
    for (const auto &match : std::as_const(matches)) {
        rows.append(QVariantMap{{u"command"_s, QVariant::fromValue(match.action)}, {u"label"_s, match.label},
                                {u"shortcut"_s, match.action->shortcut().toString(QKeySequence::NativeText)}});
    }
    return rows;
}

EditorCommands::Shortcuts EditorCommands::shortcuts() const
{
    Shortcuts result;
    const auto actions = actionCollection()->actions();
    result.reserve(actions.size());
    for (auto *action : actions) {
        result.insert(action->objectName(), action->shortcuts());
    }
    return result;
}

void EditorCommands::restoreShortcuts(const Shortcuts &saved)
{
    // Toolbar reconstruction can replace actions or put their default keys
    // back. An intentionally unassigned shortcut is part of the snapshot.
    bool changed = false;
    for (auto it = saved.cbegin(); it != saved.cend(); ++it) {
        auto *command = actionCollection()->action(it.key());
        if (command && command->shortcuts() != it.value()) {
            command->setShortcuts(it.value());
            changed = true;
        }
    }
    if (changed) {
        actionCollection()->writeSettings();
    }
}

void EditorCommands::bindShortcuts(QWindow *window)
{
    if (m_shortcuts && m_shortcuts->parent() == window) {
        return;
    }
    delete m_shortcuts.data();
    if (window) {
        m_shortcuts = new WindowShortcuts(actionCollection(), window);
    }
}

bool EditorCommands::triggerMonitorShortcut(const QKeyEvent &event) const
{
    // A fullscreen monitor is a separate window. The numeric keypad and
    // shifted symbols (e.g. Shift+5 for %) follow the shortcut recorder.
    auto modifiers = event.modifiers() & ~Qt::KeypadModifier;
    if (!WunjoKeySequence::isShiftAsModifierAllowed(event.key())) {
        modifiers &= ~Qt::ShiftModifier;
    }
    const QKeySequence sequence(QKeyCombination(modifiers, Qt::Key(event.key())));
    const auto collections = KActionCollection::allCollections();
    for (const auto *collection : collections) {
        const auto actions = collection->actions();
        for (auto *action : actions) {
            if (action->isEnabled() && action->isVisible() && (!event.isAutoRepeat() || action->autoRepeat()) && action->shortcuts().contains(sequence)) {
                action->trigger();
                return true;
            }
        }
    }
    return false;
}
