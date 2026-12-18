// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "userprompt.h"
#include "core.h"
#include "project/dialogs/clipjobdialog.h"
#include "project/dialogs/projectdialog.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <KSharedConfig>
#include <QGuiApplication>
#include <QPointer>
#include <QWindow>

using namespace Qt::StringLiterals;

namespace {
KConfigGroup preferences()
{
    return KConfigGroup(KSharedConfig::openConfig(), u"Notification Messages"_s);
}

enum class Kind { Information, Error, Warning, Question, Permission };

class PromptSession final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap initial MEMBER initial CONSTANT)
public:
    PromptSession(Kind kind, const QString &title, const QString &text)
    {
        const bool error = kind == Kind::Error;
        const bool warning = kind == Kind::Warning;
        const bool question = kind == Kind::Question || kind == Kind::Permission;
        const QString caption = error ? i18n("Error") : warning ? i18n("Warning") : question ? i18n("Question") : i18n("Information");
        initial = {{u"title"_s, title.isEmpty() ? caption : title},
                   {u"text"_s, text},
                   {u"symbol"_s, error || warning ? u"dialog-warning"_s : u"dialog-information"_s},
                   {u"primary"_s, i18n("OK")},
                   {u"permission"_s, kind == Kind::Permission}};
    }

    Q_INVOKABLE void answer(int index, bool remember)
    {
        choice = index == 0 ? Prompt::Primary : index == 1 ? Prompt::Secondary : Prompt::Cancel;
        save = remember && choice != Prompt::Cancel;
    }

    QVariantMap initial;
    Prompt::Choice choice{Prompt::Cancel};
    bool save{false};
};

Prompt::Choice run(QWindow *owner, PromptSession &session, const QString &key = {})
{
    const bool twoActions = session.initial.contains(u"secondary"_s);
    if (!key.isEmpty()) {
        if (twoActions) {
            if (auto saved = Prompt::rememberedChoice(key)) {
                return *saved;
            }
        } else if (!preferences().readEntry(key, true)) {
            return Prompt::Primary;
        }
        session.initial.insert(u"remember"_s, true);
    }
    // A two-way question without a separate Cancel button used the second action on Escape.
    if (twoActions && !session.initial.contains(u"cancel"_s)) {
        session.choice = Prompt::Secondary;
    }
    ProjectDialog::exec(Core::sharedQmlEngine(), owner ? owner : QGuiApplication::focusWindow(), u"UserPromptWindow"_s, &session);
    if (session.save && !key.isEmpty()) {
        if (twoActions) {
            Prompt::rememberChoice(key, session.choice);
        } else {
            // KDE stores "do not show again" as false for one-action messages.
            auto config = preferences();
            config.writeEntry(key, false);
            config.sync();
        }
    }
    return session.choice;
}
} // namespace

namespace Prompt {
std::optional<Choice> rememberedChoice(const QString &key)
{
    const auto config = preferences();
    if (!config.hasKey(key)) {
        return std::nullopt;
    }
    return config.readEntry(key, false) ? Primary : Secondary;
}

void rememberChoice(const QString &key, Choice choice)
{
    if (!key.isEmpty() && choice != Cancel) {
        auto config = preferences();
        config.writeEntry(key, choice == Primary);
        config.sync();
    }
}

void forget(const QString &key)
{
    auto config = preferences();
    config.deleteEntry(key);
    config.sync();
}

void error(QWindow *owner, const QString &text, const QString &title, const QString &details)
{
    PromptSession session(Kind::Error, title, text);
    session.initial.insert(u"details"_s, details);
    run(owner, session);
}

void information(QWindow *owner, const QString &text, const QString &title, const QString &remember)
{
    PromptSession session(Kind::Information, title, text);
    run(owner, session, remember);
}

void warning(QWindow *owner, const QString &text, const QString &title)
{
    PromptSession session(Kind::Warning, title, text);
    run(owner, session);
}

void errorList(QWindow *owner, const QString &text, const QStringList &items, const QString &title)
{
    PromptSession session(Kind::Error, title, text);
    session.initial.insert(u"items"_s, items);
    run(owner, session);
}

void informationList(QWindow *owner, const QString &text, const QStringList &items, const QString &title)
{
    PromptSession session(Kind::Information, title, text);
    session.initial.insert(u"items"_s, items);
    run(owner, session);
}

Choice confirm(QWindow *owner, const QString &text, const QString &title, const QString &remember)
{
    PromptSession session(Kind::Warning, title, text);
    session.initial.insert(u"primary"_s, i18n("Continue"));
    session.initial.insert(u"cancel"_s, i18n("Cancel"));
    return run(owner, session, remember);
}

Choice confirmList(QWindow *owner, const QString &text, const QStringList &items, const QString &title, const QString &action)
{
    PromptSession session(Kind::Warning, title, text);
    session.initial.insert(u"items"_s, items);
    session.initial.insert(u"primary"_s, action);
    session.initial.insert(u"cancel"_s, i18n("Cancel"));
    return run(owner, session);
}

Choice choose(QWindow *owner, const QString &text, const QString &title, const QString &primary, const QString &secondary, const QString &remember)
{
    PromptSession session(Kind::Question, title, text);
    session.initial.insert(u"primary"_s, primary);
    session.initial.insert(u"secondary"_s, secondary);
    return run(owner, session, remember);
}

Choice chooseOrCancel(QWindow *owner, const QString &text, const QString &title, const QString &primary, const QString &secondary, const QString &cancel,
                      const QString &remember)
{
    PromptSession session(Kind::Warning, title, text);
    session.initial.insert(u"primary"_s, primary);
    session.initial.insert(u"secondary"_s, secondary);
    session.initial.insert(u"cancel"_s, cancel.isEmpty() ? i18n("Cancel") : cancel);
    return run(owner, session, remember);
}

void requestPermission(QWindow *owner, QObject *context, const QString &title, const QString &message, const QString &action,
                       std::function<void(bool)> finished)
{
    auto session = std::make_unique<PromptSession>(Kind::Permission, title, message);
    session->initial.insert(u"primary"_s, action);
    session->initial.insert(u"cancel"_s, i18n("Cancel"));
    auto *result = session.get();
    ProjectDialog::open(
        Core::sharedQmlEngine(), owner, context, u"UserPromptWindow"_s, std::move(session),
        [guard = QPointer<QObject>(context), result, finished = std::move(finished)] {
            if (guard) {
                finished(result->choice == Primary);
            }
        },
        Qt::WindowModal);
}
} // namespace Prompt

#include "userprompt.moc"

QString Prompt::input(QWindow *owner, const QString &title, const QString &label, const QString &value, const QStringList &choices)
{
    ClipJobDialog draft({{u"title"_s, title}, {u"label"_s, label}, {u"value"_s, value}, {u"choices"_s, choices}});
    ProjectDialog::exec(Core::sharedQmlEngine(), owner, u"FormWindow"_s, &draft);
    return draft.result() ? draft.result()->value(u"value"_s).toString() : QString();
}
