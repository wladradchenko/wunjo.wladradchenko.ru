// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QStringList>
#include <functional>
#include <optional>

class QObject;
class QWindow;

namespace Prompt {
enum Choice { Primary, Secondary, Cancel };

QString input(QWindow *owner, const QString &title, const QString &label, const QString &value = {}, const QStringList &choices = {});
void error(QWindow *owner, const QString &text, const QString &title = {}, const QString &details = {});
void information(QWindow *owner, const QString &text, const QString &title = {}, const QString &remember = {});
void warning(QWindow *owner, const QString &text, const QString &title = {});
void errorList(QWindow *owner, const QString &text, const QStringList &items, const QString &title = {});
void informationList(QWindow *owner, const QString &text, const QStringList &items, const QString &title = {});

Choice confirm(QWindow *owner, const QString &text, const QString &title = {}, const QString &remember = {});
Choice confirmList(QWindow *owner, const QString &text, const QStringList &items, const QString &title, const QString &action);
Choice choose(QWindow *owner, const QString &text, const QString &title, const QString &primary, const QString &secondary, const QString &remember = {});
Choice chooseOrCancel(QWindow *owner, const QString &text, const QString &title, const QString &primary, const QString &secondary, const QString &cancel = {},
                      const QString &remember = {});

// Always require a fresh, explicit approval. Closing the prompt declines it.
void requestPermission(QWindow *owner, QObject *context, const QString &title, const QString &message, const QString &action,
                       std::function<void(bool)> finished);

std::optional<Choice> rememberedChoice(const QString &key);
void rememberChoice(const QString &key, Choice choice);
void forget(const QString &key);
} // namespace Prompt
