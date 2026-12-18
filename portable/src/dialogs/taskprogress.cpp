// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "taskprogress.h"
#include "core.h"
#include "project/dialogs/projectdialog.h"
#include <QWindow>
#include <QCoreApplication>
#include <QEventLoop>

TaskProgress::TaskProgress(QObject *parent, QWindow *owner, const QString &title)
    : QObject(parent)
    , m_window(ProjectDialog::createWindow(Core::sharedQmlEngine(), owner, QStringLiteral("TaskProgressWindow"), this))
{
    if (m_window) {
        m_window->setTitle(title);
    }
}

TaskProgress::~TaskProgress() = default;

void TaskProgress::start(const QString &label, int maximum)
{
    if (!m_window) {
        return;
    }
    if (maximum >= 0) {
        m_value = 0;
        m_window->setProperty("maximum", maximum);
        m_window->setProperty("completed", 0);
    }
    if (!label.isEmpty()) {
        m_window->setProperty("message", label);
    }
    m_window->show();
    m_refresh.start();
}

void TaskProgress::advance()
{
    setValue(m_value + 1);
}

void TaskProgress::setValue(int value)
{
    m_value = value;
    if (m_window) {
        m_window->setProperty("completed", value);
        // Loading and OTIO conversion can run synchronously on the GUI thread.
        if (m_refresh.isValid() && m_refresh.elapsed() >= 33) {
            m_refresh.restart();
            QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
        }
    }
}

void TaskProgress::finish()
{
    if (m_window) {
        m_window->hide();
        m_refresh.invalidate();
        m_window->setProperty("message", QString());
        m_window->setProperty("maximum", 0);
        m_window->setProperty("completed", 0);
    }
    m_value = 0;
}
