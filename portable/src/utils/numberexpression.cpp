/*
    SPDX-FileCopyrightText: 2011 Till Theato <root@ttill.de>
    SPDX-FileCopyrightText: 2011 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "numberexpression.hpp"
#include <QLocale>
#include <QStack>

namespace {
int getOperatorPriority(const QChar op)
{
    if (op == '+' || op == '-') return 1;
    if (op == '*' || op == '/') return 2;
    return 0;
}

QValidator::State calculate(QStack<double> &nums, QStack<QChar> &ops)
{

    if (nums.length() < 2 || ops.isEmpty()) return QValidator::Intermediate;
    double b = nums.pop();
    double a = nums.pop();
    QChar op = ops.pop();

    double result;
    if (op == '+')
        result = a + b;
    else if (op == '-')
        result = a - b;
    else if (op == '*')
        result = a * b;
    else if (op == '/' && b != 0)
        result = a / b;
    else
        return QValidator::Invalid;

    nums.push(result);
    return QValidator::Acceptable;
}

bool isOperator(const QChar op)
{
    return op == '+' || op == '-' || op == '*' || op == '/' || op == '(' || op == ')';
}

}

double NumberExpression::evaluate(const QString &expr, QValidator::State &state)
{
    state = QValidator::Acceptable;
    QStack<double> nums;
    QStack<QChar> ops;
    QChar prevValidChar = ' ';
    QChar nowValidChar = ' ';
    bool prevIsValue = false;
    QLocale locale = QLocale::system();
    int i = 0;
    while (i < expr.length()) {
        QChar c = expr[i];
        if (c.isSpace()) {
            i++;
            continue;
        }
        prevValidChar = nowValidChar;
        nowValidChar = c;

        // numbers
        //  check for normal number || check for negative number
        if (c.isDigit() || c == locale.decimalPoint() || (c == '-' && (prevValidChar == ' ' || isOperator(prevValidChar)))) {
            if (prevIsValue) {
                state = QValidator::Invalid;
                return 0;
            }

            QString str;
            do {
                str.append(expr[i]);
                i++;
            } while (i < expr.length() && (expr[i].isDigit() || expr[i] == locale.decimalPoint()));

            bool ok;
            double result = locale.toDouble(str, &ok);
            if (!ok) {
                state = QValidator::Intermediate;
                return 0;
            }
            nums.push(result);
            prevIsValue = true;
            continue;
        }

        // operators
        if (!prevIsValue && prevValidChar != '(' && prevValidChar != ')' && c != '(') {
            state = QValidator::Invalid;
            return 0;
        }
        prevIsValue = c == ')';

        if (c == '(') {
            ops.push(c);
            i++;
            continue;
        }
        if (c == ')') {
            while (!ops.isEmpty() && ops.top() != '(') {
                state = calculate(nums, ops);
                if (state != QValidator::Acceptable) return 0;
            }
            if (ops.isEmpty()) {
                state = QValidator::Intermediate;
                return 0;
            }
            ops.pop();

            i++;
            continue;
        }

        while (!ops.isEmpty() && getOperatorPriority(ops.top()) >= getOperatorPriority(c)) {
            state = calculate(nums, ops);
            if (state != QValidator::Acceptable) return 0;
        }
        ops.push(c);
        i++;
    }

    while (!ops.isEmpty()) {
        state = calculate(nums, ops);
        if (state != QValidator::Acceptable) return 0;
    }

    if (nums.length() != 1) {
        state = QValidator::Intermediate;
        return 0;
    }
    double result = nums.pop();

    return result;
}
