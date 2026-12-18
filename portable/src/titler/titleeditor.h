// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "titleassets.h"
#include "titledocument.h"
#include <QObject>

class Monitor;
class QWindow;

class TitleEditor final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap scene READ scene NOTIFY changed)
    Q_PROPERTY(QVariantList templates READ templates NOTIFY assetsChanged)
    Q_PROPERTY(QVariantList patterns READ patterns NOTIFY assetsChanged)
    Q_PROPERTY(QVariantList gradients READ gradients NOTIFY assetsChanged)
    Q_PROPERTY(QVariantMap settings READ settings CONSTANT)
    Q_PROPERTY(bool frameDisplay READ frameDisplay CONSTANT)
    Q_PROPERTY(QUrl timelineImage READ timelineImage NOTIFY frameReady)
public:
    enum Result { Cancelled, Accepted, NewClip, External };
    TitleEditor(const QString &folder, Monitor *monitor = nullptr);
    ~TitleEditor() override;
    bool setXml(const QString &path, const QDomDocument &doc);
    void setDuration(int frames);
    int duration() const { return m_doc.duration; }
    QDomDocument xml() const { return m_doc.xml(); }
    QString titleSuggest() const;
    Result exec(QWindow *owner, bool editing = false, bool timeline = false);
    QVariantMap clipDialog(QWindow *owner, bool isTemplate, const QVariantMap &fields);
    bool replaceTimeline() const { return m_replace; }
    QVariantMap scene() const;
    QVariantMap settings() const;
    QVariantList templates() const { return m_assets.templates(); }
    QVariantList patterns() const { return m_patterns; }
    QVariantList gradients() const { return m_assets.gradients(); }
    QUrl timelineImage() const { return m_timelineImage; }
    bool frameDisplay() const;
    Q_INVOKABLE QString formatFrame(int frame, int offset) const;
    Q_INVOKABLE int parseFrame(const QString &text, int offset) const;
    Q_INVOKABLE void change(const QVariantMap &changes);
    Q_INVOKABLE void action(const QString &name, const QVariant &value = {});
    Q_INVOKABLE void select(int index, bool toggle = false);
    Q_INVOKABLE int hit(double x, double y) const;
    Q_INVOKABLE void insert(const QString &type, const QRectF &rect, const QString &content = {});
    Q_INVOKABLE QUrl preview(int width);
    Q_INVOKABLE QVariantMap clipPreview(const QVariantMap &fields, bool isTemplate);
    Q_INVOKABLE QString localPath(const QUrl &file) const { return file.toLocalFile(); }
    Q_INVOKABLE bool load(const QString &file);
    Q_INVOKABLE bool save(const QString &file, bool embed);
    Q_INVOKABLE void finish(int result, const QVariantMap &options);
    Q_INVOKABLE void seek(int frame, bool enabled);
    Q_INVOKABLE QString unicodeInfo(int code) const;
Q_SIGNALS:
    void changed();
    void assetsChanged();
    void frameReady();
    void warning(const QString &text);
    void done();

private:
    struct State
    {
        TitleDocument document;
        QList<int> selection;
    };
    void open(QWindow *owner, const QString &name, QVariantMap properties);
    void remember(const QString &merge = {});
    void restore(QList<State> &from, QList<State> &to);
    void addItems(const QString &xml);
    QString selectionXml() const;
    void updatePatterns();
    void align(const QString &direction);
    void arrange(const QString &direction);
    void removeItems(bool missing);
    TitleAssets m_assets;
    TitleDocument m_doc;
    Monitor *m_monitor;
    QVariantMap m_style;
    QVariantMap m_fields;
    QVariantList m_patterns;
    QList<int> m_selection;
    QList<State> m_undo, m_redo;
    QString m_merge;
    QString m_path;
    Result m_result{Cancelled};
    bool m_replace{false};
    bool m_live{false};
    QUrl m_timelineImage;
};
