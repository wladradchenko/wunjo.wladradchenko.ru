// SPDX-License-Identifier: GPL-3.0-only
#include "framewriter.h"
#include "sceneworkspace.h"
#include "quickgraphics.h"
#include <QGuiApplication>
#include <QFile>
#include <QElapsedTimer>
#include <QJsonDocument>
#include <QProcess>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickRenderControl>
#include <QQuickRenderTarget>
#include <QQuickWindow>
#include <QTimer>
#include <QPainter>
#include <QScopeGuard>
#include <rhi/qrhi.h>
#if defined(Q_OS_LINUX) && QT_CONFIG(vulkan)
#include <QQuickGraphicsConfiguration>
#include <QVulkanInstance>
#endif

using namespace Qt::StringLiterals;

// Render in a child process. No window, transport controls or selection overlays
// enter the video. Seek explicitly so a slow GPU cannot skip frames.
int writeSceneFrames(int &argc, char **argv)
{
    auto api = Wunjo::graphicsApi;
#if defined(Q_OS_LINUX) && QT_CONFIG(vulkan)
    // Experimental export only. The Linux timeline monitor requires OpenGL.
    if (qEnvironmentVariable("WUNJO_SCENE_RHI") == u"vulkan") {
        api = QSGRendererInterface::Vulkan;
    }
#endif
    QQuickWindow::setGraphicsApi(api);
    if (api == QSGRendererInterface::OpenGL) {
        QCoreApplication::setAttribute(Qt::AA_UseDesktopOpenGL);
    }
    QGuiApplication app(argc, argv);
    QFile input;
    input.open(stdin, QIODevice::ReadOnly);
    auto data = QJsonDocument::fromJson(input.readAll()).object();
    const bool board = data.value(u"board"_s).toBool();
    QSize size(data.value(u"width"_s).toInt(), data.value(u"height"_s).toInt());
    const int frames = data.value(u"frames"_s).toInt();
    const double fps = data.value(u"fps"_s).toDouble();
    const auto output = data.value(u"output"_s).toString();
    const auto preview = QUrl(data.value(u"preview"_s).toString());
    if (size.isEmpty() || size.width() > 16384 || size.height() > 16384 || frames < 1 || frames > 14400 || fps < 1 || fps > 240
        || !preview.isLocalFile() || output.isEmpty() || QFile::exists(output)) {
        qWarning("Invalid 3D render settings");
        return 1;
    }
    const int tiles = qMin(9,frames);
    if (board) {
        size = size.scaled(384, 320, Qt::KeepAspectRatio);
    }
    QImage sheet;
    if (board) {
        sheet = QImage(size.width()*qMin(3,tiles),(size.height()+24)*((tiles+2)/3),QImage::Format_RGB32);
        sheet.fill(Qt::black);
    }
#if defined(Q_OS_LINUX) && QT_CONFIG(vulkan)
    QVulkanInstance instance;
    if (api == QSGRendererInterface::Vulkan) {
        instance.setExtensions(QQuickGraphicsConfiguration::preferredInstanceExtensions());
        if (!instance.create()) {
            qWarning("Cannot initialize Vulkan for scene export");
            return 1;
        }
    }
#endif
    QQuickRenderControl control;
    QQuickWindow window(&control);
#if defined(Q_OS_LINUX) && QT_CONFIG(vulkan)
    if (api == QSGRendererInterface::Vulkan) {
        window.setVulkanInstance(&instance);
    }
#endif
    window.setGeometry(0, 0, size.width(), size.height());
    if (!control.initialize() || !control.rhi()) {
        qWarning("Could not initialize Qt Quick 3D");
        return 1;
    }
    auto *rhi = control.rhi();
    if (size.isEmpty() || qMax(size.width(), size.height()) > rhi->resourceLimit(QRhi::TextureSizeMax)) {
        qWarning("3D frame size exceeds the graphics device limits");
        return 1;
    }
    std::unique_ptr<QRhiTexture> color(rhi->newTexture(QRhiTexture::RGBA8, size, 1,
                                                      QRhiTexture::RenderTarget | QRhiTexture::UsedAsTransferSource));
    std::unique_ptr<QRhiRenderBuffer> depth(rhi->newRenderBuffer(QRhiRenderBuffer::DepthStencil, size));
    if (!color->create() || !depth->create()) {
        qWarning("Cannot allocate 3D frame buffers");
        return 1;
    }
    QRhiTextureRenderTargetDescription description{QRhiColorAttachment(color.get())};
    description.setDepthStencilBuffer(depth.get());
    std::unique_ptr<QRhiRenderPassDescriptor> pass;
    std::unique_ptr<QRhiTextureRenderTarget> target(rhi->newTextureRenderTarget(description));
    pass.reset(target->newCompatibleRenderPassDescriptor());
    target->setRenderPassDescriptor(pass.get());
    if (!target->create()) {
        qWarning("Cannot create 3D render target");
        return 1;
    }
    window.setRenderTarget(QQuickRenderTarget::fromRhiRenderTarget(target.get()));
    const auto cleanup = qScopeGuard([&] {
        window.setRenderTarget({});
        control.invalidate();
    });
    SceneWorkspace workspace({}, {}, fps);
    QQmlEngine engine;
    QQmlComponent component(&engine, QUrl(u"qrc:/qt/qml/online/wunjo/make/SceneViewport.qml"_s));
    auto scene = data.toVariantMap();
    scene.insert(u"preview"_s, preview);
    std::unique_ptr<QObject> obj(component.createWithInitialProperties({{u"workspace"_s, QVariant::fromValue(&workspace)}, {u"scene"_s, scene}}));
    auto *view = qobject_cast<QQuickItem *>(obj.get());
    if (!view) {
        qWarning().noquote() << component.errorString();
        return 1;
    }
    view->setParentItem(window.contentItem());
    view->setSize(size);
    QProcess encoder;
    encoder.setProcessChannelMode(QProcess::ForwardedErrorChannel);
    QFile progress;
    progress.open(stdout, QIODevice::WriteOnly);
    int frame = 0;
    int warmup = 3;
    QElapsedTimer timer;
    timer.start();
    QTimer step;
    QObject::connect(&step, &QTimer::timeout, [&] {
        const auto fail = [&](const QString &reason) {
            qWarning().noquote() << reason;
            step.stop();
            app.exit(1);
        };
        if (!view->property("ready").toBool() && (timer.elapsed() > 30000 || !view->property("error").toString().isEmpty())) {
            return fail(u"Unable to load GLB: "_s + view->property("error").toString());
        }
        if (rhi->isDeviceLost()) {
            return fail(u"Lost the graphics device during 3D export"_s);
        }
        const int index = board ? qRound(double(frame)*(frames-1)/qMax(1,tiles-1)) : frame;
        if (!QMetaObject::invokeMethod(view, "seek", Q_ARG(int, index))) {
            return fail(u"Cannot seek 3D scene"_s);
        }
        control.polishItems();
        control.beginFrame();
        auto *commands = control.commandBuffer();
        if (!commands) {
            return fail(u"Cannot begin 3D frame"_s);
        }
        control.sync();
        control.render();
        const bool capture = view->property("ready").toBool() && warmup-- <= 0;
        QRhiReadbackResult pixels;
        if (capture) {
            auto *updates = rhi->nextResourceUpdateBatch();
            updates->readBackTexture(color.get(), &pixels);
            commands->resourceUpdate(updates);
        }
        // Offscreen readbacks complete at endFrame(). Keep pixels alive
        // until the painter or the FFmpeg pipe has consumed this frame.
        control.endFrame();
        if (!capture) {
            return;
        }
        if (!view->property("useCamera").toBool()) {
            return fail(u"Missing scene camera"_s);
        }
        if (pixels.pixelSize != size || pixels.format != QRhiTexture::RGBA8
            || pixels.data.size() != qsizetype(size.width()) * size.height() * 4) {
            return fail(u"Cannot read the 3D frame from the graphics device"_s);
        }
        QImage image(reinterpret_cast<const uchar *>(pixels.data.constData()), size.width(), size.height(), QImage::Format_RGBA8888);
        if (rhi->isYUpInFramebuffer()) {
            image = image.flipped(Qt::Vertical);
        }
        if (board) {
            const int x = frame%3*size.width();
            const int y = frame/3*(size.height()+24);
            QPainter painter(&sheet);
            painter.drawImage(x,y,image);
            painter.setPen(Qt::white);
            painter.drawText(x+5,y+size.height()+17,QString::number(index) + u"   "_s + QString::number(index/fps,'f',2) + u" s"_s);
            painter.end();
            if (++frame == tiles) {
                step.stop();
                app.exit(sheet.save(output) ? 0 : 1);
            }
            return;
        }
        if (!frame) {
            encoder.start(data.value(u"ffmpeg"_s).toString(), {u"-nostdin"_s,u"-hide_banner"_s,u"-loglevel"_s,u"error"_s,u"-n"_s,
                u"-f"_s,u"rawvideo"_s,u"-pixel_format"_s,u"rgba"_s,u"-video_size"_s,QString::number(size.width())+u'x'+QString::number(size.height()),
                u"-framerate"_s,QString::number(fps,'g',15),u"-i"_s,u"pipe:0"_s,u"-an"_s,u"-c:v"_s,u"libx264"_s,u"-crf"_s,u"17"_s,
                u"-pix_fmt"_s, (size.width()%2 || size.height()%2) ? u"yuv444p"_s : u"yuv420p"_s, u"-movflags"_s,u"+faststart"_s,output});
            if (!encoder.waitForStarted()) {
                return fail(encoder.errorString());
            }
        }
        if (image.isNull() || encoder.write(reinterpret_cast<const char *>(image.constBits()), image.sizeInBytes()) != image.sizeInBytes()) {
            return fail(u"Cannot send 3D frame to FFmpeg"_s);
        }
        while (encoder.bytesToWrite() > 0) {
            if (!encoder.waitForBytesWritten()) {
                return fail(encoder.errorString());
            }
        }
        progress.write(QByteArray::number(++frame * 100 / frames) + '\n');
        progress.flush();
        if (frame == frames) {
            step.stop();
            encoder.closeWriteChannel();
            if (!encoder.waitForFinished(120000) || encoder.exitStatus() != QProcess::NormalExit || encoder.exitCode()) {
                return fail(u"Failed to finalize 3D video"_s);
            }
            app.exit(0);
        }
    });
    step.start(0);
    return app.exec();
}
