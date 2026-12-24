# SPDX-License-Identifier: BSD-2-Clause
# SPDX-FileCopyrightText: Jean-Baptiste Mardelle <jb@kdenlive.org>, Julius Künzel <julius.kuenzel@kde.org>, Eric Jiang <erjiang@alumni.iu.edu>, Vincent Pinon <vincent.pinon@asygn.com>

include_directories(.. ${CMAKE_BINARY_DIR})
set(TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR})
configure_file(tests_definitions.h.in tests_definitions.h)
kde_enable_exceptions()

set(WunjoTest_SOURCES
    archivetest.cpp
    backuptest.cpp
    avcurvetest.cpp
    audiolevelstasktest.cpp
    cachetest.cpp
    clipcreationtest.cpp
    clipjobdialogtest.cpp
    colorscopestest.cpp
    scopecontrolstest.cpp
    timelinedialogtest.cpp
    chatpaneltest.cpp
    spectrogramtest.cpp
    quickpaneltest.cpp
    quickworkspacetest.cpp
    statusmessagestest.cpp
    compositiontest.cpp
    documenttest.cpp
    effectstest.cpp
    effectsgrouptest.cpp
    filetest.cpp # codespell:ignore filetest
    groupstest.cpp
    hidetest.cpp
    keyframetest.cpp
    markertest.cpp
    missingclipstest.cpp
    motionfilestest.cpp
    scene3dtest.cpp
    projectcovertest.cpp
    profileconversiontest.cpp
    proxywarningtest.cpp
    mixtest.cpp
    modeltest.cpp
    movetest.cpp
    nestingtest.cpp
    otiotest.cpp
    regressions.cpp
    rendermodeltest.cpp
    replacetest.cpp
    sequencetest.cpp
    snaptest.cpp
    spacertest.cpp
    subtitlestest.cpp
    timelinepreviewtest.cpp
    timewarptest.cpp
    titlertest.cpp
    treetest.cpp
    trimmingtest.cpp
    utilstest.cpp
)

include(ECMAddTests)

foreach(_source ${WunjoTest_SOURCES})
  get_filename_component(_targetname ${_source} NAME_WE)
  ecm_add_test(
      TestMain.cpp
      test_utils.cpp
      abortutil.cpp
      ${_source}
      TEST_NAME ${_targetname}
      LINK_LIBRARIES wunjoLib
  )
  set_property(TARGET ${_targetname} PROPERTY CXX_STANDARD 14)
endforeach()

find_package(Qt${QT_MAJOR_VERSION}Test REQUIRED CONFIG)
target_link_libraries(quickpaneltest wunjoLibplugin Qt${QT_MAJOR_VERSION}::Test)
qt_add_resources(quickpaneltest "chat_previews" PREFIX "/previews" BASE "${CMAKE_SOURCE_DIR}/data/previews"
    FILES "${CMAKE_SOURCE_DIR}/data/previews/cut.jpg" "${CMAKE_SOURCE_DIR}/data/previews/cut.webm"
        "${CMAKE_SOURCE_DIR}/data/previews/motion.jpg" "${CMAKE_SOURCE_DIR}/data/previews/motion.webm")
qt_add_resources(quickpaneltest "quickpanel_marks" PREFIX "/pics" BASE "${CMAKE_SOURCE_DIR}/data/pics"
    FILES "${CMAKE_SOURCE_DIR}/data/pics/welcome.webp"
        "${CMAKE_SOURCE_DIR}/data/pics/welcome-intro.webp"
        "${CMAKE_SOURCE_DIR}/data/pics/welcome-intro.webm"
        "${CMAKE_SOURCE_DIR}/data/pics/welcome-falls.webp"
        "${CMAKE_SOURCE_DIR}/data/pics/welcome-portrait.webp"
        "${CMAKE_SOURCE_DIR}/data/pics/welcome-motion.webp"
        "${CMAKE_SOURCE_DIR}/data/pics/welcome-coast.webp"
        "${CMAKE_SOURCE_DIR}/data/pics/welcome-night.webp"
        "${CMAKE_SOURCE_DIR}/data/pics/logo-mark-black.svg" "${CMAKE_SOURCE_DIR}/data/pics/logo-mark-white.svg")
qt_add_resources(quickpaneltest "asset_help" PREFIX "/data" BASE "${CMAKE_SOURCE_DIR}/data" FILES "${CMAKE_SOURCE_DIR}/data/asset-help.json")
target_link_libraries(statusmessagestest wunjoLibplugin)
if (TARGET quickworkspacetest)
    target_link_libraries(quickworkspacetest wunjoLibplugin Qt${QT_MAJOR_VERSION}::Test)
    qt_add_resources(quickworkspacetest "workspace_previews" PREFIX "/previews" BASE "${CMAKE_SOURCE_DIR}/data/previews"
        FILES "${CMAKE_SOURCE_DIR}/data/previews/cut.jpg" "${CMAKE_SOURCE_DIR}/data/previews/motion.jpg")
    target_compile_definitions(quickworkspacetest PRIVATE WUNJO_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    set_tests_properties(quickworkspacetest PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(quickpaneltest quickworkspacetest PROPERTIES ENVIRONMENT "QT_QUICK_CONTROLS_STYLE=WunjoStyle")
endif()
