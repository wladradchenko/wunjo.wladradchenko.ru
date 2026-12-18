# SPDX-License-Identifier: BSD-2-Clause
# Build separately with the Qt Quick frontend of KDDockWidgets 2.4.
cmake_minimum_required(VERSION 3.22)
project(quickworkspace LANGUAGES CXX)
find_package(KDDockWidgets-qt6 2.4 REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_executable(quickworkspace main.cpp)
target_compile_features(quickworkspace PRIVATE cxx_std_20)
target_link_libraries(quickworkspace PRIVATE KDAB::kddockwidgets)
enable_testing()
add_test(NAME layoutRoundTrip COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/verify.py $<TARGET_FILE:quickworkspace>)
set_tests_properties(layoutRoundTrip PROPERTIES TIMEOUT 60 ENVIRONMENT "QT_QUICK_CONTROLS_STYLE=Basic")
