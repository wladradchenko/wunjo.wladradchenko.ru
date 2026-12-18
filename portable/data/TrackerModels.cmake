# SPDX-License-Identifier: BSD-2-Clause
# cmake -DWUNJO_TRACKER_MODELS_DIR=<path> -P data/TrackerModels.cmake
# Only an explicit script invocation downloads files. Normal builds use local files only.
set(WUNJO_TRACKER_MODELS_DIR "" CACHE PATH "Directory containing the five optional OpenCV tracker models")
if(NOT WUNJO_TRACKER_MODELS_DIR)
    if(CMAKE_SCRIPT_MODE_FILE)
        message(FATAL_ERROR "Provide an output directory with -DWUNJO_TRACKER_MODELS_DIR=<path>")
    endif()
    return()
endif()

function(tracker_model path checksum)
    get_filename_component(name "${path}" NAME)
    set(file "${WUNJO_TRACKER_MODELS_DIR}/${name}")
    if(CMAKE_SCRIPT_MODE_FILE AND NOT EXISTS "${file}")
        file(MAKE_DIRECTORY "${WUNJO_TRACKER_MODELS_DIR}")
        file(DOWNLOAD "https://files.kde.org/kdenlive/motion-tracker/${path}" "${file}.part"
             TLS_VERIFY ON EXPECTED_HASH "SHA256=${checksum}" SHOW_PROGRESS)
        file(RENAME "${file}.part" "${file}")
    endif()
    file(SHA256 "${file}" actual)
    if(NOT actual STREQUAL checksum)
        message(FATAL_ERROR "Incorrect SHA-256 for ${file}")
    endif()
    if(NOT CMAKE_SCRIPT_MODE_FILE)
        install(FILES "${file}" DESTINATION "${KDE_INSTALL_DATADIR}${DATA_INSTALL_PREFIX}/opencvmodels")
    endif()
endfunction()

tracker_model(DaSiamRPN/dasiamrpn_kernel_cls1.onnx d85b03e2aeded6cc9be945dfdc3ed6b8f4151f101e485037b6c5d5b36a6c4204)
tracker_model(DaSiamRPN/dasiamrpn_kernel_r1.onnx 082c85d231b88b97a1b2a50e73b640a332c5d98d7c1d80b5da9ab534fa7a9e5b)
tracker_model(DaSiamRPN/dasiamrpn_model.onnx e88370b85cbad914a5eb414d9d9e0820f87fd0cd89b65205a766174206c35719)
tracker_model(Nano/nanotrack_backbone_sim.onnx 530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4)
tracker_model(Nano/nanotrack_head_sim.onnx 0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9)
