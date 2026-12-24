// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
.pragma library

// Stable dock ids, independent of the caption and UI language.
const icons = {
    project_bin: "folder-open", clipmonitor: "video", projectmonitor: "video-television",
    onlineresources: "internet-services", undo_history: "edit-undo", clip_properties: "adjustlevels",
    effect_list: "show-all-effects", effect_stack: "view-filter", chat: "tools-wizard",
    library: "folder", media_browser: "view-grid", transition_list: "view-split-effect",
    notes_widget: "document-edit", timeline: "video-mlt-playlist", markers: "tag",
    subtitles: "text-plain", mixer: "view-media-equalizer", timeremap: "speedometer",
    textedit: "text-speak", screengrab: "media-record", audiospectrum: "wunjo-show-audiothumb",
    vectorscope: "color-picker", waveform: "wunjo-analysis", histogram: "view-list-tree",
    motion_scenes: "motion_path_animations", motion_files: "folder-open", motion_code: "text-plain",
    motion_preview: "video-television", motion_parameters: "adjustlevels",
    scene3d_preview: "scene-3d",
    rgb_parade: "colormanagement"
}

function icon(name) {
    return icons[name] || (name?.startsWith("project_bin") ? "folder-open" : "view-list-icons")
}
