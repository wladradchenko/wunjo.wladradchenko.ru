# SPDX-License-Identifier: BSD-2-Clause
# SPDX-FileCopyrightText: Alberto Villa <avilla@FreeBSD.org>, Jean-Baptiste Mardelle <jb@kdenlive.org>, Vincent PINON <vincent.pinon@laposte.net>

set(wunjo_SRCS
  ${wunjo_SRCS}
  scopes/colorscopes/colorconstants.h
  scopes/colorscopes/planeexport.cpp
  scopes/colorscopes/histogramgenerator.cpp
  scopes/colorscopes/rgbparadegenerator.cpp
  scopes/colorscopes/videoscopegraph.cpp
  scopes/colorscopes/vectorscopegenerator.cpp
  scopes/colorscopes/waveformgenerator.cpp
  PARENT_SCOPE
)
