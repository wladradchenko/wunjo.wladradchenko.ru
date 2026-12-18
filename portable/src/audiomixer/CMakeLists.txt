# SPDX-License-Identifier: BSD-2-Clause
# SPDX-FileCopyrightText: Jean-Baptiste Mardelle <jb@kdenlive.org>

add_subdirectory(audiolevels)

set(wunjo_SRCS
  ${wunjo_SRCS}
  audiomixer/mixerchannel.cpp
  audiomixer/mixercontrols.cpp
  audiomixer/mixermanager.cpp
  PARENT_SCOPE)


