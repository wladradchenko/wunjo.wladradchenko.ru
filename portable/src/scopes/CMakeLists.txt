# SPDX-License-Identifier: BSD-2-Clause
# SPDX-FileCopyrightText: Jean-Baptiste Mardelle <jb@kdenlive.org>

add_subdirectory(colorscopes)
set(wunjo_SRCS
  ${wunjo_SRCS}
  scopes/scopemanager.cpp
  PARENT_SCOPE)

