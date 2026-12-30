#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""An agent with a name that AccretiX has given away."""

from accretix import tool


@tool
def nothing() -> int:
    """Gives nothing."""
    return 0
