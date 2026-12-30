#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

from accretix import tool


class First:
    @tool
    def one(self) -> int:
        """One, but @agent is missing."""
        return 1


@tool
def two() -> int:
    """Two."""
    return 2
