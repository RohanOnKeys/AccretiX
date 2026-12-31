#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Answers questions about a heated rod."""

import heated_rod
from accretix import agent, tool


@agent
class Rod(heated_rod.Rod):
    """The same, but reading a value must not run twice. If it isn't known
    whether it has run, the scripted model calls it again."""

    @tool(may_run_twice=False)
    def read_value(self, result: int, point: int, step: int) -> float:
        """The temperature of a point after some steps."""
        return super().read_value(result, point, step)
