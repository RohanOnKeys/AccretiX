#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Two tools with one name."""

from accretix import tool


def make(factor):
    @tool
    def multiply(a: float) -> float:
        """Multiplies a number."""
        return a * factor

    return multiply


twice = make(2)
three_times = make(3)
