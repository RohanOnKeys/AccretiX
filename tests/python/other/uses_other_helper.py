#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Multiplies numbers by something else."""

from accretix import tool


@tool
def multiply(a: float) -> float:
    """Multiplies a number by the other factor."""
    import helper  # only when the tool is called

    return a * helper.factor()
