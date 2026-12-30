#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Answers how long a hot rod of a certain length and metal (copper, steel or
aluminum) takes to cool down, in seconds."""

import math

from accretix import tool

# thermal diffusivity in square meters per second
DIFFUSIVITY = {"copper": 1.11e-4, "steel": 1.2e-5, "aluminum": 9.7e-5}


def middle(decay):
    """The temperature in the middle, as a part of the one at the start."""
    return sum(
        (-1) ** k * 4 / math.pi / (2 * k + 1) * math.exp(-decay * (2 * k + 1) ** 2)
        for k in range(20)
    )


@tool
def cooling_time(length: float, material: str) -> float:
    """Time in seconds until the middle of a hot rod has cooled down to a tenth
    of its temperature, with both ends kept at 0 degrees.

    Args:
        length: length of the rod in meters
        material: copper, steel or aluminum

    Examples:
        How long does a copper rod of 1 m take to cool down?
        When has a steel bar of 20 cm lost most of its heat?
    """
    if material not in DIFFUSIVITY:
        raise ValueError(f"unknown material {material}, use one of {list(DIFFUSIVITY)}")
    if length <= 0:
        raise ValueError("the length has to be positive")

    # halve the interval in which the middle reaches a tenth
    low, high = 0.1, 10.0
    while high - low > 1e-9:
        decay = (low + high) / 2
        low, high = (decay, high) if middle(decay) > 0.1 else (low, decay)
    return high * (length / math.pi) ** 2 / DIFFUSIVITY[material]
