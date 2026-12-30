#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Multiplies numbers."""

import importlib

import helper
from accretix import tool

if importlib.import_module(".helper", __package__) is not helper:
    raise ImportError("importlib has found another helper")


@tool
def multiply(a: float) -> float:
    """Multiplies a number by the factor."""
    return a * helper.FACTOR


times = multiply  # a second name is no second tool
