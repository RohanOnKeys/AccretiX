#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Counts how often its tool runs (not_twice_test.cpp). The scripted model asks
this agent like the one of agents/rod.cpp, as its tools have the same names."""

import collections
import threading
import time

from accretix import tool

_runs = collections.Counter()
_lock = threading.Lock()


@tool
def run_simulation(left: float, right: float, rest: float) -> int:
    """Does nothing."""
    return 0


@tool(may_run_twice=False)
def read_value(result: int, point: int, step: int) -> int:
    """How often this has run for the point. With a step, the first run takes so
    many seconds."""
    with _lock:
        _runs[point] += 1
        runs = _runs[point]
    if runs == 1:
        time.sleep(step)
    return runs
