#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Tools that do what tools of users may do (python_agents_test.cpp)

import functools
import math
import sys
import time

from accretix import tool


@tool
def count(text: str, times: int, word: str, factor: float) -> float:
    """How often a word is in a text.

    Args:
        text: the text
            to look at
        times (int): how often it is repeated
        word: the word

    Examples:
        How often is "a" in "banana"?
    """
    return (text * times).count(word) * factor


@tool
def fails() -> int:
    """Fails."""
    raise ValueError("no such value")


@tool
def leaves() -> int:
    """Wants to end the program."""
    sys.exit(3)


@tool
def deeper(n: int) -> int:
    """Calls itself without an end."""
    return deeper(n + 1) + 1


@tool
def deeper_in_c(n: int) -> int:
    """The same, through functions written in C."""
    sys.setrecursionlimit(10**9)
    return max([n], key=lambda _: deeper_in_c(n + 1))


@tool
def infinite() -> float:
    """Returns something that isn't a number."""
    return math.inf


@tool
def work(n: int) -> float:
    """Takes a while."""
    total = 0.0
    for i in range(n):
        total += math.sqrt(i)
    return total


@tool
@functools.cache
def cached(n: int) -> int:
    """Is only calculated once."""
    return n + 1


@tool(time_limit=0.2)
def too_slow() -> int:
    """Takes longer than its limit."""
    time.sleep(1)
    return 1


@tool(time_limit=60, may_run_twice=False)
def in_time(n: int) -> int:
    """Takes less time than its limit."""
    return n + 1
