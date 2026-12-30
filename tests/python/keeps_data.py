#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from accretix import agent, tool
from helper import Pair

# is in the object of each agent
START = [1]


class NotRead(Exception):
    """Can be saved, but not read again."""

    def __init__(self, a, b):
        super().__init__(f"{a} {b}")


@agent
@dataclass
class Base:
    sum: int = 0
    more: object = None
    start: list = field(default_factory=lambda: START)

    @tool
    def total(self) -> int:
        """The sum so far."""
        return self.sum

    @tool
    def not_offered(self) -> int:
        """Is replaced by a method that isn't a tool."""
        return 0


@agent
@dataclass
class Data(Base):
    def not_offered(self):
        return 0

    @tool
    def add(self, n: int) -> int:
        """Adds a number to the sum."""
        self.sum += n
        return self.sum

    @tool
    def add_and_fail(self, n: int) -> int:
        """Changes the sum, and fails then."""
        self.sum += n
        raise ValueError("after the change")

    @tool(time_limit=0.2)
    def add_too_late(self, n: int) -> int:
        """Changes the sum, but takes longer than its limit."""
        self.sum += n
        time.sleep(1)
        return self.sum

    @tool
    def add_without_result(self, n: int) -> int:
        """Changes the sum, and gives nothing back."""
        self.sum += n

    @tool
    def keep_bytes(self, n: int) -> int:
        """Keeps this many bytes, too."""
        self.sum += 1
        self.more = bytes(n)
        return n

    @tool
    def keep_lock(self) -> int:
        """Keeps something that can't be saved."""
        self.sum += 1
        self.more = threading.Lock()
        return 0

    @tool
    def keep_unreadable(self) -> int:
        """Keeps something that can't be read again."""
        self.more = NotRead(1, 2)
        return 0

    @tool
    def extend(self, fail: int) -> int:
        """Changes the list of the start."""
        self.start.append(fail)
        if fail:
            raise ValueError("after the change")
        return len(self.start)

    @tool
    def keep_pair(self, a: float, b: float) -> int:
        """Keeps an object of a class from another module."""
        self.more = Pair(a, b)
        return 0

    @tool
    def pair(self) -> float:
        """The product of the pair."""
        return self.more.product()
