#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Answers questions about a heated rod, like AccretiX's own agent for it."""

from accretix import agent, tool


@agent
class Rod:
    """The rod whose temperatures were read last, at the step of that reading.
    The scripted model asks this agent like the one of agents/rod.cpp, as its
    tools have the same names. The answers are only right if the rod goes along
    with its agent."""

    def __init__(self):
        self.start = None
        self.step = 0
        self.points = []

    @tool
    def run_simulation(self, left: float, right: float, rest: float) -> int:
        """Makes a rod with points 0 to 20."""
        self.start = [left] + 19 * [rest] + [right]
        self.step, self.points = 0, self.start
        return 0

    @tool
    def read_value(self, result: int, point: int, step: int) -> float:
        """The temperature of a point after some steps."""
        if step < self.step:
            self.step, self.points = 0, self.start
        while self.step < step:
            u = self.points
            inner = [
                b + 0.25 * (a - 2 * b + c) for a, b, c in zip(u, u[1:], u[2:])
            ]
            self.points = [u[0], *inner, u[-1]]
            self.step += 1
        return self.points[point]
