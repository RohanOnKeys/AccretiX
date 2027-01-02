#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Kills a locality while the program still starts, and checks that all
questions are answered. The program starts its localities one after the other:
that of the agents, of the stores, of the model and of the hub.

    lost_while_starting_test.py lost starting accretix [options]

lost      the locality to kill: agents, stores, model or hub
starting  the locality that is being started then: the lost one itself, which
          hasn't connected yet, or a later one
"""

import os
import signal
import subprocess
import sys
import time

from mcp_test import localities_of

ORDER = ["agents", "stores", "model", "hub"]
START = 30    # seconds until the localities have started, at most
LIMIT = 60    # seconds for all questions; they take about 10


def wait_for_localities(program, count):
    """Waits until so many localities are being started, returns their
    processes, the oldest first."""
    seen = []
    end = time.monotonic() + START
    while len(seen) < count:
        if program.poll() is not None or time.monotonic() > end:
            sys.exit(f"FAILED: only {len(seen)} localities were started")
        seen += [p for p in localities_of(program.pid) if p not in seen]
        time.sleep(0.002)
    return seen


def main():
    lost, starting = (ORDER.index(name) for name in sys.argv[1:3])
    program = subprocess.Popen(
        sys.argv[3:] + [
            "--start-localities=1", "--replace-gone", "--state-locality",
            "--model-locality", "--hub-locality"])
    try:
        localities = wait_for_localities(program, starting + 1)
        os.kill(localities[lost], signal.SIGKILL)
        code = program.wait(LIMIT)
    except subprocess.TimeoutExpired:
        sys.exit(f"FAILED: the program hasn't ended within {LIMIT} s")
    finally:
        program.kill()    # does nothing if it has ended
        program.wait()
    if code != 0:
        sys.exit(f"FAILED: the program ended with {code}")


if __name__ == "__main__":
    main()
