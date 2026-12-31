#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Kills locality 0 while no supervision runs on the locality that it has
started, and checks that this one ends by itself nevertheless.

    lost_root_test.py joining|leaving lost_root [options]

See lost_root.cpp for the two.
"""

import ctypes
import os
import signal
import subprocess
import sys
import time

PR_SET_CHILD_SUBREAPER = 36

# How it may end: by AccretiX's limit, or while it joins also as the lost
# connection is an error that nothing catches
ENDS = {"joining": ["exit code 1", f"signal {int(signal.SIGABRT)}"],
        "leaving": ["exit code 1"]}

# Longer than the limits that lost_root.cpp sets: 8 s for joining, and 6 s for
# leaving (two detection times and the time to leave)
LIMIT = 20


# With HPX's Blackhole parcelport, this process also inherits the one that keeps
# the memory of locality 0. That ends by itself, once no locality can write
# there anymore, and must not be killed before.
KEEPER = "bh-host-keeper"


def name_of(pid):
    with open(f"/proc/{pid}/comm", encoding="utf-8") as f:
        return f.read().strip()


def next_ended():
    """The process, name and status of a child that has ended, the process is
    0 if there is none."""
    ended = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if ended is None:
        return 0, "", 0
    # the name is there only until somebody has waited for the process
    name = name_of(ended.si_pid)
    return ended.si_pid, name, os.waitpid(ended.si_pid, 0)[1]


def main():
    when, *command = sys.argv[1:]

    # the started locality outlives its parent: this gets its exit code
    if ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        sys.exit("can't become the parent of the started locality")

    root = subprocess.Popen(command + [f"--when={when}"])
    try:
        code = root.wait(60)
    except subprocess.TimeoutExpired:
        root.kill()
        sys.exit("locality 0 wasn't killed")
    if code != -signal.SIGKILL:
        sys.exit(f"locality 0 ended with {code}")

    start = time.monotonic()
    while time.monotonic() - start < LIMIT:
        try:
            pid, name, status = next_ended()
        except ChildProcessError:
            sys.exit("there was no started locality")
        if pid != 0 and name != KEEPER:
            how = (f"signal {os.WTERMSIG(status)}" if os.WIFSIGNALED(status)
                   else f"exit code {os.WEXITSTATUS(status)}")
            print(f"the started locality ended after "
                  f"{time.monotonic() - start:.1f} s with {how}")
            if how not in ENDS[when]:
                sys.exit("it should have ended otherwise")
            return
        time.sleep(0.05)

    # those left are children of this process now
    with open(f"/proc/self/task/{os.getpid()}/children",
              encoding="ascii") as f:
        left = [int(pid) for pid in f.read().split()
                if name_of(pid) != KEEPER]
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    if not left:
        sys.exit("there was no started locality")
    sys.exit(f"the started locality still runs after {LIMIT} s")


if __name__ == "__main__":
    main()
