#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Starts two localities, of which the second one can't be started, however
often the program tries. Checks that the program says so, ends with 1, and that
the first locality ends as well.

    start_fails_test.py accretix [options]
"""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LIMIT = 60    # seconds for the program
ENDS_WITHIN = 10    # seconds for the first locality after the program's end

# In place of ssh: runs the first command here, and writes its process to the
# file pid. All others fail, as if the host didn't answer. They create the file
# up if the first locality runs then: if it was lost instead, they are attempts
# to replace it.
SSH = """#!/bin/sh
dir=$(dirname "$0")
while [ "$1" != "--" ]; do shift; done
if ! mkdir "$dir/started" 2>/dev/null; then
    grep -qs ") [^Z] " "/proc/$(cat "$dir/pid")/stat" && touch "$dir/up"
    exit 255
fi
setsid /bin/sh -c "$3" &
echo $! > "$dir/pid"
wait $!
"""


def is_locality(pid):
    """Whether the process is a locality that still runs"""
    try:
        return b"--hpx:connect" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False    # has ended


def run(command, directory):
    """Runs the program, returns what is wrong"""
    # Not a pipe: the first locality writes there, too, and reading would wait
    # for its end
    output = directory / "output"
    problems = []
    try:
        with output.open("wb") as out:
            code = subprocess.run(
                command, stdout=out, stderr=subprocess.STDOUT, timeout=LIMIT,
                check=False,
                env={**os.environ,
                     "PATH": f"{directory}:{os.environ['PATH']}"}).returncode
        if code != 1:
            problems.append(f"the exit code is {code}")
    except subprocess.TimeoutExpired:
        problems.append(f"the program hasn't ended within {LIMIT} s")

    text = output.read_text(encoding="utf-8", errors="replace")
    print(text)
    if "the localities can't be started: " not in text:
        problems.append("the program doesn't say why it ends")
    if not (directory / "up").exists():
        problems.append("the first locality didn't run")
    return problems


def main():
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        ssh = directory / "ssh"
        ssh.write_text(SSH, encoding="utf-8")
        ssh.chmod(0o755)
        try:
            problems = run(
                sys.argv[1:] + ["--start-localities=2", "--hosts=127.0.0.1"],
                directory)
            if (directory / "up").exists():
                pid = int((directory / "pid").read_text(encoding="utf-8"))
                end = time.monotonic() + ENDS_WITHIN
                while is_locality(pid) and time.monotonic() < end:
                    time.sleep(0.05)
                if is_locality(pid):
                    problems.append("the first locality is still there")
        finally:
            with contextlib.suppress(OSError, ValueError):
                pid = int((directory / "pid").read_text(encoding="utf-8"))
                if is_locality(pid):
                    os.kill(pid, signal.SIGKILL)

    for problem in problems:
        print(f"FAILED: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
