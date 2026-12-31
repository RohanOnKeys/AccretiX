#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""A started locality that finds no list of processes ends at once, also if
nobody reads what it prints.

    list_gone_test.py accretix
"""

import os
import signal
import subprocess
import sys

SOON = 10    # seconds; it would try to connect for longer


def main():
    command = [sys.argv[1], "--hpx:connect",
               "--processes-file=/nonexistent/list"]

    ended = subprocess.run(command, stderr=subprocess.PIPE, text=True,
                           timeout=SOON, check=False)
    print(ended.stderr)
    if (ended.returncode != 1
            or "ends, as AccretiX has failed meanwhile" not in ended.stderr):
        sys.exit(f"FAILED: exit code {ended.returncode}")

    # a pipe that is full
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    try:
        while True:
            os.write(writer, bytes(4096))
    except BlockingIOError:
        os.set_blocking(writer, True)
    ended = subprocess.run(command, stderr=writer, timeout=SOON, check=False)
    print(f"nobody reads: {ended.returncode}")
    if ended.returncode != -signal.SIGALRM:
        sys.exit("FAILED: its own time limit hasn't ended it")
    os.close(reader)
    os.close(writer)


if __name__ == "__main__":
    main()
