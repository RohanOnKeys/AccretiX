#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Ends the MCP server, its client or AccretiX while a call is open or during
the start, and checks that nothing hangs and nothing is left behind.

    mcp_end_test.py accretix_mcp [options]
"""

import os
import signal
import sys
import tempfile
import time

from mcp_test import Client, children_of

QUESTION = ("The left end has 50 degrees, the right end 0, and the rest starts "
            "at 0. What is the temperature of point 10 after 200 steps?")

# The model thinks so long that a call is open when something ends, and far
# longer than anything here may take
SLOW = "--think-us=60000000"
SOON = 10    # seconds


def open_call(client):
    """Asks a question, and gives it the time to reach the model."""
    client.initialize()
    request = client.send("tools/call", {
        "name": "ask_rod_agent", "arguments": {"question": QUESTION}})
    time.sleep(1)
    return request


def terminate_with_open_call(command, **options):
    client = Client(command + [SLOW], **options)
    open_call(client)
    client.server.terminate()
    return client.server.wait(SOON) != 0


def terminate_after_client_left(command, **options):
    client = Client(command + [SLOW], **options)
    open_call(client)
    client.server.stdin.close()
    time.sleep(1)
    client.server.terminate()
    return client.server.wait(SOON) != 0


def terminate_during_start(command, **options):
    client = Client(command, **options)
    while not children_of(client.server.pid):
        time.sleep(0.001)
    client.server.terminate()
    return client.server.wait(SOON) != 0


def kill_instance_with_open_call(command, **options):
    """The client gets an error, soon."""
    client = Client(command + [SLOW], **options)
    request = open_call(client)
    start = time.monotonic()
    for child in children_of(client.server.pid):
        os.kill(child, signal.SIGKILL)
    result = client.receive([request])[0]["result"]
    seconds = time.monotonic() - start
    client.server.stdin.close()
    code = client.server.wait(SOON)
    return result.get("isError") and seconds < SOON and code != 0


def started_by(directory):
    """The processes that run with this TMPDIR, except for the server."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                variables = f.read().split(b"\0")
            with open(f"/proc/{pid}/stat") as f:
                state = f.read().rsplit(")", 1)[1].split()[0]
        except OSError:
            continue
        if f"TMPDIR={directory}".encode() in variables and state != "Z":
            found.append(int(pid))
    return found


def kill_instance_with_localities(command, env):
    """The localities that AccretiX has started end with it, also one that is
    stopped. Without the server, supervision would need two minutes for the
    others, and the stopped one would stay."""
    client = Client(command + ["--start-localities=2"], env=env)
    client.initialize()
    instance, = children_of(client.server.pid)
    localities = [p for p in started_by(env["TMPDIR"])
                  if p not in (instance, client.server.pid)]
    os.kill(localities[0], signal.SIGSTOP)
    os.kill(instance, signal.SIGKILL)
    client.server.stdin.close()
    code = client.server.wait(SOON)
    left = started_by(env["TMPDIR"])
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    print(f"  {len(localities)} localities, {len(left)} left", flush=True)
    return len(localities) == 2 and not left and code != 0


def close_with_open_call(command, **options):
    """The open question is still answered."""
    client = Client(command + ["--think-us=1000000"], **options)
    request = open_call(client)
    client.server.stdin.close()
    result = client.receive([request])[0]["result"]
    return not result.get("isError") and client.server.wait(SOON) == 0


def fail_to_start(command, **options):
    """Also if the program that starts the server ignores SIGCHLD."""
    client = Client(
        command + ["--hub-locality"],
        preexec_fn=lambda: signal.signal(signal.SIGCHLD, signal.SIG_IGN),
        **options)
    return client.server.wait(SOON) != 0


def main():
    failed = 0
    for check in (terminate_with_open_call, terminate_after_client_left,
                  terminate_during_start, kill_instance_with_open_call,
                  kill_instance_with_localities,
                  close_with_open_call, fail_to_start):
        with tempfile.TemporaryDirectory() as directory:
            start = time.monotonic()
            ok = check(sys.argv[1:], env={**os.environ, "TMPDIR": directory})
            left = os.listdir(directory)
            print(f"{check.__name__}: {'passed' if ok else 'failed'}, "
                  f"{time.monotonic() - start:.1f} s, left behind: {left}",
                  flush=True)
            failed += not ok or len(left) != 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
