#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Stops the process of a model's locality on another host for good, so that
supervision takes the locality for lost while its process is still there. Checks
that the process has ended before the next model starts on that host, and that
all questions are answered.

The other hosts are names of this machine, and a script stands in for ssh. As
with the real one, the program it has started goes on if the script is ended.

    remote_model_lost_test.py answers|silent accretix [options]

answers: the host still answers, and gets the next model as well. silent: it
doesn't answer any more, so the next model starts on another one.
"""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import time

LIMIT = 100    # seconds for everything, less than the test may take
ENDS_WITHIN = 5    # seconds for a model's process after the end of the program

# Writes the process of each locality it starts to the file pids, and creates the
# file too_early if the one before still runs then. The host named in the file
# silent doesn't answer.
SSH = """#!/bin/sh
dir=$(dirname "$0")
while [ "$1" != "--" ]; do shift; done
host=$2 command=$3
[ "$(cat "$dir/silent" 2>/dev/null)" = "$host" ] && exec sleep 60
case $command in
*--hpx:connect*)
    old=$(tail -n 1 "$dir/pids" 2>/dev/null)
    if grep -qs ") [^Z] " "/proc/$old/stat"; then
        touch "$dir/too_early"
    fi
    setsid /bin/sh -c "$command" &
    echo $! >> "$dir/pids"
    wait $!
    ;;
*)
    # The next model has to wait for this. Longer than it takes to remove the lost
    # locality (5 s), which it waits for anyway, and less than the 10 s that the
    # program gives the end of a process
    sleep 8
    exec /bin/sh -c "$command"
    ;;
esac
"""


END = time.monotonic() + LIMIT


def read(path):
    with contextlib.suppress(FileNotFoundError):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return ""


def is_there(pid):
    # one that has ended may stay a zombie, if nobody collects it
    return bool(stat := read(f"/proc/{pid}/stat")) and ") Z " not in stat


def wait_for(program, output, what, ready):
    while not ready():
        if program.poll() is not None or time.monotonic() > END:
            sys.exit(f"FAILED: {what} is missing\n{read(output)}")
        time.sleep(0.1)


def wait_for_text(program, output, text):
    wait_for(program, output, f"'{text}'", lambda: text in read(output))


def pids_in(directory):
    return [int(pid) for pid in read(f"{directory}/pids").split()]


def run(program, directory, output, silent):
    """Returns the exit code, and what is wrong."""
    wait_for_text(program, output, "started the model's locality")
    model = pids_in(directory)[0]
    time.sleep(1)    # the first questions are being answered then
    if silent:
        with open(f"{directory}/silent", "w", encoding="utf-8") as f:
            f.write("127.0.0.1")
    os.kill(model, signal.SIGSTOP)

    problems = []
    if silent:
        # The next model doesn't wait for a host that doesn't answer
        wait_for(program, output, "the next model",
                 lambda: len(pids_in(directory)) == 2)
        wait_for_text(program, output,
                      "its process on 127.0.0.1 may still run")
        if not is_there(model):
            problems.append("the process on the silent host has ended")
        # HPX can't end while a message to it still waits for an answer
        os.kill(model, signal.SIGKILL)
    else:
        wait_for_text(program, output, "its process on 127.0.0.1 has ended")
        if is_there(model):
            problems.append("the process is still there")
    code = program.wait(max(1, END - time.monotonic()))

    if not silent and os.path.exists(f"{directory}/too_early"):
        problems.append("the next model started before the end of the last")

    pids = pids_in(directory)
    if len(pids) != 2:
        problems.append(f"{len(pids)} models were started, not 2")
    # hpx::finalize ends the last model together with the program, which doesn't
    # wait for its process: that can end a moment later
    end = time.monotonic() + ENDS_WITHIN
    while any(is_there(pid) for pid in pids):
        if time.monotonic() > end:
            problems.append("the process of a model is still there")
            break
        time.sleep(0.05)
    return code, problems


def main():
    silent = sys.argv[1] == "silent"
    with tempfile.TemporaryDirectory() as directory:
        with open(f"{directory}/ssh", "w", encoding="utf-8") as f:
            f.write(SSH)
        os.chmod(f"{directory}/ssh", 0o755)
        output = f"{directory}/output"
        hosts = "127.0.0.1,localhost" if silent else "127.0.0.1"

        with open(output, "wb") as out:
            program = subprocess.Popen(
                sys.argv[2:] + [
                    "--start-localities=0", "--model-locality=hosts",
                    f"--hosts={hosts}", "--think-us=400000",
                    "--detect-ms=2000"],
                stdout=out, stderr=subprocess.STDOUT,
                env={**os.environ,
                     "PATH": f"{directory}:{os.environ['PATH']}"})
        try:
            code, problems = run(program, directory, output, silent)
        except subprocess.TimeoutExpired:
            code = 1
            problems = [f"not all questions were answered in {LIMIT} s"]
        finally:
            program.kill()    # does nothing if it has ended
            program.wait()
            for pid in pids_in(directory):
                # the pid may belong to another process meanwhile
                if "--hpx:connect" in read(f"/proc/{pid}/cmdline"):
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
        text = read(output)

    print(text)
    for problem in problems:
        print(f"FAILED: {problem}")
    return 1 if problems else code


if __name__ == "__main__":
    sys.exit(main())
