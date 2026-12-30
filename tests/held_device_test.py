#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Runs the program with a stand-in for the holder of the card, and does with
the files of the card's queue what the engine on the card does. Checks that the
holder learns of a model's end only after its process has ended, that the next
model gets the queue of a lost one no sooner than 5 s after that, and that the
device is closed at the end, or left open if nobody gave the queue back.

    held_device_test.py CASE here|hosts accretix [options]

given-back: the model gives the queue back. lost: the model's process is
stopped, so supervision takes it for lost, and the next model takes the queue
over. no-device: the holder can't open the device. no-directory: the directory
for the queue isn't there on the model's host, so the device isn't opened.
hosts: the models run on another host, for which this machine stands in.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LIMIT = 100    # seconds for the program, less than the test may take
WRITES_ARRIVE = 5    # seconds between a lost model and the next one's queue

# Runs the command here. Only the first host answers.
SSH = """#!/bin/sh
while [ "$1" != "--" ]; do shift; done
[ "$2" = 127.0.0.1 ] || exit 255
exec /bin/sh -c "$3"
"""


def runs(pid):
    """Whether the process hasn't ended"""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return False
    return stat.rpartition(") ")[2][0] != "Z"


def model_processes(program):
    """The localities that the program has started and that still run, the
    oldest first"""
    result = []
    for process in Path("/proc").glob("[0-9]*"):
        try:
            arguments = (process / "cmdline").read_bytes().split(b"\0")
            stat = (process / "stat").read_text(encoding="utf-8")
        except OSError:
            continue    # has ended meanwhile
        fields = stat.rpartition(") ")[2].split()
        state, parent, start_time = fields[0], int(fields[1]), int(fields[19])
        if (b"--hpx:connect" in arguments and parent == program.pid
                and state != "Z"):
            result.append((start_time, int(process.name)))
    return [pid for _, pid in sorted(result)]


def take_queue(program, directory, gives_back):
    """What the engine does with the file of the first model. Returns the
    process of that model, or None if the program ends without one."""
    while not (files := list(directory.glob("*.queue"))):
        if program.poll() is not None:
            return None
        time.sleep(0.01)

    # The holder's stand-in looks for this process when it is told of its end.
    # The hub's comes after the model's
    model = model_processes(program)[0]
    holder, session = re.fullmatch(
        r"(holder-\w+)-s(\d+)\.queue", files[0].name).groups()
    (directory / holder / "used").write_text(str(model), encoding="utf-8")

    if files[0].read_text(encoding="utf-8") != f"handover {session}":
        sys.exit(f"FAILED: {files[0]} isn't the holder's handover")
    if gives_back:
        Path(f"{files[0]}.given-back").write_text(
            f"given back {session}", encoding="utf-8")
    files[0].rename(f"{files[0]}.used")
    return model


def lose_model(program, directory, model):
    """Stops the model's process for good, and waits until the next model has
    the file to take the queue over. Returns how many seconds after the end of
    that process it was written, or None if the program ends before. That is
    never too long: the end is seen late, by the second number returned at
    most."""
    used, = directory.glob("*.queue.used")
    handover = used.read_text(encoding="utf-8")
    used.write_text("taken", encoding="utf-8")
    time.sleep(1)    # the first questions are being answered then
    os.kill(model, signal.SIGSTOP)

    ended = last_seen = time.time()    # the clock of the files
    running = True
    while used.read_text(encoding="utf-8") != handover:
        if program.poll() is not None:
            return None
        if running:
            now = time.time()
            running = runs(model)
            if running:
                last_seen = now
            else:
                ended = time.time()
        time.sleep(0.001 if running else 0.01)
    if running:
        ended = time.time()    # it still runs: far too early
    waited = used.stat().st_mtime - ended, ended - last_seen
    next_model, = set(model_processes(program)) - {model}
    holder, = (d for d in directory.glob("holder-*") if d.is_dir())
    (holder / "used").write_text(str(next_model), encoding="utf-8")
    return waited


def run(case, directory, command, environment):
    """Returns the exit code, whether a model got the queue, and how long the
    one after a lost one has waited for it."""
    with open(directory / "output", "wb") as output:
        program = subprocess.Popen(
            command, env=environment, stdout=output, stderr=subprocess.STDOUT)
    end = time.monotonic() + LIMIT
    waited = None
    try:
        model = take_queue(program, directory, case == "given-back")
        if case == "lost" and model:
            waited = lose_model(program, directory, model)
        return program.wait(end - time.monotonic()), model is not None, waited
    finally:
        for process in model_processes(program):
            os.kill(process, signal.SIGKILL)
        program.kill()    # does nothing if it has ended
        program.wait()


def main():
    case, place = sys.argv[1:3]
    problems = []
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        ssh = directory / "ssh"
        ssh.write_text(SSH, encoding="utf-8")
        ssh.chmod(0o755)
        environment = {**os.environ,
                       "PATH": f"{directory}:{os.environ['PATH']}"}
        if case == "no-device":
            environment["HOLD_CARD_STAND_IN"] = "failed"
        command = sys.argv[3:] + [
            f"--model-locality={place}",
            "--detect-ms=2000", "--think-us=200000"]
        if place == "hosts":
            command.append("--hosts=127.0.0.1,other.invalid")
        command.append("--hold-card-dir=" + (
            "/no/such/directory" if case == "no-directory" else name))

        code, used, waited = run(case, directory, command, environment)
        text = (directory / "output").read_text(encoding="utf-8")
        print(text)

        def expect(what, holds):
            if not holds:
                problems.append(what)

        time.sleep(1)    # the holder ends once nobody asks any more
        closed = list(directory.glob("holder-*.closed"))
        left_open = list(directory.glob("holder-*.left-open"))
        if case in ("no-device", "no-directory"):
            why = {"no-device": "can't open the device",
                   "no-directory": "/no/such/directory"}[case]
            expect("the program doesn't fail", code == 1)
            expect("it doesn't say why", why in text)
            expect("a model got a queue", not used)
        else:
            # 3: the device wasn't closed
            expect(f"the exit code is {code}",
                   code == (3 if case == "lost" else 0))
            expect("no model got the queue", used)
        if case == "given-back":
            expect("the device isn't closed", closed and not left_open
                   and "the device is closed" in text)
        if case == "lost":
            expect("the device isn't left open", left_open and not closed
                   and "the device wasn't closed" in text)
            expect("the next model didn't get the queue", waited is not None)
            if waited is not None:
                seconds, late = waited
                print(f"the next model got the queue after {seconds:.3f} s, "
                      f"or up to {late:.3f} s more")
                expect("that was too early", seconds >= WRITES_ARRIVE)
        expect("no model takes the queue over" if case == "lost" else
               "a model takes the queue over from one that wasn't lost",
               ("takes over from a lost one" in text) == (case == "lost"))
        expect("the holder was told of the end of a model that still ran",
               not list(directory.glob("holder-*.too-early")))

    for problem in problems:
        print(f"FAILED: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
