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
power: as given-back, and the device's power is read while it is open, from a
folder that stands in for /sys. bad-power: a later value is one that
a dead card shows, so that is the last one read. lost-power: as lost, with
the power, which isn't read while the queue goes to the next model. In all of
these, the stand-in shows the value of a dead card while it opens and closes the
device and hands its queue over: a value read then ends the reading. no-limit,
no-sensor: the power can't be read, so the device isn't opened.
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

# The cases with the device's power, and those they are like in all else
POWER = {"power": "given-back", "bad-power": "given-back",
         "lost-power": "lost",
         "no-limit": "no-device", "no-sensor": "no-device"}
SENSOR = Path("sys/class/hwmon/hwmon0")    # in the folder of the case
GOOD, BAD = "35000000", "4294967295"    # microwatts

# HPX takes a value that comes later than 0.1 s for a missing one, which ends
# the reading. A busy machine can be that slow, so this gets another try.
TOO_SLOW = "a value of the power didn't come within 0.1 s"
TRIES = 3

LIMIT = 100    # seconds for the program, less than a try may take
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


def set_power(directory, value):
    """The device's power from now on. Whoever reads it sees all of it."""
    sensor = directory / SENSOR
    sensor.mkdir(parents=True, exist_ok=True)
    (sensor / "name").write_text("card\n", encoding="utf-8")
    (sensor / "new").write_text(value + "\n", encoding="utf-8")
    (sensor / "new").rename(sensor / "power1_input")


def fail_sensor(program, directory):
    """Once a good value was read, shows an impossible one until the program
    says that it has seen it, then a good one, which it must not read any
    more"""
    end = time.monotonic() + LIMIT / 2

    def wait_for(text):
        while (text not in (directory / "output").read_bytes()
               and program.poll() is None and time.monotonic() < end):
            time.sleep(0.01)

    wait_for(b",[uW]")
    set_power(directory, BAD)
    wait_for(b"isn't read any more")
    set_power(directory, GOOD)


def check_power(case, text, expect):
    """The values are printed only while the device is open"""
    lines = text.splitlines()
    values = [i for i, line in enumerate(lines)
              if line.startswith("/sensors{locality#0/total}/power@card,")]
    expect("a value of the power is wrong",
           all(lines[i].endswith(f",{GOOD},[uW]") for i in values))
    ended = [i for i, line in enumerate(lines) if "isn't read any more" in line]
    if any("didn't come within" in lines[i] for i in ended):
        expect(TOO_SLOW, False)    # the rest can't be told then
        return
    expect("no power was printed", values)
    if not values:
        return
    # of the last model
    handed_over = max(
        (i for i, line in enumerate(lines)
         if line.startswith("the model gets the device's queue")),
        default=len(lines))
    if case == "bad-power":
        expect("it doesn't say once that the power isn't read any more",
               len(ended) == 1)
        expect("the power was read again after an impossible value",
               ended and values[-1] < ended[0])
    else:
        expect("an impossible value was read", not ended)
        expect("the power wasn't read while the model used the device",
               values[-1] > handed_over)


def run(case, directory, command, environment):
    """Returns the exit code, whether a model got the queue, and how long the
    one after a lost one has waited for it."""
    with open(directory / "output", "wb") as output:
        program = subprocess.Popen(
            command, env=environment, stdout=output, stderr=subprocess.STDOUT)
    end = time.monotonic() + LIMIT
    waited = None
    try:
        model = take_queue(
            program, directory, POWER.get(case, case) == "given-back")
        if case == "bad-power" and model:
            fail_sensor(program, directory)
        if POWER.get(case, case) == "lost" and model:
            waited = lose_model(program, directory, model)
        return program.wait(end - time.monotonic()), model is not None, waited
    finally:
        for process in model_processes(program):
            os.kill(process, signal.SIGKILL)
        program.kill()    # does nothing if it has ended
        program.wait()


def try_case(case, place):
    """Returns what is wrong"""
    problems = []
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        ssh = directory / "ssh"
        ssh.write_text(SSH, encoding="utf-8")
        ssh.chmod(0o755)
        environment = {**os.environ,
                       "PATH": f"{directory}:{os.environ['PATH']}"}
        like = POWER.get(case, case)
        if case == "no-device":
            environment["HOLD_CARD_STAND_IN"] = "failed"
        command = sys.argv[3:] + [
            f"--model-locality={place}",
            "--detect-ms=2000", "--think-us=200000"]
        if place == "hosts":
            command.append("--hosts=127.0.0.1,other.invalid")
        command.append("--hold-card-dir=" + (
            "/no/such/directory" if case == "no-directory" else name))

        if case in POWER:
            set_power(directory, BAD)
            environment["HOLD_CARD_SENSOR"] = str(
                directory / SENSOR / "power1_input")
            command += [
                "--hold-card-power=" + (
                    "other" if case == "no-sensor" else "card"),
                f"--hpx:ini=hpx.sensors.path!={directory / 'sys'}"]
        if case == "no-limit":
            command.append("--hpx:ini=hpx.sensors.max_power.card!=0")

        code, used, waited = run(case, directory, command, environment)
        text = (directory / "output").read_text(encoding="utf-8")
        print(text)

        def expect(what, holds):
            if not holds:
                problems.append(what)

        time.sleep(1)    # the holder ends once nobody asks any more
        closed = list(directory.glob("holder-*.closed"))
        left_open = list(directory.glob("holder-*.left-open"))
        if like in ("no-device", "no-directory"):
            why = {"no-device": "can't open the device",
                   "no-directory": "/no/such/directory",
                   "no-limit": "only with a limit",
                   "no-sensor": "no device named 'other'"}[case]
            expect("the program doesn't fail", code == 1)
            expect("it doesn't say why", why in text)
            expect("a model got a queue", not used)
            if case in POWER:
                expect("the device was opened", not closed and not left_open)
        else:
            # 3: the device wasn't closed
            expect(f"the exit code is {code}",
                   code == (3 if like == "lost" else 0))
            expect("no model got the queue", used)
        if like == "given-back":
            expect("the device isn't closed", closed and not left_open
                   and "the device is closed" in text)
        if like == "lost":
            expect("the device isn't left open", left_open and not closed
                   and "the device wasn't closed" in text)
            expect("the next model didn't get the queue", waited is not None)
            if waited is not None:
                seconds, late = waited
                print(f"the next model got the queue after {seconds:.3f} s, "
                      f"or up to {late:.3f} s more")
                expect("that was too early", seconds >= WRITES_ARRIVE)
        if like in ("given-back", "lost") and case in POWER:
            check_power(case, text, expect)
        expect("no model takes the queue over" if like == "lost" else
               "a model takes the queue over from one that wasn't lost",
               ("takes over from a lost one" in text) == (like == "lost"))
        expect("the holder was told of the end of a model that still ran",
               not list(directory.glob("holder-*.too-early")))

    return problems


def main():
    case, place = sys.argv[1:3]
    for _ in range(TRIES):
        problems = try_case(case, place)
        if problems != [TOO_SLOW]:
            break
    for problem in problems:
        print(f"FAILED: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
