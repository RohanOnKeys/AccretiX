#!/usr/bin/env python3
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Stands in for hold_card of TheHPXProject's tt-metal, without a card: gives the
# same answers to the same questions. A model has used the queue if there is a
# file "used" in the directory, and has given it back with a file that says so.
# If "used" has the number of the model's process, that must have ended when the
# holder is told so: otherwise this creates DIR.too-early.
#
# HOLD_CARD_STAND_IN in the environment makes it misbehave:
#   failed      can't open the device
#   silent      ends without a word while it opens the device
#   version     speaks another version
#   slow        answers the first promise only after 3 s
#   dies        ends at the first promise
#
# HOLD_CARD_SENSOR: the file with the card's power. Nobody may read it while the
# card is opened or closed, or its queue handed over: it has the value of a dead
# card then, for longer than the time between two values.

import os
import sys
import time

folder = sys.argv[1]
how = os.environ.get("HOLD_CARD_STAND_IN", "")
used = os.path.join(folder, "used")
GOOD, DEAD = 35000000, 4294967295
session, lease, state = 0, 0, "handed over"
slow = how == "slow"


def show_power(microwatts):
    sensor = os.environ.get("HOLD_CARD_SENSOR")
    if sensor:
        with open(sensor + ".new", "w") as file:
            file.write(f"{microwatts}\n")
        os.rename(sensor + ".new", sensor)
        if microwatts == DEAD:
            time.sleep(1.5)


def say(line):
    print(line, flush=True)


def hand_over():
    global session
    session += 1
    if os.path.exists(used):
        os.remove(used)
    with open(path(), "w") as file:
        file.write(f"handover {session}")


def path():
    return os.path.join(folder, f"handover-{session}.bin")


def user_runs():
    try:
        with open(used) as file:
            pid = int(file.read())
        with open(f"/proc/{pid}/stat") as file:
            return ") Z " not in file.read()
    except (OSError, ValueError):
        return False    # nobody has used it, or the process has ended


def answer(words):
    global lease, state, slow
    fresh = not os.path.exists(used)
    if words == ["promise", f"s{session}"] and state == "handed over":
        if how == "dies":
            sys.exit(3)
        if slow:
            slow = False
            time.sleep(3)
        state = "leased"
        lease += 1
        return f"yes {lease} {'fresh' if fresh else 'take-over'} {path()}"
    if words[0] in ("ended", "returned") and state == "leased":
        if words[1] != str(lease):
            return "no this lease isn't out"
        if user_runs():
            with open(folder + ".too-early", "w"):
                pass
        state = "handed over"
        if words[0] == "ended":
            return "ok"
        with open(words[2]) as file:
            if file.read() != f"given back {session}":
                return "no it isn't where the file says"
        state = "taken back"
        return "ok"
    if words == ["hand-over"] and state == "taken back":
        hand_over()
        state = "handed over"
        return f"ready s{session}"
    if words == ["close"] and (
        state == "taken back" or (state == "handed over" and fresh)
    ):
        state = "closed"
        return "ok"
    return "no this isn't allowed now"


# As the holder does, which would become a part of the job
if "PMIX_RANK" in os.environ or os.listdir(folder) or how == "failed":
    say("0 failed can't open the device")
    sys.exit(1)
if how == "silent":
    sys.exit(3)
hand_over()
show_power(DEAD)
show_power(GOOD)
say(f"0 ready {2 if how == 'version' else 1} s{session}")
for line in sys.stdin:
    number, *words = line.rstrip("\n").split(" ", 3)
    show_power(DEAD)
    reply = answer(words)
    if state != "closed":
        show_power(GOOD)
    say(f"{number} {reply}")
    if state == "closed":
        with open(folder + ".closed", "w"):
            sys.exit(0)

# Nobody asks any more
with open(folder + (".left-open" if os.path.exists(used) else ".closed"), "w"):
    pass
