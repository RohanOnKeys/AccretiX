#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Compares the performance counters of a language model on a locality of its
own with what the program prints for each request (--model-times).

    model_counters_test.py [--emulated-tensix] accretix [options]
"""

import re
import subprocess
import sys
import tempfile

NAMES = ("requests/completed", "requests/active", "tokens/generated",
         "tokens/prompt", "tokens/rate", "time/first-token",
         "time/first-token-median", "time/first-token-99", "time/waiting",
         "time/prompt", "time/next-token", "time/steps", "time/prompt-steps",
         "device/waiting", "device/preparing", "device/sending",
         "device/reading", "device/copying", "device/on-cpu",
         "device/operations/on-cpu", "device/operations/lists",
         "device/operations/single")

# the model is on emulated Tensix cores
TENSIX = "--emulated-tensix" in sys.argv

REQUEST = re.compile(
    r"^request: .*: waited ([\d.]+) ms, prompt of (\d+) tokens ([\d.]+) ms, "
    r"reply of (\d+) tokens ([\d.]+) ms$", re.MULTILINE)

# /accretix{locality#0/total}/tokens/rate,1,12.3,[s],45,[1/s]
COUNTER = re.compile(
    r"^/accretix\{[^}]*\}/([\w/-]+),\d+,[\d.]+,\[s\],([\d.e+-]+)",
    re.MULTILINE)


def main():
    counters = [f"--hpx:print-counter=/accretix/{name}" for name in NAMES]
    # HPX prints them several times, as each time the model answers only with
    # what is new, and once more at the end of the program. Into a file, as the
    # lines could mix with those of the program otherwise.
    with tempfile.NamedTemporaryFile("r", encoding="utf-8") as printed:
        result = subprocess.run(
            [*sys.argv[2 if TENSIX else 1:], "--model-times", *counters,
             "--hpx:print-counter-interval=200",
             f"--hpx:print-counter-destination={printed.name}"],
            stdout=subprocess.PIPE, text=True, check=False)
        lines = COUNTER.findall(printed.read())
    print(result.stdout)
    if result.returncode != 0:
        sys.exit(f"FAILED: exit code {result.returncode}")

    requests = [[float(number) for number in request]
                for request in REQUEST.findall(result.stdout)]
    values = {name: float(value) for name, value in lines}    # the last ones
    if not requests or set(values) != set(NAMES):
        sys.exit("FAILED: no requests, or not all counters")
    seen = {value for name, value in lines if name == "requests/completed"}
    print(f"{len(lines) // len(NAMES)} times, requests: {len(seen)} values")
    if len(seen) < 3:
        sys.exit("FAILED: the counters weren't read between the requests")

    waited, prompt_sizes, prompt, tokens, reply = map(sum, zip(*requests))
    n = len(requests)
    if 0 in (request[3] for request in requests):
        sys.exit("FAILED: an empty reply, whose times aren't in the averages")
    failed = []

    def check(name, expected, tolerance=0.0):
        value = values[name]
        tolerance += expected * 1e-5    # HPX prints 6 digits
        print(f"{name}: {value:.0f}, expected {expected:.0f}")
        if abs(value - expected) > tolerance:
            failed.append(name)

    # The lines have the times in ms with one digit, the counters are in ns.
    # An average can be off by the rounding of one line.
    rounding = 0.1e6
    # A reply without an end has as many tokens as the program allows, 256
    ends = sum(request[3] < 256 for request in requests)
    check("requests/completed", n)
    check("requests/active", 0)
    # The last step can end after the last answer, and is missing then. It has
    # a token only for a reply without an end.
    check("tokens/generated", tokens, n - ends)
    check("time/waiting", waited / n * 1e6, rounding)
    check("time/prompt", prompt / n * 1e6, rounding)
    check("time/first-token", (waited + prompt) / n * 1e6, 2 * rounding)
    first = sorted(request[0] + request[2] for request in requests)
    for name, percent in (("median", 50), ("99", 99)):
        # rounded up
        check(f"time/first-token-{name}",
              first[(n * percent + 99) // 100 - 1] * 1e6, 2 * rounding)
    # The first token isn't in this time, the step for the end of a reply is
    check("time/next-token", reply / (tokens - n + ends) * 1e6, rounding)

    # Later requests of a conversation find most of their prompt in the cache
    if not 0 < values["tokens/prompt"] <= prompt_sizes:
        failed.append("tokens/prompt")
    if not 0 < values["time/prompt-steps"] < values["time/steps"]:
        failed.append("time/steps")
    # Within the steps, as there is no KV store here. All zeros if the model
    # isn't on Tensix cores; with emulated ones, the CPU computes everything.
    device = {name: value for name, value in values.items()
              if name.startswith("device/")}
    print(f"time/steps: {values['time/steps']:.0f}, " + ", ".join(
        f"{name}: {value:.0f}" for name, value in device.items()))
    if any(value < 0 for value in device.values()) or \
            sum(value for name, value in device.items()
                if "operations" not in name) > values["time/steps"] * 1.0001:
        failed.append("device")
    if TENSIX and 0 in (values["device/on-cpu"], values["device/preparing"],
                        values["device/operations/on-cpu"]):
        failed.append("device/on-cpu")
    # a whole number: 0 if the program was slow to start
    if not 0 <= values["tokens/rate"] <= tokens / (values["time/steps"] / 1e9):
        failed.append("tokens/rate")
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)}")


if __name__ == "__main__":
    main()
