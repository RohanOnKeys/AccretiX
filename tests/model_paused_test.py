#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Stops the process of the model's locality until supervision suspects the
locality of being lost, and lets it go on before it is taken for lost. Meanwhile
the steps of the agents time out. Checks that all questions are answered, by the
same model.

    model_paused_test.py accretix [options]
"""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import time

from mcp_test import localities_of

DETECT = 4    # seconds, supervision suspects a locality after half of it
PAUSE = 5     # it is taken for lost after about twice the detection time
START = 30    # seconds until the model's locality has started, at most
LIMIT = 60    # seconds for all questions; they take about 25


def text_of(output):
    # seek() and read() would move the position at which the program writes
    size = os.fstat(output.fileno()).st_size
    return os.pread(output.fileno(), size, 0).decode()


def wait_for_model(program, output):
    """Waits until the model is there, returns the process of its locality."""
    end = time.monotonic() + START
    while "started the model's locality" not in text_of(output):
        if program.poll() is not None or time.monotonic() > end:
            sys.exit(f"FAILED: the model didn't start\n{text_of(output)}")
        time.sleep(0.1)
    # the only locality the program starts, what else it started has ended
    [model] = localities_of(program.pid)
    return model


def run(program, output):
    model = wait_for_model(program, output)
    try:
        time.sleep(1)    # the first questions are being answered then
        os.kill(model, signal.SIGSTOP)
        time.sleep(PAUSE)
        os.kill(model, signal.SIGCONT)
        return program.wait(LIMIT)
    except subprocess.TimeoutExpired:
        print(f"FAILED: not all questions were answered in {LIMIT} s")
        return 1
    finally:
        if program.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(model, signal.SIGKILL)


def main():
    with tempfile.TemporaryFile() as output:
        # A step takes a fraction of the step timeout, but for those that the
        # pause stops: the hub gives them up after the timeout, and once more
        # the same time in which the model doesn't say what it does
        program = subprocess.Popen(
            sys.argv[1:] + [
                "--start-localities=0", "--model-locality",
                "--think-us=400000", "--step-timeout=2",
                f"--detect-ms={DETECT * 1000}"],
            stdout=output, stderr=subprocess.STDOUT)
        try:
            code = run(program, output)
        finally:
            program.kill()    # does nothing if it has ended
            program.wait()
        text = text_of(output)

    print(text)
    if "was suspected of being lost, but goes on" not in text:
        print("FAILED: supervision didn't suspect the model's locality")
        code = 1
    if "the next model" in text:
        print("FAILED: the model was replaced, its locality was never lost")
        code = 1
    if " 0 restored" in text:
        print("FAILED: no step failed, the pause had no effect")
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
