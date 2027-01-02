#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Kills the process of the model's locality while a tool runs that must not run
twice. The tool takes longer than the step timeout, but less than twice as long.
The hub must not give its agent up because the model doesn't answer: checks that
the tool has run once only, and that its result is in the right answer.

    model_lost_in_tool_test.py accretix [options]

The tool is the one of python/heated_rod_slow.py.
"""

import os
import signal
import subprocess
import sys
import tempfile
import time

from mcp_test import localities_of

START = 60    # seconds until the tool runs, at most
LIMIT = 60    # seconds until the question is answered after that

QUESTION = (
    "The left end has 50 degrees, the right end 0, and the rest starts at 0. "
    "What is the temperature of point 10 after 200 steps? | 15.7614 | 0.01\n")


def text_of(path):
    with open(path, encoding="utf-8", errors="replace") as file:
        return file.read()


def run(program, runs):
    """Kills the model once the tool runs, returns the program's exit code."""
    end = time.monotonic() + START
    while not text_of(runs):
        if program.poll() is not None or time.monotonic() > end:
            print("FAILED: the tool didn't run")
            return 1
        time.sleep(0.02)

    # the only locality the program starts, what else it started has ended
    [model] = localities_of(program.pid)
    os.kill(model, signal.SIGKILL)
    try:
        return program.wait(LIMIT)
    except subprocess.TimeoutExpired:
        print(f"FAILED: the question wasn't answered in {LIMIT} s")
        return 1


def main():
    with tempfile.TemporaryDirectory() as directory:
        questions = os.path.join(directory, "questions.txt")
        runs = os.path.join(directory, "runs")
        output = os.path.join(directory, "output")
        with open(questions, "w", encoding="utf-8") as file:
            file.write(QUESTION)
        open(runs, "w", encoding="utf-8").close()

        with open(output, "wb") as out:
            program = subprocess.Popen(
                sys.argv[1:] + [
                    f"--questions={questions}", "--start-localities=0",
                    "--model-locality", "--step-timeout=2",
                    "--detect-ms=4000", "--print-steps"],
                stdout=out, stderr=subprocess.STDOUT,
                env={**os.environ, "ACCRETIX_TEST_RUNS": runs})
            try:
                code = run(program, runs)
            finally:
                program.kill()    # does nothing if it has ended
                program.wait()
        text = text_of(output)
        calls = text_of(runs).splitlines()

    print(text)
    if calls != ["10 200"]:
        print(f"FAILED: the tool should have run once, but ran for {calls}")
        code = 1
    if "isn't known" in text:
        print("FAILED: the hub has given the agent up while its tool ran")
        code = 1
    if "the next model" not in text:
        print("FAILED: the model wasn't replaced, the kill had no effect")
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
