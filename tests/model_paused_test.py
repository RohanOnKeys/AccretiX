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

import os
import signal
import subprocess
import sys
import tempfile
import time

from mcp_test import children_of

DETECT = 4    # seconds, supervision suspects a locality after half of it
PAUSE = 5     # it is taken for lost after about twice the detection time
LIMIT = 60    # seconds for all questions; they take about 25


def main():
    # A step takes a fraction of the step timeout, but for those that the pause
    # stops
    with tempfile.TemporaryFile("w+") as output:
        program = subprocess.Popen(
            sys.argv[1:] + [
                "--start-localities=0", "--model-locality",
                "--think-us=400000", "--step-timeout=3",
                f"--detect-ms={DETECT * 1000}"],
            stdout=output, stderr=subprocess.STDOUT)

        # The first questions are being answered then. The only locality it
        # starts is the model's, what else it starts has ended.
        time.sleep(4)
        [model] = children_of(program.pid)
        os.kill(model, signal.SIGSTOP)
        time.sleep(PAUSE)
        os.kill(model, signal.SIGCONT)

        try:
            code = program.wait(LIMIT)
        except subprocess.TimeoutExpired:
            print(f"FAILED: not all questions were answered in {LIMIT} s")
            code = 1
            os.kill(model, signal.SIGKILL)
            program.kill()
            program.wait()

        output.seek(0)
        text = output.read()
    print(text)
    if "the next model" in text:
        print("FAILED: the model was replaced, its locality was never lost")
        code = 1
    if " 0 restored" in text:
        print("FAILED: no step failed, the pause had no effect")
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
