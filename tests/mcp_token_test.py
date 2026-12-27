#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Checks that AccretiX's MCP endpoint answers only who knows its token.

    mcp_token_test.py accretix [options]
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

VARIABLE = "ACCRETIX_MCP_TOKEN"


def post(url, authorization):
    """The HTTP status of an initialize request."""
    headers = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
    if authorization is not None:
        headers["Authorization"] = authorization
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-11-25", "capabilities": {},
        "clientInfo": {"name": "mcp_token_test", "version": "1"}}}
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as directory:
        url_file = os.path.join(directory, "url")
        command = sys.argv[1:] + ["--serve-mcp=" + url_file]
        environment = {k: v for k, v in os.environ.items() if k != VARIABLE}

        # without a token it doesn't serve at all
        code = subprocess.run(command, env=environment, check=False,
                              stdin=subprocess.PIPE).returncode
        if code == 0 or os.path.exists(url_file):
            print("served without a token, exit code", code)
            failed += 1

        environment[VARIABLE] = "right"
        instance = subprocess.Popen(
            command, env=environment, stdin=subprocess.PIPE)
        while not os.path.exists(url_file):
            if instance.poll() is not None:
                sys.exit("AccretiX ended before it was ready")
            time.sleep(0.02)
        with open(url_file, encoding="ascii") as f:
            url = f.read().strip()

        for authorization, expected in (
                (None, 401), ("Bearer wrong", 401), ("Bearer ", 401),
                ("Bearer righ", 401), ("Bearer right", 200)):
            status = post(url, authorization)
            print(authorization, "->", status)
            if status != expected:
                print("expected", expected)
                failed += 1

        instance.stdin.close()
        code = instance.wait()
        print("exit code:", code)
    sys.exit(1 if failed or code else 0)


if __name__ == "__main__":
    main()
