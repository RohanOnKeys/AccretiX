#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Asks AccretiX's agents through the MCP server, as a client that shares no
code with it: it writes and reads the messages of the protocol itself.

    mcp_test.py --questions=FILE [--tool=ask] [--require-right=N]
        [--expect-tool=NAME:TEXT] [--expect-lost] [--kill]
        -- accretix_mcp [options]

All questions of the file are asked at the same time. Succeeds if all answers
are right, the server refuses what it should, and ends with 0. With
--require-right, N right answers are enough, for small language models. With
--expect-tool, the server has to offer this tool, with TEXT in its description.
With --expect-lost, agents have to be lost while they work. With --kill,
AccretiX is killed after the answers: a call then has an error, and the server
doesn't end with 0 (it needs --restarts=0 for that).
"""

import argparse
import json
import os
import signal
import subprocess
import sys


def parse_questions(name):
    """The lines "question | answer | accepted error | kind"."""
    with open(name, encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    rows = [line.split("|") for line in lines if line and line[0] != "#"]
    return [(r[0].strip(), float(r[1]), float(r[2])) for r in rows]


class Client:
    def __init__(self, command, **options):
        self.server = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            **options)
        self.last_id = 0

    def send(self, method, params=None, notification=False):
        message = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            self.last_id += 1
            message["id"] = self.last_id
        self.server.stdin.write(json.dumps(message) + "\n")
        self.server.stdin.flush()
        return self.last_id

    def receive(self, ids):
        """The responses to the requests, which come in any order."""
        responses = {}
        while set(ids) - responses.keys():
            line = self.server.stdout.readline()
            if not line:
                sys.exit("the server ended without all responses")
            message = json.loads(line)
            if "id" in message and "method" not in message:
                responses[message["id"]] = message
        return [responses[i] for i in ids]

    def request(self, method, params=None):
        return self.receive([self.send(method, params)])[0]

    def initialize(self):
        self.request("initialize", {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "mcp_test", "version": "1"}})
        self.send("notifications/initialized", notification=True)


def command_line(pid):
    """Empty for a process that has ended."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read()
    except OSError:
        return b""


def children_of(pid):
    """The processes started by any thread of the given one."""
    children = []
    for thread in os.listdir(f"/proc/{pid}/task"):
        try:
            with open(f"/proc/{pid}/task/{thread}/children",
                      encoding="ascii") as f:
                children += [int(child) for child in f.read().split()]
        except FileNotFoundError:
            pass    # the thread has just ended
    return children


def localities_of(pid):
    """The localities started by the given one, once they run their program and
    until they have ended. A child with the command line of its parent isn't
    one: it hasn't started its program yet, or never will, as the process
    through which HPX's Blackhole parcelport forks the one that keeps the host's
    memory (bh-host-keeper)."""
    own = command_line(pid)
    return [child for child in children_of(pid)
            if command_line(child) not in (b"", own)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--tool", default="ask")
    parser.add_argument("--require-right", type=int)
    parser.add_argument("--expect-tool")
    parser.add_argument("--expect-lost", action="store_true")
    parser.add_argument("--kill", action="store_true")
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()

    client = Client(args.command)
    client.initialize()

    tools = {t["name"]: t["description"]
             for t in client.request("tools/list")["result"]["tools"]}
    print("tools:", ", ".join(tools))
    failed = 0
    for name in ("ask", "ask_rod_agent", "ask_plate_agent",
                 "ask_coordinator_agent"):
        if name not in tools:
            print("missing:", name)
            failed += 1
    if args.expect_tool:
        name, text = args.expect_tool.split(":", 1)
        if text not in tools.get(name, ""):
            print("missing:", name, "with the description", text)
            failed += 1

    questions = parse_questions(args.questions)
    ids = [client.send("tools/call", {
        "name": args.tool, "arguments": {"question": q}})
        for q, _, _ in questions]
    right = 0
    lost = 0
    for (question, answer, error), r in zip(questions, client.receive(ids)):
        result = r.get("result", {})
        content = result.get("structuredContent")
        if (not result.get("isError") and content
                and abs(content["answer"] - answer) <= error
                and float(result["content"][0]["text"]) == content["answer"]):
            right += 1
            lost += content["lost_agents"]
        else:
            print("wrong:", question, json.dumps(r))
    print(right, "of", len(questions), "right,", lost, "agents lost")
    required = args.require_right
    if required is None:
        required = len(questions)
    failed += max(required - right, 0)
    if args.expect_lost and lost == 0:
        print("no agent was lost")
        failed += 1

    # calls that can't be answered have an error, and don't end the server
    refused = [("ask_nobody", {"question": "?"}), (args.tool, {}),
               (args.tool, {"question": ""})]
    if args.kill:
        for child in children_of(client.server.pid):
            os.kill(child, signal.SIGKILL)
        refused.append((args.tool, {"question": questions[0][0]}))
    for name, arguments in refused:
        r = client.request("tools/call",
                           {"name": name, "arguments": arguments})
        if "error" not in r and not r["result"].get("isError"):
            print("not refused:", name, arguments, json.dumps(r))
            failed += 1

    client.server.stdin.close()
    code = client.server.wait()
    print("exit code of the server:", code)
    if failed or (code != 0) != args.kill:
        # for the tests that look at the output instead of the exit code
        print("FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
