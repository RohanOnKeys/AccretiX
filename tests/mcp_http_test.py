#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Asks AccretiX's agents through the MCP server over HTTP, from several
clients at the same time, each with a session of its own. Like mcp_test.py, it
shares no code with the server.

    mcp_http_test.py --questions=FILE [--tool=ask] [--clients=N]
        [--expect-lost] [--tls] -- accretix_mcp [options]

Each client asks all questions of the file at the same time. Succeeds if all
answers are right, the server doesn't start without a token, refuses requests
without the right one, and ends with 0 after SIGTERM. With --expect-lost,
agents have to be lost while they work. With --tls, all of it goes over HTTPS,
with a certificate from a throwaway authority that the clients trust; a plain
HTTP request and a client that doesn't trust the authority get no answer.
"""

import argparse
import concurrent.futures
import http.client
import json
import os
import secrets
import signal
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from mcp_end_test import SOON
from mcp_test import children_of, parse_questions

VARIABLE = "ACCRETIX_MCP_CLIENT_TOKEN"
PROTOCOL = "2025-11-25"


def read_messages(response):
    """The JSON-RPC messages of a response, as JSON or as server-sent
    events. An event without data, which a stream may begin with, carries no
    message."""
    body = response.read().decode()
    if response.headers.get_content_type() != "text/event-stream":
        return [json.loads(body)] if body.strip() else []
    messages = []
    data = []
    for line in body.splitlines() + [""]:
        if line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
        elif not line:
            if "".join(data).strip():
                messages.append(json.loads("\n".join(data)))
            data = []
    return messages


class Client:
    """A client with a session of its own. Its requests can be sent from
    several threads at the same time, once it is initialized. Over HTTPS,
    the context says which authorities it trusts."""

    def __init__(self, url, token, context=None):
        self.url = url
        self.token = token
        self.context = context
        self.session = None
        self.last_id = 0

    def post(self, message, token=None):
        """The HTTP status and the messages of the response."""
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        token = self.token if token is None else token
        if token:
            headers["Authorization"] = "Bearer " + token
        if self.session:
            headers["Mcp-Session-Id"] = self.session
            headers["MCP-Protocol-Version"] = PROTOCOL
        request = urllib.request.Request(
            self.url, json.dumps(message).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=120,
                                        context=self.context) as response:
                if self.session is None:
                    self.session = response.headers.get("Mcp-Session-Id")
                return response.status, read_messages(response)
        except urllib.error.HTTPError as e:
            return e.code, []
        except (OSError, http.client.HTTPException):
            return None, []    # the server has closed the connection

    def next_id(self):
        self.last_id += 1
        return self.last_id

    def request(self, method, params=None, request_id=None):
        """The response, or None if there is none."""
        if request_id is None:
            request_id = self.next_id()
        _, messages = self.post({"jsonrpc": "2.0", "id": request_id,
                                 "method": method, "params": params or {}})
        for message in messages:
            if message.get("id") == request_id and "method" not in message:
                return message
        return None

    def initialize(self):
        response = self.request("initialize", {
            "protocolVersion": PROTOCOL, "capabilities": {},
            "clientInfo": {"name": "mcp_http_test", "version": "1"}})
        self.post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return response is not None and self.session is not None

    def ask(self, tool, question, request_id):
        """A call of the tool, with a number given before, as the calls run
        in several threads."""
        return self.request("tools/call", {
            "name": tool, "arguments": {"question": question}}, request_id)


def make_certificates(directory):
    """A throwaway certificate authority, and a certificate for 127.0.0.1
    from it, made with the openssl command. Returns the files of the
    authority, of the certificate and of its key."""
    def path(name):
        return os.path.join(directory, name)
    key = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
           "-nodes"]
    # what Python's strict checks want of a certificate for a server
    with open(path("extensions"), "w", encoding="ascii") as f:
        f.write("subjectAltName=IP:127.0.0.1\n"
                "basicConstraints=critical,CA:FALSE\n"
                "keyUsage=critical,digitalSignature\n"
                "extendedKeyUsage=serverAuth\n"
                "subjectKeyIdentifier=hash\n"
                "authorityKeyIdentifier=keyid,issuer\n")
    for arguments in (
            ["req", "-x509", *key, "-keyout", path("authority.key"),
             "-out", path("authority.pem"), "-days", "1",
             "-subj", "/CN=AccretiX test authority",
             "-addext", "basicConstraints=critical,CA:TRUE",
             "-addext", "keyUsage=critical,keyCertSign"],
            ["req", *key, "-keyout", path("server.key"),
             "-out", path("server.csr"), "-subj", "/CN=127.0.0.1"],
            ["x509", "-req", "-in", path("server.csr"),
             "-CA", path("authority.pem"), "-CAkey", path("authority.key"),
             "-CAcreateserial", "-days", "1", "-extfile", path("extensions"),
             "-out", path("server.pem")]):
        subprocess.run(["openssl", *arguments], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path("authority.pem"), path("server.pem"), path("server.key")


def launch(command, url_file, token, port=0, tls=None, **options):
    """Starts the server on the port, 0 for one that the system chooses, with
    the token for its clients if there is one. tls is the certificate and its
    key, for HTTPS."""
    own = [f"--http={port}", "--http-url-file=" + url_file]
    if tls is not None:
        own += ["--http-certificate=" + tls[0], "--http-key=" + tls[1]]
    command = command[:1] + own + command[1:]
    environment = {k: v for k, v in options.pop("env", os.environ).items()
                   if k != VARIABLE}
    if token is not None:
        environment[VARIABLE] = token
    return subprocess.Popen(command, env=environment,
                            stdin=subprocess.DEVNULL, **options)


def start(command, directory, token, **options):
    """Starts the server, and waits until it listens. Returns it and its URL,
    or None as the URL if it has ended before."""
    url_file = os.path.join(directory, "url")
    server = launch(command, url_file, token, **options)
    while not os.path.exists(url_file):
        if server.poll() is not None:
            return server, None
        time.sleep(0.02)
    with open(url_file, encoding="ascii") as f:
        return server, f.read().strip()


def is_right(response, answer, error):
    result = (response or {}).get("result", {})
    content = result.get("structuredContent")
    return bool(not result.get("isError") and content
                and abs(content["answer"] - answer) <= error
                and float(result["content"][0]["text"]) == content["answer"])


def check(args, url, token, context):
    """Asks with several clients. Returns the number of failed checks."""
    failed = 0
    initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": PROTOCOL, "capabilities": {},
                             "clientInfo": {"name": "x", "version": "1"}}}

    # who doesn't know the token gets no session
    for given in ("", "wrong", token[:-1], token + "0"):
        status, _ = Client(url, given, context).post(initialize)
        if status != 401:
            print(f"token '{given}': HTTP {status} instead of 401")
            failed += 1

    # over HTTPS, neither plain HTTP on the same port, nor a client that
    # doesn't trust the authority of the certificate gets an answer
    if context is not None:
        for what, client in (
                ("plain HTTP", Client(url.replace("https", "http", 1), token)),
                ("an unknown authority",
                 Client(url, token, ssl.create_default_context()))):
            status, _ = client.post(initialize)
            if status is not None:
                print(f"{what}: HTTP {status} instead of no answer")
                failed += 1

    clients = [Client(url, token, context) for _ in range(args.clients)]
    for client in clients:
        if not client.initialize():
            print("a client got no session")
            return failed + 1
        tools = (client.request("tools/list") or {}).get("result", {})
        if args.tool not in [t["name"] for t in tools.get("tools", [])]:
            print("missing:", args.tool)
            failed += 1

    # nor a call with the session of another client
    status, _ = clients[0].post({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": args.tool, "arguments": {"question": "?"}}},
        "wrong")
    if status != 401:
        print(f"a call without the token: HTTP {status}, not 401")
        failed += 1

    # all clients ask all questions at the same time
    questions = parse_questions(args.questions)
    calls = [(client, client.next_id(), question)
             for client in clients for question in questions]
    with concurrent.futures.ThreadPoolExecutor(len(calls)) as pool:
        responses = list(pool.map(
            lambda call: call[0].ask(args.tool, call[2][0], call[1]), calls))
    right = 0
    lost = 0
    for (_, _, (question, answer, error)), response in zip(calls, responses):
        if is_right(response, answer, error):
            right += 1
            lost += response["result"]["structuredContent"]["lost_agents"]
        else:
            print("wrong:", question, json.dumps(response))
    print(right, "of", len(calls), "right from", len(clients), "clients,",
          lost, "agents lost")
    failed += len(calls) - right
    if args.expect_lost and lost == 0:
        print("no agent was lost")
        failed += 1
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--tool", default="ask")
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--expect-lost", action="store_true")
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    failed = 0

    with tempfile.TemporaryDirectory() as directory:
        tls = None
        context = None
        if args.tls:
            authority, certificate, key = make_certificates(directory)
            tls = (certificate, key)
            context = ssl.create_default_context(cafile=authority)

        # without a token for its clients it doesn't start
        server, url = start(args.command, directory, None)
        if url is not None:
            server.kill()
        if url is not None or server.wait() == 0:
            print("started without a token")
            failed += 1

        token = secrets.token_hex(32)
        server, url = start(args.command, directory, token, tls=tls)
        try:
            if url is None:
                sys.exit("the server ended before it was ready")
            print("url:", url)
            if url.startswith("https://") != args.tls:
                print("the URL has the wrong scheme")
                failed += 1
            failed += check(args, url, token, context)
            server.send_signal(signal.SIGTERM)
            code = server.wait(SOON)
            print("exit code of the server:", code)
        finally:
            # nothing stays behind if a check has failed on the way
            if server.poll() is None:
                for child in children_of(server.pid):
                    os.kill(child, signal.SIGKILL)
                server.kill()
    if failed or code != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
