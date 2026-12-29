#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""The module accretix of a file with tools for an agent:

    from accretix import tool

    @tool
    def cooling_time(length: float, material: str) -> float:
        '''Time in seconds until the rod has cooled down.

        Args:
            length: length of the rod in meters
            material: copper, steel or aluminum

        Examples:
            How long does a copper rod of 1 m take to cool down?
        '''

AccretiX makes a kind of agent of each such file (python/python_agents.cpp).
"""

import importlib.util
import inspect
import math
import numbers
import pathlib
import re
import sys
import typing
import zlib

__all__ = ["tool"]

# the types of the parameters, as JSON schema calls them
_TYPES = {float: "number", int: "integer", str: "string"}

_SECTION = re.compile(r"(Args|Returns|Raises|Examples):\s*$")


def tool(function):
    """Makes a function a tool of the agent of its file."""
    _describe(function)  # an error is reported where the function is defined
    function._accretix_tool = True
    return function


def _split(text):
    """The text of a docstring before its sections, and their lines."""
    description, sections, lines = [], {}, None
    for line in inspect.cleandoc(text or "").splitlines():
        start = _SECTION.match(line)
        if start:
            lines = sections.setdefault(start[1], [])
        elif lines is None:
            description.append(line)
        elif line.strip():
            lines.append(line)
    return " ".join(" ".join(description).split()), sections


def _arguments(lines):
    """The descriptions of the parameters. A line that is indented further than
    the first one goes on with the parameter before it."""
    result, name = {}, None
    indent = min((len(l) - len(l.lstrip()) for l in lines), default=0)
    for line in lines:
        start = re.match(r"(\w+)\s*(?:\([^)]*\))?:\s*(.*)", line[indent:])
        if start:
            name = start[1]
            result[name] = start[2]
        elif name:
            result[name] += " " + line.strip()
    return result


def _describe(function):
    """The name, the description, the examples, and the parameters of a tool:
    their names, types and descriptions."""
    name = function.__name__
    description, sections = _split(function.__doc__)
    if not description:
        raise TypeError(f"the tool {name} needs a docstring")

    hints = typing.get_type_hints(function)
    if hints.get("return") not in (float, int):
        raise TypeError(f"the tool {name} has to return a float or an int")

    texts = _arguments(sections.get("Args", []))
    parameters = []
    for p in inspect.signature(function).parameters.values():
        if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            raise TypeError(f"the tool {name} can't have the parameter {p}")
        if hints.get(p.name) not in _TYPES:
            raise TypeError(
                f"the parameter {p.name} of the tool {name} has to be a "
                "float, an int or a str"
            )
        parameters.append(
            (p.name, _TYPES[hints[p.name]], texts.get(p.name, p.name))
        )
    examples = [line.strip() for line in sections.get("Examples", [])]
    return name, description, examples, parameters


def _caller(function, parameters):
    """The function as AccretiX calls it: with the numbers and the texts, each
    in the order of the parameters that take them."""

    def call(values, texts):
        values, texts, arguments = iter(values), iter(texts), {}
        for name, kind, _ in parameters:
            if kind == "string":
                arguments[name] = next(texts)
                continue
            value = next(values)
            if kind == "integer":
                if value != int(value):
                    raise ValueError(f"{name} has to be a whole number")
                value = int(value)
            arguments[name] = value

        result = function(**arguments)
        if not isinstance(result, numbers.Real) or not math.isfinite(result):
            raise TypeError(f"the result {result!r} isn't a number")
        return float(result)

    return call


def _load(path):
    """Runs a file. Returns the name of its agent, its version, its
    description, and its tools: their names, descriptions, parameters and the
    functions that call them."""
    path = pathlib.Path(path).resolve()
    name = path.stem
    if not re.fullmatch(r"[A-Za-z]\w*", name):
        raise ValueError(f"{path}: the file's name can't be that of an agent")

    # the file may import others next to it
    if str(path.parent) not in sys.path:
        sys.path.append(str(path.parent))
    spec = importlib.util.spec_from_file_location(f"accretix_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    tools, descriptions, examples = [], [], []
    for function in vars(module).values():
        if getattr(function, "_accretix_tool", False):
            tool_name, text, questions, parameters = _describe(function)
            tools.append(
                (tool_name, text, parameters, _caller(function, parameters))
            )
            descriptions.append(text)
            examples += questions
    if not tools:
        raise ValueError(f"{path}: there is no function with @tool")
    if any(t[0] == "answer" for t in tools):
        raise ValueError(f"{path}: 'answer' is the tool that ends an agent")

    # What the agent is chosen by: the file's docstring, or its tools'
    description = _split(module.__doc__)[0] or " ".join(descriptions)
    if examples:
        description += " Questions for it, for example: " + " ".join(examples)

    # an agent only goes on with the same tools; 0 isn't a version
    version = zlib.crc32(path.read_bytes()) or 1
    return name, version, description, tools
