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

With @tool(time_limit=30), the agent waits for the tool for 30 seconds at most.

AccretiX makes a kind of agent of each such file (python/python_agents.cpp).
"""

import builtins
import functools
import importlib.machinery
import importlib.util
import inspect
import math
import numbers
import pathlib
import re
import sys
import types
import typing
import zlib

__all__ = ["tool"]

# the types of the parameters, as JSON schema calls them
_TYPES = {float: "number", int: "integer", str: "string"}

_SECTION = re.compile(r"(Args|Returns|Raises|Examples):\s*$")


def tool(function=None, *, time_limit=None):
    """Makes a function a tool of the agent of its file.

    time_limit: the seconds that the agent waits for the tool, at most a day.
    After that the model reads an error. The function isn't ended: it runs on,
    and its result is dropped."""
    if time_limit is not None and not 0 < time_limit <= 86400:
        raise ValueError(
            f"the time limit {time_limit!r} isn't between 0 and 86400 seconds"
        )

    def make_tool(function):
        _describe(function)  # an error is reported where it is defined
        function._accretix_tool = True
        # in milliseconds, 0: none
        function._accretix_time_limit = math.ceil((time_limit or 0) * 1000)
        return function

    # @tool, or @tool(...)
    return make_tool if function is None else make_tool(function)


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


# The files don't share their modules: each file has a package of its own, named
# _PACKAGE.<name of the file>, and gets the modules of its directory as parts of
# that package. For the code in it, _importer takes the place of __import__, so
# that "import helper" finds the module in the file's directory first.
_PACKAGE = "accretix_files"

# package: the builtins of its modules
_builtins = {}


def _importer(package, directory):
    @functools.cache
    def is_own(name):
        spec = importlib.machinery.PathFinder.find_spec(name, [directory])
        if spec is None or name == "accretix":
            return False
        # a directory without __init__.py only counts if nothing else has the
        # name, as everywhere in Python
        return spec.origin is not None or importlib.util.find_spec(name) is None

    def import_(name, globals=None, locals=None, fromlist=(), level=0):
        first = name.partition(".")[0]
        if level != 0 or not is_own(first):
            return builtins.__import__(name, globals, locals, fromlist, level)
        module = importlib.import_module(f"{package}.{name}")
        if fromlist:
            # also imports the names that are modules
            return builtins.__import__(module.__name__, fromlist=fromlist)
        return sys.modules[f"{package}.{first}"]

    return import_


class _Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        package = ".".join(module.__name__.split(".")[:2])
        module.__builtins__ = _builtins[package]
        super().exec_module(module)


class _Finder:
    """Finds the modules in the packages of the files."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if not name.startswith(_PACKAGE + "."):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec and isinstance(
            spec.loader, importlib.machinery.SourceFileLoader
        ):
            spec.loader = _Loader(spec.loader.name, spec.loader.path)
        return spec


def _make_package(name, directory=None):
    package = types.ModuleType(name)
    package.__path__ = [directory] if directory else []
    sys.modules[name] = package


sys.meta_path.insert(0, _Finder)
_make_package(_PACKAGE)


def _run_file(path):
    """Runs a file in a package of its own. Returns its module."""
    package = f"{_PACKAGE}.{path.stem}"
    if package in _builtins:
        # it couldn't be used before, or it is another file with this name
        for name in [n for n in sys.modules if n.startswith(package + ".")]:
            del sys.modules[name]

    directory = str(path.parent)
    _make_package(package, directory)
    _builtins[package] = {
        **vars(builtins),
        "__import__": _importer(package, directory),
    }
    name = f"{package}.{path.stem}"
    spec = importlib.util.spec_from_file_location(
        name, path, loader=_Loader(name, str(path))
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load(path):
    """Runs a file. Returns the name of its agent, its version, its
    description, and its tools: their names, descriptions, parameters, time
    limits and the functions that call them."""
    path = pathlib.Path(path).resolve()
    name = path.stem
    if not re.fullmatch(r"[A-Za-z]\w*", name):
        raise ValueError(f"{path}: the file's name can't be that of an agent")

    if not path.is_file():
        raise FileNotFoundError(f"{path} isn't there")
    module = _run_file(path)

    tools, descriptions, examples, functions = [], [], [], {}
    for function in vars(module).values():
        if getattr(function, "_accretix_tool", False):
            tool_name, text, questions, parameters = _describe(function)
            # the same function can have several names in a file
            if functions.setdefault(tool_name, function) is not function:
                raise ValueError(f"{path}: two tools have the name {tool_name}")
            if any(t[0] == tool_name for t in tools):
                continue
            tools.append(
                (
                    tool_name,
                    text,
                    parameters,
                    function._accretix_time_limit,
                    _caller(function, parameters),
                )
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
