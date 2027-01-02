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

or with a class, whose methods are the tools. Each agent has an object of it,
whose data it keeps from one call to the next:

    from accretix import agent, tool

    @agent
    class Rod:
        '''Answers questions about a rod that is heated step by step.'''

        def __init__(self):
            self.temperature = 20.0

        @tool
        def heat(self, energy: float) -> float:
            '''Heats the rod, and gives its new temperature.'''
            self.temperature += energy / 450
            return self.temperature

With @tool(time_limit=30), the agent waits for the tool for 30 seconds at most.
With @tool(may_run_twice=False), the tool isn't run again for the same call.

AccretiX makes a kind of agent of each such file (python/python_agents.cpp).
"""

import builtins
import dataclasses
import functools
import importlib.machinery
import importlib.util
import inspect
import math
import numbers
import pathlib
import pickle
import re
import sys
import types
import typing
import zlib

__all__ = ["agent", "tool"]

# the types of the parameters, as JSON schema calls them
_TYPES = {float: "number", int: "integer", str: "string"}

# The most bytes that the data of an agent may have. They are sent and saved with
# its conversation after each step.
_MAX_DATA = 64 * 1024

_SECTION = re.compile(r"(Args|Returns|Raises|Examples):\s*$")


def tool(function=None, *, time_limit=None, may_run_twice=True):
    """Makes a function, or a method of a class with @agent, a tool of the agent
    of its file.

    time_limit: the seconds that the agent waits for the tool, at most a day.
    After that the model reads an error. The function isn't ended: it runs on,
    and its result is dropped.

    may_run_twice: False for a tool that changes something that a second run
    would spoil. If its agent is lost during a call, the call isn't repeated: the
    model reads that nobody knows whether the tool has run."""
    if time_limit is not None and not 0 < time_limit <= 86400:
        raise ValueError(
            f"the time limit {time_limit!r} isn't between 0 and 86400 seconds"
        )
    if not isinstance(may_run_twice, bool):
        raise TypeError(f"may_run_twice is {may_run_twice!r}, not True or False")

    def make_tool(function):
        # what decorators such as functools.cache make of a function will do
        if isinstance(function, (staticmethod, classmethod)) or not (
            inspect.isfunction(inspect.unwrap(function))
        ):
            raise TypeError(
                f"@tool is for functions and methods, not {function!r}"
            )
        _describe(function)  # an error is reported where it is defined
        function._accretix_tool = True
        # in milliseconds, 0: none
        function._accretix_time_limit = math.ceil((time_limit or 0) * 1000)
        function._accretix_may_run_twice = may_run_twice
        return function

    # @tool, or @tool(...)
    return make_tool if function is None else make_tool(function)


def agent(cls):
    """Makes the methods of a class that have @tool the tools of the agent of
    its file."""
    if not inspect.isclass(cls):
        raise TypeError(f"@agent is for classes, not {cls!r}")
    cls._accretix_agent = True
    return cls


def _is_method(function):
    """Whether a function was defined in a class."""
    owner = function.__qualname__.rpartition(".")[0]
    return owner != "" and not owner.endswith("<locals>")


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
    their names, types and descriptions, without the object of a method."""
    name = function.__name__
    description, sections = _split(function.__doc__)
    if not description:
        raise TypeError(f"the tool {name} needs a docstring")

    hints = typing.get_type_hints(function)
    if hints.get("return") not in (float, int):
        raise TypeError(f"the tool {name} has to return a float or an int")

    texts = _arguments(sections.get("Args", []))
    parameters = []
    signature = list(inspect.signature(function).parameters.values())
    if _is_method(function):
        if not signature or signature[0].kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise TypeError(f"the tool {name} is a method, and needs self")
        del signature[0]
    for p in signature:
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


def _save(instance):
    """The data of an agent, as AccretiX keeps it."""
    try:
        data = pickle.dumps(instance)
        # some objects can be saved, but not read again: with those, all later
        # calls of the agent would fail
        pickle.loads(data)
    except Exception as e:
        raise TypeError(f"the agent's data can't be saved: {e}") from e
    if len(data) > _MAX_DATA:
        raise ValueError(
            f"the agent's data has {len(data)} bytes, and can't be saved with "
            f"more than {_MAX_DATA}"
        )
    return data


def _new(cls):
    """An object for a new agent: a copy, which shares nothing with the
    variables of the file."""
    return pickle.loads(_save(cls()))


def _caller(function, parameters, cls=None):
    """The function as AccretiX calls it: with the numbers and the texts, each
    in the order of the parameters that take them, and with the data of the
    agent, which is empty before its first call. Returns the result and the new
    data. If a call fails, the agent keeps the data it had. The tools of a file
    without a class have no data."""

    def call(values, texts, data):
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

        if cls is None:
            result = function(**arguments)
        else:
            instance = pickle.loads(data) if data else _new(cls)
            result = function(instance, **arguments)
        if not isinstance(result, numbers.Real) or not math.isfinite(result):
            raise TypeError(f"the result {result!r} isn't a number")
        return float(result), b"" if cls is None else _save(instance)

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


def _find_agent(path, module):
    """The class with @agent of a file, or None. It can derive from another one,
    of this file or of another module."""
    classes = {
        c
        for c in vars(module).values()
        # not a class that only derives from one with @agent
        if inspect.isclass(c) and "_accretix_agent" in vars(c)
    }
    classes -= {base for c in classes for base in c.__mro__[1:]}
    if len(classes) > 1:
        raise ValueError(f"{path}: more than one class with @agent")
    return next(iter(classes), None)


def _is_tool(member):
    """Whether @tool was used on a member of a class, also below staticmethod,
    classmethod or property, which can't be tools."""
    return any(
        getattr(m, "_accretix_tool", False)
        for m in (
            member,
            getattr(member, "__wrapped__", None),
            getattr(member, "fget", None),
        )
    )


def _check_other_classes(path, module, cls):
    """A class with tools that isn't used is a mistake: @agent is missing."""
    for c in vars(module).values():
        if (
            inspect.isclass(c)
            and c.__module__ == module.__name__
            and not (cls and issubclass(cls, c))
            and any(map(_is_tool, vars(c).values()))
        ):
            raise ValueError(
                f"{path}: {c.__name__} has methods with @tool, but isn't the "
                "class with @agent"
            )


def _description_of(cls):
    """The docstring of a class, but not the one that dataclass makes."""
    text = cls.__doc__ or ""
    made = dataclasses.is_dataclass(cls) and text.startswith(cls.__name__ + "(")
    return "" if made else _split(text)[0]


def _find_tools(path, module, cls):
    """The functions with @tool of a file, or the methods with @tool of its
    class, also those of its base classes."""
    _check_other_classes(path, module, cls)
    functions = [
        f
        for f in vars(module).values()
        if getattr(f, "_accretix_tool", False) and not _is_method(f)
    ]
    if cls is None:
        if not functions:
            raise ValueError(
                f"{path}: there is no function with @tool, and no class with "
                "@agent"
            )
        return functions

    if functions:
        raise ValueError(
            f"{path}: with a class with @agent, the tools have to be its "
            f"methods, but {functions[0].__name__} is a function"
        )
    members = {}
    for base in reversed(cls.__mro__):
        members.update(vars(base))
    methods = []
    for name, member in members.items():
        if _is_tool(member):
            if not inspect.isfunction(member):
                raise TypeError(f"{path}: the tool {name} has to be a method")
            methods.append(member)
    if not methods:
        raise ValueError(f"{path}: {cls.__name__} has no method with @tool")
    return methods


def _load(path):
    """Runs a file. Returns the name of its agent, its version, its
    description, and its tools: their names, descriptions, parameters, time
    limits, whether they may run twice, and the functions that call them."""
    path = pathlib.Path(path).resolve()
    name = path.stem
    if not re.fullmatch(r"[A-Za-z]\w*", name):
        raise ValueError(f"{path}: the file's name can't be that of an agent")

    if not path.is_file():
        raise FileNotFoundError(f"{path} isn't there")
    module = _run_file(path)
    cls = _find_agent(path, module)

    tools, descriptions, examples, functions = [], [], [], {}
    for function in _find_tools(path, module, cls):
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
                function._accretix_may_run_twice,
                _caller(function, parameters, cls),
            )
        )
        descriptions.append(text)
        examples += questions
    if any(t[0] == "answer" for t in tools):
        raise ValueError(f"{path}: 'answer' is the tool that ends an agent")
    if cls is not None:
        # an object that can't be made or saved is an error now, and not only
        # in the first call of an agent
        _new(cls)

    # What the agent is chosen by: the docstring of the file or of its class, or
    # those of its tools
    description = (
        _split(module.__doc__)[0]
        or (_description_of(cls) if cls else "")
        or " ".join(descriptions)
    )
    if examples:
        description += " Questions for it, for example: " + " ".join(examples)

    # an agent only goes on with the same tools; 0 isn't a version
    version = zlib.crc32(path.read_bytes()) or 1
    return name, version, description, tools
