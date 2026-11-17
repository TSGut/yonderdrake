"""Tests that the API reference and the docstrings cover the public names."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path
from typing import Any

import pytest

import yonderdrake
import yonderdrake.applications

REFERENCE = Path(__file__).parents[2] / "docs" / "source" / "api-reference.rst"

_DIRECTIVE = re.compile(
    r"^\.\. auto(?:class|function):: (?P<path>[\w.]+)(?P<call>\(\))?$"
)
_OPTION = re.compile(r"^   :(?P<name>[\w-]+):(?P<value>.*)$")


def _reference_entries() -> dict[str, dict[str, Any]]:
    """Return every autodoc entry of the reference with its options."""
    entries: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    option = None
    for line in REFERENCE.read_text(encoding="utf-8").splitlines():
        directive = _DIRECTIVE.match(line)
        if directive:
            current = {"constructor": directive["call"] is None}
            entries[directive["path"]] = current
            option = None
            continue
        if current is None:
            continue
        match = _OPTION.match(line)
        if match:
            option = match["name"]
            current[option] = match["value"].strip()
        elif option is not None and line.startswith("      "):
            current[option] += " " + line.strip()
        elif line.strip():
            current = None
    return entries


ENTRIES = _reference_entries()

PUBLIC_NAMES = [
    f"{module.__name__}.{name}"
    for module in (yonderdrake, yonderdrake.applications)
    for name in module.__all__
    if name != "__version__"
]


def _load(path: str) -> Any:
    """Import a documented object; return ``None`` when it needs Firedrake."""
    module_name, _, attribute = path.rpartition(".")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != "firedrake":
            raise
        return None
    return getattr(module, attribute)


def _member_names(cls: type, options: dict[str, Any]) -> list[str]:
    """Return the members that autodoc lists for one ``autoclass`` entry."""
    if "members" not in options:
        return []
    if options["members"]:
        return [name.strip() for name in options["members"].split(",")]
    owners = cls.__mro__[:-1] if "inherited-members" in options else (cls,)
    names: list[str] = []
    for owner in owners:
        for name in vars(owner):
            if name.startswith("_") or name in names:
                continue
            if inspect.getdoc(getattr(cls, name)):
                names.append(name)
    return names


def _documented_callables() -> list[Any]:
    """Return one test case for every callable that the reference documents."""
    cases = []
    for path, options in ENTRIES.items():
        target = _load(path)
        if target is None:
            cases.append(
                pytest.param(
                    None,
                    id=path,
                    marks=pytest.mark.skip(reason="needs Firedrake"),
                )
            )
            continue
        is_class = inspect.isclass(target)
        if not is_class or (
            options["constructor"] and not issubclass(target, BaseException)
        ):
            cases.append(pytest.param(target, id=path))
        if not is_class:
            continue
        for name in _member_names(target, options):
            static = inspect.getattr_static(target, name)
            if isinstance(static, (classmethod, staticmethod)) or inspect.isfunction(
                static
            ):
                cases.append(pytest.param(getattr(target, name), id=f"{path}.{name}"))
    return cases


def _signature_parameters(target: Any) -> list[inspect.Parameter]:
    parameters = list(inspect.signature(target).parameters.values())
    if inspect.isfunction(target) and parameters and parameters[0].name == "self":
        # An instance method read from its class keeps ``self``.
        parameters = parameters[1:]
    return parameters


def _parameters_section(target: Any) -> list[tuple[str, str]] | None:
    """Return the names and type lines of the numpydoc Parameters section."""
    text = target.__doc__ if inspect.isclass(target) else inspect.getdoc(target)
    lines = inspect.cleandoc(text or "").splitlines()

    def underlined(index: int) -> bool:
        following = lines[index + 1] if index + 1 < len(lines) else ""
        return bool(lines[index]) and bool(following) and set(following) == {"-"}

    start = next(
        (
            index
            for index, line in enumerate(lines)
            if line == "Parameters" and underlined(index)
        ),
        None,
    )
    if start is None:
        return None
    entries: list[tuple[str, str]] = []
    for index in range(start + 2, len(lines)):
        line = lines[index]
        if underlined(index):
            break
        if line and not line[0].isspace():
            names, _, kind = line.partition(" : ")
            entries.extend((name.strip(), kind.strip()) for name in names.split(","))
    return entries


def _starred(parameter: inspect.Parameter) -> str:
    if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
        return "*" + parameter.name
    if parameter.kind is inspect.Parameter.VAR_KEYWORD:
        return "**" + parameter.name
    return parameter.name


def _default_problem(parameter: inspect.Parameter, kind: str) -> str | None:
    """Compare the default in a type line with the default of the signature."""
    stated = re.search(r"\bdefault (.+)$", kind)
    optional = kind.endswith("optional")
    if parameter.default is inspect.Parameter.empty:
        if stated or optional:
            return "the docstring states a default that the signature lacks"
        return None
    if stated is None:
        if optional:
            return None
        return "the docstring states neither 'optional' nor a default"
    text = stated[1].strip("`")
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return f"the stated default {text!r} is not a Python literal"
    if value != parameter.default or type(value) is not type(parameter.default):
        return (
            f"the docstring states the default {value!r}, "
            f"the signature has {parameter.default!r}"
        )
    return None


@pytest.mark.unit
@pytest.mark.parametrize("path", PUBLIC_NAMES)
def test_reference_has_an_entry_for_every_public_name(path: str) -> None:
    assert path in ENTRIES, f"{REFERENCE.name} has no autodoc entry for {path}"


@pytest.mark.unit
@pytest.mark.parametrize("path", PUBLIC_NAMES)
def test_every_public_name_has_a_docstring(path: str) -> None:
    assert inspect.cleandoc(_load(path).__doc__ or "")


@pytest.mark.unit
@pytest.mark.parametrize("target", _documented_callables())
def test_documented_parameters_match_the_signature(target: Any) -> None:
    parameters = _signature_parameters(target)
    section = _parameters_section(target)
    if not parameters:
        assert section is None, "a Parameters section without parameters"
        return
    assert section is not None, "the docstring has no Parameters section"
    documented = [name for name, _ in section]
    assert documented == [_starred(parameter) for parameter in parameters]
    problems = {
        parameter.name: problem
        for parameter, (_, kind) in zip(parameters, section, strict=True)
        if (problem := _default_problem(parameter, kind)) is not None
    }
    assert not problems
