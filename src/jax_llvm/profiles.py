"""Files with other values for the constants of JAX-LLVM, which suit a computer or a program better.

A profile is a TOML file with one table for each part of JAX-LLVM.  It contains
only the constants whose values differ from the default::

    [tiles]
    tile_size = "128KiB"
"""

from __future__ import annotations

import difflib
import tomllib
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import Constant, all_constants


@dataclass(frozen=True)
class Profile:
    """Values of constants by their names."""

    values: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path) -> Profile:
        """Raises ``ValueError`` if the file is missing or contains anything that is not allowed."""
        constants, values = all_constants(), {}
        for name, value in read_tables(path).items():
            try:
                values[name] = find_constant(name, constants).parse(value)
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from None
        return cls(values)

    def write(self, path: Path, comment: str) -> None:
        constants = all_constants()
        entries = [
            (constants[name], as_toml(constants[name], value))
            for name, value in self.values.items()
            if value != constants[name].default
        ]
        lines = [f"# {line}".rstrip() for line in comment.splitlines()]
        path.write_text("\n".join([*lines, "", format_tables(entries)]), encoding="utf-8")


def read_tables(path: Path) -> dict[str, Any]:
    """The entries of a TOML file by their names, which begin with the name of the table."""
    try:
        tables = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"{path} cannot be read: {error.strerror}") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{path} is not a valid TOML file: {error}") from None
    entries: dict[str, Any] = {}
    for table, content in tables.items():
        if not isinstance(content, dict):
            raise ValueError(f"{path}: {table} does not belong to a table such as [tiles]")
        entries |= {f"{table}.{name}": value for name, value in content.items()}
    return entries


def find_constant(name: str, constants: Mapping[str, Constant]) -> Constant:
    if name not in constants:
        raise ValueError(f"there is no constant {name}{suggestion(name, constants)}")
    return constants[name]


def suggestion(name: str, names: Collection[str]) -> str:
    similar = difflib.get_close_matches(name, names, n=1)
    hint = f", did you mean {similar[0]}?" if similar else ""
    return f"{hint} (names may change between versions of JAX-LLVM; python -m jax_llvm.tune --list shows all of them)"


def as_toml(constant: Constant, value: float) -> str:
    text = constant.format(value)
    return text if text[-1].isdigit() else f'"{text}"'


def format_tables(entries: Iterable[tuple[Constant, str]], inactive: Iterable[tuple[Constant, str]] = ()) -> str:
    """Tables with a line for each constant, which ends with an explanation.

    Lines of the ``inactive`` entries are comments, so that they have no effect.
    """
    tables: dict[str, list[tuple[str, str]]] = {}
    lines_of = [(constant, text, "") for constant, text in entries] + [(*entry, "# ") for entry in inactive]
    for constant, text, prefix in sorted(lines_of, key=lambda entry: entry[0].name):
        table, _, name = constant.name.partition(".")
        explanation = f"{constant.description}; default {constant.format(constant.default)}"
        if constant.also_affects:
            explanation += f"; also affects {constant.also_affects}"
        tables.setdefault(table, []).append((f"{prefix}{name} = {text}", explanation))
    blocks = []
    for table, lines in sorted(tables.items()):
        width = max(len(assignment) for assignment, _ in lines)
        blocks.append("\n".join([f"[{table}]", *(f"{text:{width}}  # {comment}" for text, comment in lines)]))
    return "\n\n".join(blocks) + "\n"
