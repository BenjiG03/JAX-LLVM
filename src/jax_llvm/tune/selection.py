"""Which constants the tuner varies, and between which values."""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from ..constants import Constant
from ..profiles import as_toml, find_constant, read_tables, suggestion


@dataclass(frozen=True)
class Range:
    """Either everything between the smallest and the largest value, or nothing but these values."""

    values: tuple
    is_interval: bool

    @classmethod
    def parse(cls, constant: Constant, source: Any) -> Range:
        """Read ``low..high``, ``value,value,...`` or a list of values; raises ``ValueError``."""
        if isinstance(source, str) and ".." in source:
            low, high = (constant.parse(text.strip()) for text in source.split("..", 1))
            if low > high:
                raise ValueError(f"{constant.name} = {source}: the first value must not be greater than the second one")
            return cls((low, high), is_interval=low < high)
        items = source.split(",") if isinstance(source, str) else source if isinstance(source, list) else [source]
        values = {constant.parse(item.strip() if isinstance(item, str) else item) for item in items}
        return cls(tuple(sorted(values)), is_interval=False)

    @classmethod
    def usual(cls, constant: Constant) -> Range:
        return cls(constant.search_range, is_interval=True)

    def as_toml(self, constant: Constant) -> str:
        if self.is_interval:
            low, high = map(constant.format, self.values)
            return f'"{low}..{high}"'
        return f"[{', '.join(as_toml(constant, value) for value in self.values)}]"

    def points(self, constant: Constant, count: int) -> list:
        """Up to ``count`` different values that are distributed over the range."""
        if not self.is_interval:
            return list(self.values)
        low, high = self.values
        return sorted({constant.between(low, high, number / (count - 1)) for number in range(count)})


class Selection(NamedTuple):
    ranges: dict[str, Range]  # of the constants that are varied
    kept: list[str]  # constants that match, but also affect something that the tuner does not measure


def select(
    constants: Mapping[str, Constant], includes: Sequence[str], excludes: Sequence[str], file: Path | None
) -> Selection:
    """The constants to vary.

    ``includes`` consist of a name, which may contain wildcards, and possibly
    ``=`` and a range.  They add constants to those of the file; the last one
    that matches a constant determines its range.  Without any of these, all
    constants are selected.  ``excludes`` always prevail.  Constants that affect
    more than the run time are only varied if their full name is given.
    """
    selected, kept = {}, set()
    if file is not None:
        for name, source in read_tables(file).items():
            try:
                selected[name] = Range.parse(find_constant(name, constants), source)
            except ValueError as error:
                raise ValueError(f"{file}: {error}") from None
    for include in includes or ([] if file is not None else ["*"]):
        pattern, separator, source = include.partition("=")
        for name in _matching(pattern.strip(), constants):
            constant = constants[name]
            if constant.also_affects and name != pattern.strip():
                kept.add(name)
                continue
            selected[name] = Range.parse(constant, source.strip()) if separator else Range.usual(constant)
    excluded = {name for pattern in excludes for name in _matching(pattern.strip(), constants)}
    ranges = {name: selected[name] for name in sorted(selected.keys() - excluded)}
    return Selection(ranges, sorted(kept - excluded - selected.keys()))


def _matching(pattern: str, constants: Mapping[str, Constant]) -> list[str]:
    names = fnmatch.filter(constants, pattern)
    if not names:
        raise ValueError(f"there is no constant {pattern}{suggestion(pattern, constants)}")
    return names
