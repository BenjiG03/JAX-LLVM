"""Numbers that the decisions of JAX-LLVM depend on, and that a profile can change.

The best way to execute a program depends on properties of the processor and on
experience: how long operations take, how much fits into the caches, from which
size on something is worthwhile.  Every such number is a ``Constant`` next to the
code that uses it::

    TILE_TIME = constant("tiles.tile_time", 60.0, (1, 10_000), "ns for each tile, no matter how large it is")
    ...
    time += TILE_TIME.value * tile_count

The first part of the name is the table in the file of the profile.  Values must be
read while a program is compiled, not when a module is imported, because they
belong to the settings of that program.  They influence the speed, but apart from
rounding never the results.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any

from pydantic import ByteSize, TypeAdapter, ValidationError

_CONSTANTS: dict[str, Constant] = {}
_NO_CHANGES: Mapping[str, Any] = {}
_values: ContextVar[Mapping[str, Any]] = ContextVar("values", default=_NO_CHANGES)
_SIZE = TypeAdapter(ByteSize)


class Constant[Number: (int, float)]:
    """A number with the values that are allowed, and a range that contains the best one for any reasonable computer."""

    def __init__(
        self, name: str, default: Number, search_range: tuple[float, float], description: str,
        minimum: float | None, maximum: float, multiple_of: int, is_power_of_two: bool, also_affects: str,
    ):  # fmt: skip
        self.name = name
        self.default: Number = default
        self.search_range = search_range
        self.description = description
        self.minimum = minimum
        self.maximum = maximum
        self.multiple_of = multiple_of
        self.is_power_of_two = is_power_of_two
        self.also_affects = also_affects

    def __repr__(self) -> str:
        return f"<{self.name} = {self.format(self.value)}>"

    @property
    def value(self) -> Number:
        """The value for the program that is being compiled."""
        return _values.get().get(self.name, self.default)

    @property
    def is_integer(self) -> bool:
        return isinstance(self.default, int)

    @property
    def is_size(self) -> bool:
        """Whether it is a number of bytes, which may have a unit."""
        return isinstance(self.default, ByteSize)

    def parse(self, value: Any) -> Number:
        """Check a value from a file or the command line, where it may be a text; raises ``ValueError``."""
        number = self._number(value)
        if self.minimum is None and number <= 0:
            raise self._error(value, "must be greater than 0")
        if self.minimum is not None and number < self.minimum:
            raise self._error(value, f"must be at least {self.format(self.minimum)}")
        if number > self.maximum:
            raise self._error(value, f"must be at most {self.format(self.maximum)}")
        if self.is_integer and number % self.multiple_of:
            raise self._error(value, f"must be a multiple of {self.multiple_of}")
        if self.is_power_of_two and number & (number - 1):
            raise self._error(value, "must be a power of two")
        return number

    def _number(self, value: Any) -> Any:
        if self.is_size:
            with contextlib.suppress(ValidationError):
                return int(_SIZE.validate_python(value))
            raise self._error(value, "must be a size such as 64KiB")
        with contextlib.suppress(TypeError, ValueError):
            number = float(value)
            if math.isfinite(number) and not isinstance(value, bool):
                if not self.is_integer:
                    return number
                if number.is_integer():
                    return int(number)
        raise self._error(value, "must be an integer" if self.is_integer else "must be a number")

    def _error(self, value: Any, reason: str) -> ValueError:
        return ValueError(f"{self.name} = {value}: it {reason}")

    def between(self, low: float, high: float, share: float) -> Number:
        """An allowed value between two others, where the ``share`` of the way from the first one is between 0 and 1.

        All steps have the same ratio, unless the range begins at zero.  Thus it may comprise many orders of magnitude.
        """
        if share in (0, 1):
            return self.parse(high if share else low)
        return self._nearest(low * (high / low) ** share if low > 0 else high * share)

    def _nearest(self, number: float) -> Any:
        if self.is_power_of_two:
            return 1 << round(math.log2(max(1, number)))
        if self.is_size and number > 8:
            unit = 1 << (int(number).bit_length() - 3)  # such as 40, 48 and 56 KiB between 32 and 64
            return round(number / unit) * unit
        if self.is_integer:
            smallest = self.multiple_of if self.minimum is None else self.minimum
            return max(smallest, round(number / self.multiple_of) * self.multiple_of)
        return float(f"{number:.3g}")

    def format(self, value: float) -> str:
        """As in a profile, but without quotation marks."""
        if self.is_size:
            for exponent, unit in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
                if value and value % (1 << exponent) == 0:
                    return f"{int(value) >> exponent}{unit}"
        return f"{value:.12g}"


def constant[Number: (int, float)](
    name: str,
    default: Number,
    search_range: tuple[float, float],
    description: str,
    *,
    minimum: float | None = None,
    maximum: float = math.inf,
    multiple_of: int = 1,
    is_power_of_two: bool = False,
    also_affects: str = "",
) -> Constant[Number]:
    """Define a constant, whose description begins with its unit.

    It has to be greater than zero, unless its range begins there or there is another ``minimum``.
    ``also_affects`` tells what matters in addition to the run time.
    """
    assert name not in _CONSTANTS, name
    if minimum is None and search_range[0] == 0:
        minimum = 0
    result = Constant(
        name, default, search_range, description, minimum, maximum, multiple_of, is_power_of_two, also_affects
    )  # fmt: skip
    _CONSTANTS[name] = result
    return result


def size_constant(
    name: str, default: int, search_range: tuple[int, int], description: str, **options: Any
) -> Constant[int]:
    """The same for a number of bytes, which users may write as ``64KiB``."""
    return constant(name, ByteSize(default), search_range, description, **options)


def all_constants() -> dict[str, Constant]:
    """Every constant by its name, in alphabetical order."""
    from . import compiler, interception  # noqa: F401  (defines the constants)

    return dict(sorted(_CONSTANTS.items()))


@contextlib.contextmanager
def use_values(values: Mapping[str, Any]) -> Iterator[None]:
    """Change constants for everything that this thread compiles within a ``with`` statement."""
    outer = _values.get()
    if isinstance(outer, ObservedValues):
        values = ObservedValues(values, outer.names_read)
    token = _values.set(values)
    try:
        yield
    finally:
        _values.reset(token)


class ObservedValues(dict):
    """Values that remember which constants have been read."""

    def __init__(self, values: Mapping[str, Any], names_read: set[str]):
        super().__init__(values)
        self.names_read = names_read

    def get(self, name: str, default: Any = None) -> Any:
        self.names_read.add(name)
        return super().get(name, default)


@contextlib.contextmanager
def observe_constants() -> Iterator[set[str]]:
    """Collect the names of all constants that this thread reads: only those can make a difference."""
    names_read: set[str] = set()
    with use_values(ObservedValues(_values.get(), names_read)):
        yield names_read


def cached_for_values[Result](function: Callable[..., Result]) -> Callable[..., Result]:
    """Like ``functools.cache``, for functions that read constants."""

    @functools.cache
    def compute(_: frozenset, *arguments: Any) -> Result:
        return function(*arguments)

    @functools.wraps(function)
    def look_up(*arguments: Any) -> Result:
        values = _values.get()
        if isinstance(values, ObservedValues):
            return function(*arguments)
        return compute(frozenset(values.items()), *arguments)

    look_up.cache_clear = compute.cache_clear  # type: ignore[attr-defined]
    return look_up
