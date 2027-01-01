"""Options of JAX-LLVM, which are environment variables like those of JAX."""

from __future__ import annotations

import difflib
import os
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import BeforeValidator, ByteSize, Field, NonNegativeFloat, NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from .constants import constant, size_constant
from .plugin import SWITCH
from .processor import available_threads
from .profiles import Profile

PREFIX = f"{SWITCH}_"

# These constants are options as well, since their best values depend on the computer more than those of others.
TILE_SIZE = size_constant(
    "tiles.tile_size",
    64 << 10,
    (4 << 10, 64 << 20),
    "for the intermediate results of a tile, a small part of the L2 cache",
)
THREAD_START_TIME = constant(
    "parallel.thread_start_time",
    1.0,
    (0.05, 500),
    "microseconds until other threads begin to work on a loop",
    minimum=0,
)
ACTIVE_WAITING_TIME = constant(
    "runtime.active_waiting_time",
    5000.0,
    (10, 1_000_000),
    "microseconds until idle threads sleep",
    minimum=0,
    also_affects="other programs on the computer",
)
OPTIONS = {
    TILE_SIZE.name: "tile_size",
    THREAD_START_TIME.name: "thread_start_time",
    ACTIVE_WAITING_TIME.name: "active_waiting_time",
}  # constant -> field of ``Settings``


class Fallback(StrEnum):
    """What to do about programs that cannot be compiled, for which XLA has to be used."""

    WARN = "warn"
    LOG = "log"
    ERROR = "error"


def _read_profile(source: Any) -> Any:
    return Profile.read(Path(source).expanduser()) if isinstance(source, str) else source


class Settings(BaseSettings):
    """The value of every field is read from the variable with the same name in capital letters and the prefix.

    Some of the best values depend on the computer.  Their defaults are suitable for most processors, and
    ``python -m jax_llvm.tune`` finds out whether others are better.
    """

    model_config = SettingsConfigDict(env_prefix=PREFIX, frozen=True, arbitrary_types_allowed=True)

    enabled: bool = Field(False, validation_alias=SWITCH, description="Compile programs for CPUs with JAX-LLVM.")
    num_threads: PositiveInt = Field(
        default_factory=available_threads, description="Threads that programs may use; 1 disables parallel execution."
    )
    fast_math: bool = Field(
        False, description="Permit transformations that change rounding, infinite results and NaN, like -ffast-math."
    )
    tile_size: ByteSize = Field(
        ByteSize(TILE_SIZE.default),
        gt=0,
        description=(
            "Operations on large arrays are executed for one tile of the arrays after the other. This is the memory "
            "for the intermediate results of a tile, for example 128KiB. It should be a small part of the L2 cache of "
            "a processor core."
        ),
    )
    thread_start_time: NonNegativeFloat = Field(
        THREAD_START_TIME.default,
        description=(
            "Microseconds until other threads begin to work on a parallel loop. The larger the value, the more work a "
            "loop has to contain before several threads share it."
        ),
    )
    active_waiting_time: NonNegativeFloat = Field(
        ACTIVE_WAITING_TIME.default,
        description=(
            "Microseconds that idle threads wait actively for the next parallel loop before they sleep. The larger the "
            "value, the more energy is needed and the longer other programs may have to wait."
        ),
    )
    profile: Annotated[Profile, NoDecode, BeforeValidator(_read_profile)] = Field(
        Profile(),
        description=(
            "File with other values for the constants that decide how programs are executed, for example the durations "
            "of operations. The options above take precedence."
        ),
    )
    compile_processes: NonNegativeInt = Field(
        0,
        description=(
            "Other processes that compile large programs, so that threads of the user's program can compile several at "
            "the same time. 0 compiles all programs in the process of the user."
        ),
    )
    fallback: Fallback = Field(
        Fallback.WARN, description="Whether to warn, write to the log or fail if XLA has to compile a program."
    )
    dump_to: Path | None = Field(
        None, description="Directory for the StableHLO, LLVM IR and machine code of all programs."
    )

    @property
    def constants(self) -> dict[str, Any]:
        """All constants whose values differ from the default."""
        options = {name: getattr(self, option) for name, option in OPTIONS.items()}
        changed = {
            name: value for name, value in options.items() if value != type(self).model_fields[OPTIONS[name]].default
        }
        return {name: value for name, value in self.profile.values.items() if name not in OPTIONS} | changed

    def with_constants(self, values: Mapping[str, Any]) -> Self:
        """The same settings with these constants and the defaults of all others."""
        options = {option: type(self).model_fields[option].default for option in OPTIONS.values()}
        options |= {OPTIONS[name]: value for name, value in values.items() if name in OPTIONS}
        return self.model_copy(update={"profile": Profile(dict(values)), **options})


def read_settings() -> Settings:
    """The settings of this process; raises ``ValueError`` if a variable is invalid or misspelled."""
    known = {PREFIX + name.upper() for name, field in Settings.model_fields.items() if field.validation_alias is None}
    for variable in os.environ:
        if variable.startswith(PREFIX) and variable not in known:
            similar = difflib.get_close_matches(variable, known, n=1)
            hint = f", did you mean {similar[0]}?" if similar else f"; there are {', '.join(sorted(known))}"
            raise ValueError(f"unknown option {variable}{hint}")
    settings = Settings()
    from_profile = {
        option: settings.profile.values[name]
        for name, option in OPTIONS.items()
        if name in settings.profile.values and option not in settings.model_fields_set
    }
    return settings.model_copy(update=from_profile)
