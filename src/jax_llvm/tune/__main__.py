"""Finds values of the constants that make programs faster on this computer.

    python -m jax_llvm.tune --output profile.toml                        with a set of small programs
    python -m jax_llvm.tune my_programs.py --output profile.toml         with your own programs
    python -m jax_llvm.tune --include 'tiles.*' --exclude 'tiles.smallest_*' --output profile.toml
    python -m jax_llvm.tune --include tiles.tile_size=16KiB..4MiB --output profile.toml
    python -m jax_llvm.tune --include 'parallel.*' --list > ranges.toml  to edit the file and use it with --ranges

Set JAX_LLVM_PROFILE=profile.toml to use the result.  The search begins with the profile that is set already.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

os.environ["JAX_LLVM"] = "1"

from .. import constants, processor, profiles
from ..interception import install
from ..plugin import SWITCH
from ..program import package_version
from ..settings import OPTIONS, PREFIX, read_settings
from .programs import load_programs
from .search import Tuner
from .selection import Range, select


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m jax_llvm.tune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "programs", nargs="?", type=Path, metavar="PROGRAMS.py",
        help="file whose function programs() returns a dictionary {name: (function, *arguments)}",
    )  # fmt: skip
    parser.add_argument(
        "--include", action="append", default=[], metavar="NAME[=RANGE]",
        help="constant to vary; * stands for any characters. RANGE is low..high or value,value,... in the unit of the "
        "constant, and otherwise its usual range. Can be repeated. By default, all constants are varied that affect "
        "nothing but the run time; the others are only varied if their full names are given",
    )  # fmt: skip
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="NAME", help="constant that keeps its value; can be repeated"
    )
    parser.add_argument("--ranges", type=Path, metavar="FILE", help="TOML file with the constants to vary, see --list")
    parser.add_argument("--list", action="store_true", help="print the selected constants and their ranges, then exit")
    parser.add_argument("--minutes", type=float, default=15.0, help="time for the search (default: %(default)g)")
    parser.add_argument("--output", type=Path, metavar="FILE", help="where to store the profile")
    options = parser.parse_args(arguments)

    known = constants.all_constants()
    try:
        selected, kept = select(known, options.include, options.exclude, options.ranges)
    except ValueError as error:
        parser.error(str(error))
    if options.list:
        varied = [(known[name], found.as_toml(known[name])) for name, found in selected.items()]
        others = [(known[name], Range.usual(known[name]).as_toml(known[name])) for name in kept]
        print(profiles.format_tables(varied, others))
        return
    if options.output is None:
        parser.error("--output is missing")
    if not options.output.absolute().parent.is_dir():
        parser.error(f"the directory of {options.output} does not exist")
    if options.minutes <= 0:
        parser.error("--minutes must be greater than 0")
    selected = _without_options_of_environment(selected)
    if kept:
        print(f"These also affect something that is not measured, so they are only varied by name: {', '.join(kept)}")
    if not selected:
        parser.error("no constant is selected")
    _tune(parser, options, selected)


def _without_options_of_environment(selected: dict[str, Range]) -> dict[str, Range]:
    """Variables take precedence over profiles, so a new value would have no effect."""
    for name, option in OPTIONS.items():
        variable = PREFIX + option.upper()
        if name in selected and variable in os.environ:
            print(f"{name} keeps its value, because {variable} is set")
            selected = {other: found for other, found in selected.items() if other != name}
    return selected


def _tune(parser: argparse.ArgumentParser, options: argparse.Namespace, selected: dict[str, Range]) -> None:
    try:
        read_settings()
    except ValueError as error:
        sys.exit(str(error))
    interceptor = install()
    if interceptor is None:
        sys.exit(f"JAX-LLVM cannot be used; {SWITCH}_FALLBACK=error shows the reason")
    tuner = Tuner(interceptor, constants.all_constants(), 60 * options.minutes)
    try:
        for name, function, arguments in load_programs(options.programs):
            tuner.add_program(name, function, arguments)
    except ValueError as error:
        parser.error(str(error))
    if not tuner.programs:
        sys.exit("there is no program to measure")
    tuner.search(selected)
    if tuner.best == tuner.original:
        print("\nNo other values are clearly better, so there is no new profile.")
        return
    print("\nComparing the new values with the original ones ...", flush=True)
    comparison = tuner.final_comparison()
    width = max(len(program.name) for program in tuner.programs)
    for program, (_, change) in zip(tuner.programs, comparison.by_program):
        print(f"{program.name:{width}} {change:+7.1%}" if change else f"{program.name:{width}}  the same")
    result = f"{comparison.mean[1]:+.1%} run time on average (standard error {comparison.error[1]:.1%})"
    print(result)
    if not comparison.is_faster(1):
        print("\nThis is not clearly better, so there is no new profile.")
        return
    comment = (
        f"Made by python -m jax_llvm.tune on {datetime.date.today()}: {result}\n"
        f"JAX-LLVM {package_version()}, processor {processor.name()}, {interceptor.settings.num_threads} threads, "
        f"{len(tuner.programs)} programs"
    )
    profiles.Profile(tuner.best).write(options.output, comment)
    print(f"\nTo use the new profile, set {PREFIX}PROFILE={options.output}")


if __name__ == "__main__":
    main()
