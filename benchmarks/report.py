"""Prints the tables of the README from the measurements in ``results``.

    python benchmarks/report.py

``run.py`` and ``run_shooting.py`` store them there with ``--json``, see ``docs/development.md``.
"""

import json
import pathlib
from collections.abc import Sequence

from run import geometric_mean

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
SHOOTING_NAMES = {
    "numpy": "NumPy",
    "jax": "JAX",
    "jax-llvm": "**JAX-LLVM**",
    "numba": "Numba",
    "numba (fastmath)": "Numba, `fastmath`",
    "rust": "Rust",
    "rust (mul_add)": "Rust, explicit `mul_add`",
    "numba prange": "Numba, `prange`",
    "  with fastmath": "Numba, `prange`, `fastmath`",
    "rust rayon": "Rust, rayon",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def rounded(number: float) -> str:
    """Three significant digits."""
    return f"{number:.0f}" if number >= 100 else f"{number:.3g}" if number >= 1 else f"{number:.2g}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(map(len, column)) for column in zip(header, *rows)]
    lines = [header, ["-" * widths[0], *("-" * (width - 1) + ":" for width in widths[1:])], *rows]
    return "\n".join(
        "| " + " | ".join([line[0].ljust(widths[0]), *map(str.rjust, line[1:], widths[1:])]) + " |" for line in lines
    )


def speedups(report: dict[str, dict], version: str = "jax-llvm") -> list[float]:
    return [versions["jax"]["best"] / versions[version]["best"] for versions in report.values()]


def suite_table(report: dict[str, dict], costs: dict[str, tuple[str, int]]) -> str:
    """Run times, and other measured values of both compilers with a certain number of digits."""

    def row(name: str, versions: dict, speedup: float) -> list[str]:
        times = [rounded(versions[version]["best"] * 1e3) for version in ("jax", "one thread", "jax-llvm")]
        others = [
            " → ".join(f"{versions[version][key]:.{digits}f}" for version in ("jax", "jax-llvm"))
            for key, digits in costs.values()
        ]
        return [name, *times, f"{rounded(speedup)}×", *others]

    rows = [row(*item, speedup) for item, speedup in zip(report.items(), speedups(report))]
    return table(["ms", "JAX", "one thread", "all threads", "speedup", *costs], rows)


def shooting_table(name: str, header: Sequence[str]) -> str:
    variants = list(load(name).values())
    labels = [label for label in SHOOTING_NAMES if label in variants[0]]
    rows = [[SHOOTING_NAMES[label], *(rounded(v[label]["best"] * 1e3) for v in variants)] for label in labels]
    return table(["ms", *header], rows)


def tables() -> list[str]:
    suites = {name: load(name) for name in ("packages", "scientific", "loops", "small")}
    summary = [
        [description, str(len(suites[name])), *(f"{geometric_mean(speedups(suites[name], v)):.1f}×" for v in versions)]
        for name, description in (
            ("packages", "Popular packages"),
            ("scientific", "Scientific programs"),
            ("loops", "Kinds of loops and large operations"),
            ("small", "Short programs"),
        )
        for versions in [("one thread", "jax-llvm")]
    ]
    return [
        table(["Speedup compared to JAX (geometric mean)", "programs", "one thread", "all threads"], summary),
        suite_table(suites["packages"], {"first call, s": ("first_call", 1), "peak memory, MB": ("peak_memory", 0)}),
        suite_table(suites["scientific"], {"busy cores": ("busy_cores", 1)}),
        shooting_table("shooting_one_core", ["sequential (8)", "batched (256)"]),
        shooting_table("shooting_all_cores", ["`lax.map` (1024)", "`vmap` (1024)"]),
    ]


if __name__ == "__main__":
    print("\n\n".join(tables()))
