"""A plugin of pytest that counts programs left to XLA, and marks tests that cannot succeed."""

import logging
import tomllib
from collections import Counter
from pathlib import Path

import pytest

SUITE = tomllib.loads(Path(__file__).with_name("suite.toml").read_text())


class ProgramCounter(logging.Handler):
    """Observes the messages of JAX-LLVM."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.compiled = 0
        self.reasons: Counter[str] = Counter()  # why programs have been left to XLA

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message.startswith("JAX-LLVM compiled"):
            self.compiled += 1
        elif message.startswith("JAX-LLVM leaves"):
            self.reasons[message.partition(" to XLA: ")[2].splitlines()[0][:200]] += 1


programs = ProgramCounter()
logger = logging.getLogger("jax_llvm")
logger.setLevel(logging.DEBUG)
logger.addHandler(programs)
logger.propagate = False


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        name = item.nodeid.removeprefix("tests/")
        for reason, tests in SUITE["expected_failures"].items():
            if any(name.startswith(test) for test in tests):
                item.add_marker(pytest.mark.xfail(reason=reason, strict=False))


def pytest_sessionfinish(session: pytest.Session) -> None:
    if hasattr(session.config, "workeroutput"):
        session.config.workeroutput["programs"] = programs.compiled, dict(programs.reasons)


def pytest_testnodedown(node) -> None:
    compiled, reasons = getattr(node, "workeroutput", {}).get("programs", (0, {}))
    programs.compiled += compiled
    programs.reasons.update(reasons)


def pytest_terminal_summary(terminalreporter) -> None:
    terminalreporter.section("JAX-LLVM")
    terminalreporter.line(f"{programs.compiled} programs compiled, {programs.reasons.total()} left to XLA")
    for reason, count in programs.reasons.most_common():
        terminalreporter.line(f"{count:6} {reason}")
