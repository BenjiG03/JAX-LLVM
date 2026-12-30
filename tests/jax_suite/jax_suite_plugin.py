"""A plugin of pytest that counts programs left to XLA, marks tests that cannot succeed, and limits the memory."""

import logging
import tomllib
from collections import Counter
from pathlib import Path

import jax
import pytest

SUITE = tomllib.loads(Path(__file__).with_name("suite.toml").read_text())
# JAX keeps all programs that the tests compile. They would need more than 16 GB in the end, with XLA as well.
TESTS_UNTIL_CACHES_ARE_CLEARED = 250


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
finished_tests = pytest.StashKey[int]()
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


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    finished = item.config.stash.get(finished_tests, 0) + 1
    item.config.stash[finished_tests] = finished
    if finished % TESTS_UNTIL_CACHES_ARE_CLEARED == 0:
        jax.clear_caches()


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
