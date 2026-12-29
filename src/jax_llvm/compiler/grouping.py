"""Finds an order of operations in which those that can be split together are neighbors.

The result consists of stages.  Each of them begins with operations that have
nothing to do with the dimensions to be split, followed by a group of others.
Everything that a group computes for operations outside of it has to be stored,
so the arrangement should lead to few and small arrays of this kind.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from . import mlir_reader as reader
from .analysis import BlockUses, OperationUses
from .registry import VIEWS

NOTHING: Mapping = MappingProxyType({})


@dataclass
class Stage:
    others: list[OperationUses] = field(default_factory=list)  # to be executed before the group
    group: list[OperationUses] = field(default_factory=list)


def divide_into_stages(
    block: BlockUses,
    entries: Sequence[OperationUses],
    related: Collection[OperationUses],
    reductions: Collection[OperationUses],
    has_effects: Callable[[OperationUses], object],
) -> list[Stage]:
    """Arrange some operations of a block; those that are ``related`` to the dimensions to be split form the groups.

    The results of ``reductions`` are only available after their group.  Operations with effects, which are never
    related to the dimensions, keep their order.
    """
    arrangement = _Arrangement(block, entries, related, reductions)
    arrangement.execute_early(has_effects)
    arrangement.postpone_members()
    arrangement.detach_views()
    return arrangement.stages()


class _Arrangement:
    """Assigns every operation to a stage, and decides whether it belongs to the group of this stage."""

    def __init__(
        self,
        block: BlockUses,
        entries: Sequence[OperationUses],
        related: Collection[OperationUses],
        reductions: Collection[OperationUses],
    ):
        self.entries, self.members, self.reductions = entries, set(related), reductions
        self.outputs = set(block.results_for_others(entries))
        self.returned = self.outputs.intersection(block.returned_values)
        self.numbers: dict[OperationUses, int] = {}  # operation -> number of its stage
        self.sources = {result: entry for entry in entries for result in entry.results}
        self.users: dict[OperationUses, list[OperationUses]] = {entry: [] for entry in entries}
        for entry in entries:
            for source in self._sources_of(entry):
                self.users[source].append(entry)
        # The last operation of the block represents everything that comes later.
        self.rest = block.operations[-1]
        for source in {self.sources[value] for value in self.outputs}:
            self.users[source].append(self.rest)

    def _sources_of(self, entry: OperationUses) -> Iterable[OperationUses]:
        """The operations that compute what another one needs."""
        return dict.fromkeys(self.sources[value] for value in entry.used_values if value in self.sources)

    def execute_early(self, has_effects: Callable[[OperationUses], object]) -> None:
        """Assign operations to the first stage in which everything that they need is available."""
        latest_effect = 0
        for entry in self.entries:
            number = 0
            for source in self._sources_of(entry):
                is_available_later = source in self.reductions or (source in self.members and entry not in self.members)
                number = max(number, self.numbers[source] + is_available_later)
            if has_effects(entry):
                number = latest_effect = max(number, latest_effect)
            self.numbers[entry] = number
        self.numbers[self.rest] = max(self.numbers.values(), default=-1) + 1

    # -- storing less --------------------------------------------------------------------

    def postpone_members(self) -> None:
        """Move members to later groups if this reduces the amount of memory that is needed until then.

        Often it is possible to compute results later on from fewer or smaller arrays.
        """
        for entry in reversed(self.entries):
            if entry in self.members and self.users[entry]:
                self._postpone_views(entry)
                self._postpone(entry)

    def _latest_stage(self, entry: OperationUses, moved: Mapping[OperationUses, int] = NOTHING) -> int:
        """The last stage in which a member can be executed; ``moved`` contains new stages of other members."""
        return min(moved.get(user, self.numbers[user]) - (user not in self.members) for user in self.users[entry])

    def _is_fixed(self, entry: OperationUses) -> bool:
        return entry in self.reductions or not self.returned.isdisjoint(entry.results)

    def _is_stored(self, value) -> bool:
        """Whether an array is needed outside of the group that computes it."""
        source = self.sources[value]
        return (
            source not in self.members
            or value in self.outputs
            or any(self._are_apart(source, user) and value in user.used_values for user in self.users[source])
        )

    def _are_apart(self, member: OperationUses, other: OperationUses) -> bool:
        """Whether another operation does not belong to the group of a member."""
        return other not in self.members or self.numbers[other] != self.numbers[member]

    def _postpone(self, entry: OperationUses) -> None:
        target = self._latest_stage(entry)
        if self._is_fixed(entry) or target <= self.numbers[entry]:
            return
        for moved in (self._with_exclusive_sources(entry, target), {entry: target}):
            results = {result for other in moved for result in other.results}
            needed = {value for other in moved for value in other.used_values if value in self.sources} - results
            additional_bytes = sum(reader.byte_size(value) for value in needed if not self._is_stored(value))
            if additional_bytes < sum(reader.byte_size(result) for result in results if self._is_stored(result)):
                self.numbers.update(moved)
                return

    def _with_exclusive_sources(self, entry: OperationUses, target: int) -> dict[OperationUses, int]:
        """A member and those whose results nobody needs before the ``target`` stage, which is assigned to all."""
        moved, pending = {entry: target}, [entry]
        while pending:
            for source in self._sources_of(pending.pop()):
                is_movable = source in self.members and source not in moved and not self._is_fixed(source)
                if is_movable and self._latest_stage(source, moved) >= target:
                    moved[source] = target
                    pending.append(source)
        return moved

    def _postpone_views(self, entry: OperationUses) -> None:
        """Store an array instead of views that are needed later on, unless it is larger than all of them together."""
        views, pending = [], [entry]
        while pending:
            for user in self.users[pending.pop()]:
                if is_view(user) and not self._are_apart(entry, user) and user not in views:
                    views.append(user)
                    pending.append(user)
        moved: dict[OperationUses, int] = {}
        saved_bytes = 0
        for view in reversed(views):  # those that depend on other views come first
            if self.users[view] and not self._is_fixed(view):
                number = min(moved.get(user, self.numbers[user]) for user in self.users[view])
                if number > self.numbers[view]:
                    saved_bytes += sum(reader.byte_size(result) for result in view.results if self._is_stored(result))
                    moved[view] = number
        if saved_bytes > sum(reader.byte_size(result) for result in entry.results if not self._is_stored(result)):
            self.numbers.update(moved)
            for view in moved:
                self._detach_if_shared(view)

    def detach_views(self) -> None:
        """Remove views of arrays that are available before a group from it if others need them as well.

        In this case nobody has to store them.
        """
        for entry in reversed(self.entries):
            if entry in self.members and is_view(entry) and self._is_available_before(entry):
                self._detach_if_shared(entry)

    def _detach_if_shared(self, view: OperationUses) -> None:
        if any(self._are_apart(view, user) for user in self.users[view]):
            self.members.discard(view)

    def _is_available_before(self, view: OperationUses) -> bool:
        """Whether a view does not depend on the results of its group, except for other views."""
        return all(
            self._are_apart(view, source) or (is_view(source) and self._is_available_before(source))
            for source in self._sources_of(view)
        )

    # -- the result -----------------------------------------------------------------------

    def stages(self) -> list[Stage]:
        stages = [Stage() for _ in range(max(self.numbers.values(), default=-1) + 1)]
        for entry in self.entries:
            stage = stages[self.numbers[entry]]
            (stage.group if entry in self.members else stage.others).append(entry)
        return stages


def is_view(entry: OperationUses) -> bool:
    return entry.name in VIEWS
