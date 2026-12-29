"""Branches, calls and operations that only pass values through."""

from __future__ import annotations

from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Value
from ..registry import lowers
from ..tensors import BufferTensor, ComplexValue, ScalarTensor, Tensor, resolved


class BranchResults:
    """Values returned by a branch, set aside while the other branches are lowered.

    Only one branch is executed, so results of one branch must not prevent
    another branch from overwriting memory.  Their storages are pinned (nobody
    else may allocate them) without counting as references.
    """

    def __init__(self, tensors):
        self.tensors = list(tensors)
        present = [tensor for tensor in self.tensors if tensor is not None]
        storages = set().union(*(tensor.storages() for tensor in present))
        # The order in which they are released decides about their next use, so it must always be the same.
        self.storages = sorted(storages, key=lambda storage: storage.pointer.name)
        for storage in self.storages:
            storage.pin()

    def discard(self) -> None:
        for storage in self.storages:
            storage.unpin()


@lowers("stablehlo.case", "stablehlo.if")
def lower_branches(lowering, entry) -> None:
    operation, builder = entry.operation, lowering.builder
    blocks = entry.nested_blocks
    outcomes: list[BranchResults] = []

    def set_aside(tensors) -> None:
        outcomes.append(BranchResults(tensors))

    name, selector = reader.operation_name(operation), lowering.scalar(operation.operands[0])
    known_choice = 0 if len(blocks) == 1 else _known_choice(name, selector, len(blocks))
    if known_choice is not None:
        lowering.lower_block(blocks[known_choice], [], set_aside)
        lowering.bind_results(entry, outcomes[0].tensors)
        outcomes[0].discard()
        return
    fragments = [builder.new_fragment("branch") for _ in blocks]
    _emit_dispatch(builder, name, selector, fragments)

    # Values that die here can be overwritten by each of the branches.
    adopted = {
        value: lowering.tensor(value) for value in entry.nested_captures if lowering.is_exclusive(value, use_count=1)
    }
    for tensor in adopted.values():
        tensor.storage.pin()
    lowering.consume_early(list(adopted))
    for region, (block, fragment) in enumerate(zip(blocks, fragments)):
        available = [value for value in adopted if block.consumer_counts[value]]
        for value in available:
            original = adopted[value]
            tensor = BufferTensor(original.storage, original.shape, original.element_type)
            tensor.retain()
            lowering.scope.environment[value] = tensor
            lowering.scope.remaining[value] = block.consumer_counts[value]
        with builder.fragment(fragment):
            lowering.lower_region(entry, region, [], set_aside, available)
    reusable_storages = {tensor.storage for tensor in adopted.values()}
    lowering.bind_results(entry, _merge_outcomes(lowering, entry, fragments, outcomes, reusable_storages))
    for outcome in outcomes:
        outcome.discard()
    for tensor in adopted.values():
        tensor.storage.unpin()


def _known_choice(name: str, selector: Value, branch_count: int) -> int | None:
    """Number of the branch if the compiler knows it.

    Programs that have been exported for several platforms choose between them like this.
    """
    if name == "stablehlo.if":
        return {"true": 0, "false": 1}.get(selector.name)
    if not selector.name.lstrip("-").isdigit():
        return None
    number = int(selector.name)
    return number if 0 <= number < branch_count else branch_count - 1


def _emit_dispatch(builder: FunctionBuilder, name: str, selector: Value, fragments) -> None:
    labels = [fragment.first_label for fragment in fragments]
    if name == "stablehlo.if":
        builder.branch(selector, labels[0], labels[1])
    else:  # an index out of range selects the last branch
        cases = " ".join(f"{selector.type} {index}, label %{label}" for index, label in enumerate(labels[:-1]))
        builder.emit_void(f"switch {selector}, label %{labels[-1]} [ {cases} ]")


def _merge_outcomes(lowering, entry, fragments, outcomes, reusable_storages: set) -> list[Tensor | None]:
    """Join the results of all branches: phi nodes for scalars, common memory for arrays."""
    builder = lowering.builder
    destinations: dict[int, BufferTensor] = {}
    for position, value in enumerate(entry.results):
        candidates = [resolved(outcome.tensors[position]) for outcome in outcomes]
        if candidates[0] is None or candidates[0].rank == 0:
            continue
        shape, element_type = reader.tensor_type(value)
        for tensor in candidates:
            if isinstance(tensor, BufferTensor) and tensor.storage in reusable_storages and tensor.covers_storage():
                reusable_storages.discard(tensor.storage)
                destinations[position] = BufferTensor(tensor.storage, shape, element_type)
                break
        else:
            destinations[position] = lowering.allocate(shape, element_type)

    exit_label = builder.fresh("merge")
    for fragment, outcome in zip(fragments, outcomes):
        with builder.fragment(fragment):
            present = [tensor for tensor in outcome.tensors if tensor is not None]
            for tensor in present:
                tensor.retain()
            lowering.region_depth += 1
            lowering.assign([(outcome.tensors[position], buffer) for position, buffer in destinations.items()])
            lowering.region_depth -= 1
            for tensor in present:
                tensor.release()
            builder.jump(exit_label)
        builder.lines.extend(fragment.lines)
    builder.start_block(exit_label)
    labels = [fragment.current_label for fragment in fragments]
    results: list[Tensor | None] = []
    for position, tensor in enumerate(outcomes[0].tensors):
        if tensor is not None and tensor.rank == 0:
            elements = [outcome.tensors[position].value for outcome in outcomes]
            results.append(ScalarTensor(tensor.element_type, _phi(builder, elements, labels)))
        else:
            results.append(destinations.get(position))
    return results


def _phi(builder: FunctionBuilder, elements, labels):
    if isinstance(elements[0], ComplexValue):
        return ComplexValue(
            _phi(builder, [element.real for element in elements], labels),
            _phi(builder, [element.imag for element in elements], labels),
        )
    incoming = ", ".join(f"[ {element.name}, %{label} ]" for element, label in zip(elements, labels))
    return builder.emit(elements[0].type, f"phi {elements[0].type} {incoming}")


@lowers("func.call", "stablehlo.composite")
def lower_call(lowering, entry) -> None:
    name, operands = reader.called_function(entry.operation), entry.operands
    if lowering.functions.should_inline(name):
        arguments = [lowering.scope.environment[value] for value in operands]
        results = lowering.call_function(name, arguments, handed_over=operands)
    else:
        results = lowering.call_compiled_function(name, operands)
    lowering.bind_results(entry, results)
    for tensor in results:
        if tensor is not None:
            tensor.release()


@lowers("stablehlo.optimization_barrier", "sdy.sharding_constraint")
def lower_identity(lowering, entry) -> None:
    lowering.bind_results(entry, [lowering.scope.environment[value] for value in entry.operands])


@lowers("stablehlo.create_token", "stablehlo.after_all")
def lower_token(lowering, entry) -> None:
    lowering.bind_results(entry, [None])
