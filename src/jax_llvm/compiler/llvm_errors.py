"""Avoids errors of LLVM 22, all of which only concern processors with AVX-512.

They are in parts of LLVM that cannot be switched off.
"""

import re
from collections.abc import Iterable

from ..processor import has_avx512

# An instruction that stores some of the integers in a SIMD register, if a constant selects them
_STORE_OF_INTEGERS = re.compile(
    r"^  (?:tail )?call void @llvm\.masked\.store\.\w+\.p0\((<\d+ x (i8|i16|i32)>) (%[\w.]+), "
    r"ptr [^%@]*align (\d+) ([%@][\w.]+), <\d+ x i1> <([^>]*)>\)(?: #\d+)?(.*)$",
    re.MULTILINE,
)
_NAME = re.compile(r"%[\w.]+")
_DIVISION = re.compile(r"  %[\w.]+ = [su](?:div|rem) i\d+ \S+ %")
_LEFT_OVER_ITERATIONS = 16  # Loops with fewer iterations use incomplete registers.
_FUNCTION = re.compile(r"^define .*?^}$", re.MULTILINE | re.DOTALL)
# Conditions that are the highest bits of integers, perhaps after a shift, and what follows from the conditions
_SIGNS = re.compile(
    r"^  (%[\w.]+) = (?:icmp slt <(\d+) x (i8|i32|i64)> (%[\w.]+), zeroinitializer"
    r"|trunc (?:nuw |nsw )*<(\d+) x (i8|i32|i64)> (%[\w.]+) to <\d+ x i1>)$",
    re.MULTILINE,
)
_FROZEN = re.compile(r"^  (%[\w.]+) = freeze <\d+ x i1> (%[\w.]+)$", re.MULTILINE)
_SCALAR = re.compile(
    r"^  (%[\w.]+) = (?:extractelement <\d+ x i1> (%[\w.]+), i\d+ (\d+)|bitcast <\d+ x i1> (%[\w.]+) to i(\d+))$",
    re.MULTILINE,
)
# Instructions that copy the highest bits of all elements into an integer, and the type of their operand
_COPY_SIGNS = {
    (128, "i8"): ("llvm.x86.sse2.pmovmskb.128", "<16 x i8>"),
    (256, "i8"): ("llvm.x86.avx2.pmovmskb", "<32 x i8>"),
    (128, "i32"): ("llvm.x86.sse.movmsk.ps", "<4 x float>"),
    (256, "i32"): ("llvm.x86.avx.movmsk.ps.256", "<8 x float>"),
    (128, "i64"): ("llvm.x86.sse2.movmsk.pd", "<2 x double>"),
    (256, "i64"): ("llvm.x86.avx.movmsk.pd.256", "<4 x double>"),
}


def stops_vectorizer(trip_count: int, body: Iterable[str]) -> bool:
    """Whether LLVM may stop the process while it vectorizes a loop.

    If the iterations do not fill the SIMD registers, LLVM divides integers one by one.  It has two estimates of the
    time for this, and requires that they prefer the same size of registers.  But they differ if a quotient is divided
    again.
    """
    fills_registers = trip_count & (trip_count - 1) == 0
    if trip_count >= _LEFT_OVER_ITERATIONS or fills_registers or not has_avx512():
        return False
    quotients: set[str] = set()  # and what depends on them
    for line in body:
        result, *operands = _NAME.findall(line) or [""]
        is_division = _DIVISION.match(line) is not None
        depends_on_quotient = not quotients.isdisjoint(operands)
        if is_division and depends_on_quotient:
            return True
        if is_division or depends_on_quotient:
            quotients.add(result)
    return False


def without_errors_for_avx512(module: str) -> str:
    """The same module in the form of LLVM IR, without the instructions for which LLVM generates wrong code."""
    declarations: dict[str, str] = {}
    module = _STORE_OF_INTEGERS.sub(_store_of_single_integer, module)
    module = _FUNCTION.sub(lambda function: _with_copied_signs(function[0], declarations), module)
    return "\n".join([module, *(text for name, text in declarations.items() if f"declare i32 @{name}(" not in module)])


def _store_of_single_integer(call: re.Match) -> str:
    """Do not select a single integer of a SIMD register while storing it.

    LLVM combines this with a preceding conversion from longer integers, but then stores as many bytes as the longer
    integer has.
    """
    vector_type, element_type, vector, alignment, pointer, mask, metadata = call.groups()
    selected = [index for index, element in enumerate(mask.split(", ")) if element == "i1 true"]
    if len(selected) != 1:
        return call[0]
    name, size = f"%single{call.start()}", int(element_type[1:]) // 8
    return (
        f"  {name}.value = extractelement {vector_type} {vector}, i64 {selected[0]}\n"
        f"  {name}.pointer = getelementptr inbounds i8, ptr {pointer}, i64 {selected[0] * size}\n"
        f"  store {element_type} {name}.value, ptr {name}.pointer, align {min(int(alignment), size)}{metadata}"
    )


def _with_copied_signs(function: str, declarations: dict[str, str]) -> str:
    """Use the instructions that copy signs into an integer.

    Otherwise LLVM copies the signs into a mask first.  After it has chosen the registers, it replaces both
    instructions by one of these, which can only read half of the registers, and thus may read a wrong one.
    """
    if "x i1>" not in function:
        return function
    frozen = {match[1]: match[2] for match in _FROZEN.finditer(function)}
    signs = {match[1] for match in _SIGNS.finditer(function) if _register_bits(match) <= 256}
    used = set()

    def scalar(match: re.Match) -> str:
        result, vector, index, whole_vector, bits = match.groups()
        condition = vector or whole_vector
        condition = frozen.get(condition, condition)
        if condition not in signs:
            return match[0]
        used.add(condition)
        signs_of_all = _named("signs", condition)
        if whole_vector:
            return f"  {result} = {'bitcast' if bits == '32' else 'trunc'} i32 {signs_of_all} to i{bits}"
        shifted = _named("shifted", result)
        return f"  {shifted} = lshr i32 {signs_of_all}, {index}\n  {result} = trunc i32 {shifted} to i1"

    def copy_signs(match: re.Match) -> str:
        condition = match[1]
        if condition not in used:
            return match[0]
        length, element_type, vector = match.groups()[1:4] if match[2] else match.groups()[4:7]
        bits, register_bits = int(element_type[1:]), _register_bits(match)
        lines = [match[0]]
        if not match[2]:  # The lowest bits become the highest ones.
            shift = f"shl <{length} x {element_type}> {vector}, splat ({element_type} {bits - 1})"
            vector = _named("highest", condition)
            lines.append(f"  {vector} = {shift}")
        elements = register_bits // bits
        if elements != int(length):
            indices = ", ".join(f"i32 {index}" if index < int(length) else "i32 poison" for index in range(elements))
            type_ = f"<{length} x {element_type}>"
            shuffle = f"shufflevector {type_} {vector}, {type_} poison, <{elements} x i32> <{indices}>"
            vector = _named("register", condition)
            lines.append(f"  {vector} = {shuffle}")
        name, operand_type = _COPY_SIGNS[register_bits, element_type]
        declarations[name] = f"declare i32 @{name}({operand_type})"
        operand = _named("operand", condition)
        lines += [
            f"  {operand} = bitcast <{elements} x {element_type}> {vector} to {operand_type}",
            f"  {_named('signs', condition)} = call i32 @{name}({operand_type} {operand})",
        ]
        return "\n".join(lines)

    function = _SCALAR.sub(scalar, function)
    return _SIGNS.sub(copy_signs, function) if used else function


def _named(purpose: str, value: str) -> str:
    """The name of a new value that belongs to another one."""
    return f"%{purpose}.{value[1:]}"


def _register_bits(signs: re.Match) -> int:
    """The size of the SIMD register for the integers."""
    length, element_type = (signs[2], signs[3]) if signs[2] else (signs[5], signs[6])
    bits = int(length) * int(element_type[1:])
    return next((size for size in (128, 256) if bits <= size), 512)
