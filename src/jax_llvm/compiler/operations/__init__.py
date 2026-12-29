"""Lowering rules for all supported operations, grouped by theme.

Importing this package fills ``registry.OPERATION_LOWERINGS``.
"""

from . import (
    batches,
    collectives,
    control_flow,
    convolutions,
    custom_calls,
    data_movement,
    elementwise,
    fourier,
    linear_algebra,
    loops,
    random_numbers,
    reductions,
    scatter,
    sorting,
    windows,
)
