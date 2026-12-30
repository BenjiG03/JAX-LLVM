"""Programs that apply random operations to their arguments.

``choose(options)`` picks one of several options.  A program chooses while JAX traces it, so it has to get the same
answers whenever it is traced.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

SIZES = (1, 2, 3, 3, 4, 5, 7, 8, 9, 16, 17, 33, 70, 150)
LARGEST_ARRAY = 20000

UNARY = {
    "sin": jnp.sin,
    "cos": jnp.cos,
    "tanh": jnp.tanh,
    "exp": lambda x: jnp.exp(-jnp.abs(x)),
    "log": lambda x: jnp.log(1 + jnp.abs(x)),
    "sqrt": lambda x: jnp.sqrt(jnp.abs(x) + 0.25),
    "abs": jnp.abs,
    "negate": jnp.negative,
    "square": lambda x: jnp.square(jnp.tanh(x)),
    "reciprocal": lambda x: 1 / (1.5 + jnp.sin(x)),
    "floor": lambda x: jnp.floor(x * 1.7 + 0.31),
    "sign": lambda x: jnp.sign(x - 0.123),
    "logistic": jax.nn.sigmoid,
    "relu": lambda x: jax.nn.relu(x - 0.1),
    "clip": lambda x: jnp.clip(x, -0.6, 0.7),
    "atan2": lambda x: jnp.arctan2(x, 0.3),
    "erf": jax.scipy.special.erf,
    "power": lambda x: (1.1 + jnp.abs(x)) ** 0.7,
    "integer power": lambda x: jnp.tanh(x) ** 3,
    "third": lambda x: x / 3,
    "stop": lax.stop_gradient,
}
BINARY = {
    "add": jnp.add,
    "subtract": jnp.subtract,
    "multiply": jnp.multiply,
    "maximum": jnp.maximum,
    "minimum": jnp.minimum,
    "divide": lambda x, y: x / (2 + jnp.sin(y)),
    "difference": lambda x, y: x * 2.5 - y,
    "where": lambda x, y: jnp.where(x > y + 0.0123, x, y),
    "masked": lambda x, y: (x < 0.234) * y,
    "remainder": lambda x, y: jnp.mod(x, 1.5 + jnp.abs(y)),
}
INTEGER = {
    "add": jnp.add,
    "subtract": jnp.subtract,
    "multiply": jnp.multiply,
    "maximum": jnp.maximum,
    "minimum": jnp.minimum,
    "and": jnp.bitwise_and,
    "or": jnp.bitwise_or,
    "xor": jnp.bitwise_xor,
    "divide": lambda x, y: lax.div(x, jnp.where(y == 0, 3, y).astype(y.dtype)),  # XLA thinks that 0 / 0 = 1
    "remainder": lax.rem,
    "floor divide": lambda x, y: jnp.floor_divide(x, jnp.where(y == 0, 5, y).astype(y.dtype)),
    "modulo": jnp.mod,
    "shift left": lambda x, y: lax.shift_left(x, y & 7),
    "shift right": lambda x, y: lax.shift_right_arithmetic(x, y & 7),
    "shift logically": lambda x, y: lax.shift_right_logical(x, y & 7),
}


class Operations:
    """Applies random operations to arrays, which are available to later operations."""

    def __init__(self, choose, arrays, float_type, depth=0):
        self.choose, self.arrays, self.float_type, self.depth = choose, list(arrays), float_type, depth

    # -- choices -------------------------------------------------------------------------------

    def flip(self, share=2):
        return self.choose(range(share)) == 0

    def any_array(self, minimum_rank=0):
        candidates = [x for x in self.arrays if x.ndim >= minimum_rank]
        # Prefer results of recent operations, so that most operations matter.
        x = self.choose(candidates[-4:] + candidates) if candidates else self.choose(self.arrays)
        while x.ndim < minimum_rank:
            x = jnp.stack([x, x + x]) if x.dtype != bool else jnp.stack([x, ~x])
        return x

    def floats(self, minimum_rank=0):
        x = self.any_array(minimum_rank)
        if jnp.iscomplexobj(x):
            x = self.choose([jnp.real, jnp.imag, jnp.abs])(x)
        return x if x.dtype == self.float_type else (x % 11 if x.dtype != bool else x).astype(self.float_type)

    def integers(self, minimum_rank=0, dtype=None):
        x = self.any_array(minimum_rank)
        if jnp.iscomplexobj(x):
            x = x.real
        if jnp.issubdtype(x.dtype, jnp.floating):
            x = jnp.floor(jnp.clip(x, -100, 100) * 3.3 + 0.17)
        dtype = dtype or self.choose([jnp.int32, jnp.int64, jnp.uint8, jnp.int32, jnp.uint32])
        return x.astype(jnp.int32).astype(dtype)

    def axis(self, x):
        return self.choose(range(x.ndim))

    def some_axes(self, x):
        return tuple(axis for axis in range(x.ndim) if self.flip())

    def converted_to(self, x, dtype):
        """Conversions that do not amplify rounding errors."""
        if x.dtype == dtype:
            return x
        if jnp.issubdtype(dtype, jnp.complexfloating):
            return x.astype(dtype)
        x = x.real if jnp.iscomplexobj(x) else x
        if jnp.issubdtype(dtype, jnp.floating):
            return x.astype(dtype)
        if jnp.issubdtype(x.dtype, jnp.floating):
            x = (
                x > 0.0123
                if jnp.issubdtype(dtype, jnp.bool_)
                else jnp.floor(jnp.clip(x, -100, 100) * 3.3 + 0.17).astype(jnp.int32)
            )
        return x != 0 if jnp.issubdtype(dtype, jnp.bool_) else x.astype(dtype)

    def fit(self, x, shape):
        """Elements of an array in another shape."""
        while x.ndim > len(shape):
            axis = self.axis(x)
            x = x[(slice(None),) * axis + (self.choose(range(x.shape[axis])),)] if x.shape[axis] else x.any(axis)
        while x.ndim < len(shape):
            x = jnp.expand_dims(x, self.choose(range(x.ndim + 1)))
        for axis, size in enumerate(shape):
            present = x.shape[axis]
            if present == size:
                continue
            if present == 1 and self.choose(range(4)):
                x = jnp.broadcast_to(x, (*x.shape[:axis], size, *x.shape[axis + 1 :]))
            elif present > size:
                first = self.choose(range(present - size + 1))
                x = lax.slice_in_dim(x, first, first + size, axis=axis)
            else:
                before = self.choose(range(size - present + 1))
                padding = [(0, 0, 0)] * x.ndim
                padding[axis] = (before, size - present - before, 0)
                x = lax.pad(x, jnp.zeros((), x.dtype), padding)
        return x

    def like(self, x):
        """Another array with the same shape and type, or one that can be broadcast."""
        integral = jnp.issubdtype(x.dtype, jnp.integer)
        y = self.integers(dtype=x.dtype) if integral else self.floats()
        shape = [1 if self.choose(range(5)) == 0 else size for size in x.shape]
        return self.fit(y, shape if self.flip() else x.shape)

    def shape(self, largest_rank=3, largest_size=10**9):
        shape = [self.choose(SIZES) for _ in range(self.choose(range(largest_rank + 1)))]
        while math.prod(shape) > LARGEST_ARRAY or max(shape, default=0) > largest_size:
            shape[shape.index(max(shape))] = 2
        return tuple(shape)

    # -- operations ----------------------------------------------------------------------------

    def unary(self):
        return UNARY[self.choose(list(UNARY))](self.floats())

    def binary(self):
        x = self.floats()
        arguments = [x, self.like(x)]
        if self.flip(3):
            arguments.reverse()
        return BINARY[self.choose(list(BINARY))](*arguments)

    def integer(self):
        x = self.integers()
        return INTEGER[self.choose(list(INTEGER))](*jnp.broadcast_arrays(x, self.like(x)))

    def constant(self):
        shape = self.shape(2)
        kind = self.choose(["iota", "array", "ones", "eye"])
        if kind == "iota":
            return lax.broadcasted_iota(self.float_type, shape or (3,), 0) * 0.37
        if kind == "array":
            return jnp.asarray(np.random.default_rng(len(shape)).normal(size=shape), self.float_type)
        return jnp.ones(shape, self.float_type) * 0.7 if kind == "ones" else jnp.eye(5, 7, 1, self.float_type)

    def transposed(self):
        x = self.any_array(2)
        axes = list(range(x.ndim))
        permutation = [axes.pop(self.choose(range(len(axes)))) for _ in range(x.ndim)]
        return x.transpose(permutation)

    def reshaped(self):
        x = self.any_array(1)
        if x.ndim > 1 and self.flip():
            axis = self.choose(range(x.ndim - 1))
            return x.reshape(*x.shape[:axis], x.shape[axis] * x.shape[axis + 1], *x.shape[axis + 2 :])
        axis = self.axis(x)
        size = x.shape[axis]
        factor = self.choose([f for f in range(1, size + 1) if size % f == 0]) if size else 1
        return x.reshape(*x.shape[:axis], factor, size // factor, *x.shape[axis + 1 :])

    def reversed(self):
        x = self.any_array(1)
        return lax.rev(x, self.some_axes(x) or (0,))

    def sliced(self):
        x = self.any_array(1)
        selection = []
        for size in x.shape:
            first = self.choose(range(size)) if self.flip() else 0
            last = self.choose(range(first + 1, size + 1)) if self.flip() else size
            selection.append(slice(first, last, self.choose([1, 1, 1, 2, 3])))
        return x[tuple(selection)]

    def padded(self):
        x = self.any_array(1)
        if x.size > LARGEST_ARRAY // 8:
            x = x[(slice(0, 3),) * x.ndim]
        padding = [
            (self.choose([0, 0, 1, 3, -1]), self.choose([0, 0, 2, 5, -1]), self.choose([0, 0, 0, 1, 2]))
            for _ in x.shape
        ]
        padding = [entry if (size + entry[0] + entry[1]) > 0 else (0, 0, 0) for entry, size in zip(padding, x.shape)]
        value = jnp.ones((), x.dtype) if self.flip() else jnp.zeros((), x.dtype)
        return lax.pad(x, value, padding)

    def concatenated(self):
        x = self.any_array(1)
        axis = self.axis(x)
        parts = [x]
        for _ in range(self.choose([1, 1, 2, 3])):
            y = self.converted_to(self.any_array(), x.dtype)
            shape = [*x.shape[:axis], self.choose([1, 1, 2, 5, x.shape[axis]]), *x.shape[axis + 1 :]]
            parts.insert(self.choose(range(len(parts) + 1)), self.fit(y, shape))
        return jnp.concatenate(parts, axis)

    def position(self, size):
        """A number that is only known when the program runs, often outside of an array."""
        x = self.integers(dtype=jnp.int32)
        return x.reshape(-1)[self.choose(range(x.size)) if x.size else 0] % (size + 2) - 1

    def dynamic_slice(self):
        x = self.any_array(1)
        sizes = [self.choose(range(1, size + 1)) if self.flip() else size for size in x.shape]
        return lax.dynamic_slice(x, [self.position(size) for size in x.shape], sizes)

    def dynamic_update(self):
        x = self.any_array(1)
        sizes = [self.choose(range(1, size + 1)) if self.flip() else size for size in x.shape]
        y = self.converted_to(self.any_array(), x.dtype)
        return lax.dynamic_update_slice(x, self.fit(y, sizes), [self.position(size) for size in x.shape])

    def indices(self, size, shape=None):
        x = self.integers(dtype=self.choose([jnp.int32, jnp.int64]))
        if shape is not None:
            x = self.fit(x, shape)
        elif x.size > 300 or x.ndim > 2:
            x = x.reshape(-1)[:: self.choose([3, 7])][:300]
        return x % (size + 1) if self.flip(4) else x % max(size, 1)

    def taken(self):
        x = self.any_array(1)
        if x.size > 300:
            x = self.fit(x, [min(size, 6) for size in x.shape])
        axis = self.axis(x)
        mode = self.choose(["clip", "fill", "wrap"])
        return jnp.take(x, self.indices(x.shape[axis]), axis, mode=mode)

    def taken_along(self):
        x = self.any_array(1)
        axis = self.axis(x)
        shape = [*x.shape[:axis], self.choose([1, 2, x.shape[axis]]), *x.shape[axis + 1 :]]
        return jnp.take_along_axis(x, self.indices(x.shape[axis], shape), axis, mode="clip")

    def gathered(self):
        x = self.any_array(2)
        rows = self.indices(x.shape[0])
        columns = self.fit(self.indices(x.shape[1]), rows.shape)
        if x[0, 0].size * rows.size > LARGEST_ARRAY:
            rows, columns = rows.reshape(-1)[:5], columns.reshape(-1)[:5]
        return x[rows, columns] if self.flip() else x[rows, ..., columns % max(1, x.shape[-1])]

    def scattered(self):
        x = self.floats(1) if self.flip() else self.integers(1)
        method = self.choose(["add", "add", "set", "min", "max", "multiply"])
        mode = self.choose(["drop", "clip"])
        if x.ndim > 1 and self.flip():
            rows = self.indices(x.shape[0]).reshape(-1)[:40]
            columns = self.fit(self.indices(x.shape[1]), rows.shape)
            place = (rows, columns)
        else:
            axis = self.axis(x)
            place = (slice(None),) * axis + (self.indices(x.shape[axis]).reshape(-1)[:40],)
        target = x.at[place]
        shape = jax.eval_shape(lambda: x[place]).shape
        y = self.floats() if jnp.issubdtype(x.dtype, jnp.floating) else self.integers(dtype=x.dtype)
        updates = jnp.tanh(self.fit(y, shape)) if y.dtype == self.float_type else self.fit(y, shape)
        return getattr(target, method)(updates, mode=mode)

    def reduced(self):
        x = self.floats(1) if self.choose(range(3)) else self.integers(1)
        axes = self.some_axes(x) or (self.axis(x),)
        name = self.choose(["sum", "sum", "mean", "max", "min", "prod", "any", "all", "argmax", "argmin", "std"])
        is_float = jnp.issubdtype(x.dtype, jnp.floating)
        if name in ("max", "min", "argmax", "argmin") and any(x.shape[axis] == 0 for axis in axes):
            name = "sum"
        if name in ("argmax", "argmin"):
            return getattr(jnp, name)(self.integers(1).reshape(-1) if is_float else x.reshape(-1))
        if name in ("any", "all"):
            return getattr(jnp, name)(x > 0.0123, axes, keepdims=self.flip())
        if name == "prod" and is_float:  # the logarithm, because rounding errors of large products are large
            return jnp.log(jnp.prod(1 + jnp.tanh(x) / 9, axes, keepdims=self.flip()))
        if name in ("mean", "std") and not is_float:
            name = "sum"
        if name == "std":
            return jnp.sqrt(jnp.var(x, axes, keepdims=self.flip()) + 0.1)
        return getattr(jnp, name)(x, axes, keepdims=self.flip())

    def window(self, x):
        rank = x.ndim
        size = [self.choose([1, 1, 2, 3, 4]) for _ in range(rank)]
        strides = [self.choose([1, 1, 2, 3]) for _ in range(rank)]
        padding = [(self.choose([0, 0, 1]), self.choose([0, 0, 1])) for _ in range(rank)]
        return size, strides, padding

    def reduced_windows(self):
        x = self.floats(1)
        size, strides, padding = self.window(x)
        window_dilation = [self.choose([1, 1, 2]) for _ in range(x.ndim)]
        base_dilation = [self.choose([1, 1, 1, 2]) for _ in range(x.ndim)]
        kind = self.choose(["sum", "max", "min"])
        initial = {"sum": 0.0, "max": -np.inf, "min": np.inf}[kind]
        function = {"sum": lax.add, "max": lax.max, "min": lax.min}[kind]
        y = lax.reduce_window(x, initial, function, size, strides, padding, base_dilation, window_dilation)
        return jnp.where(jnp.isfinite(y), y, 0)

    def pooled_gradient(self):
        x = self.floats(1)
        size, strides, padding = self.window(x)
        # Equal numbers would make the result depend on rounding errors.
        x = x + lax.iota(self.float_type, x.size).reshape(x.shape) * 0.0137
        function = lambda x: lax.reduce_window(x, -np.inf, lax.max, size, strides, padding)
        y, pullback = jax.vjp(function, x)
        return pullback(jnp.cos(jnp.where(jnp.isfinite(y), y, 0)))[0]

    def cumulated(self):
        x = self.floats(1)
        name = self.choose(["cumsum", "cummax", "cummin", "cumprod", "cumlogsumexp"])
        if name == "cumprod":
            return jnp.log(lax.cumprod(1 + jnp.tanh(x) / 9, self.axis(x), reverse=self.flip()))
        return getattr(lax, name)(x, self.axis(x), reverse=self.flip())

    def sorted(self):
        kind = self.choose(["sort", "argsort", "several", "top_k"])
        if kind == "sort":
            x = self.any_array(1)
            x = x.real if jnp.iscomplexobj(x) else x
            return jnp.sort(x, self.axis(x), descending=self.flip(3))
        x = self.integers(1)
        axis = self.axis(x)
        if kind == "argsort":
            return jnp.argsort(x, axis, stable=True, descending=self.flip(3))
        if kind == "top_k":
            count = self.choose(range(1, max(1, x.shape[-1]) + 1))
            values, positions = lax.top_k(x, count) if x.shape[-1] else (x, x)
            return values if self.flip() else positions
        y = self.fit(self.floats(), x.shape)
        return lax.sort((x, y), axis, is_stable=True)[1]

    def product(self):
        x, y = self.floats(1), self.floats(1)
        letters = "abc"[: x.ndim] if x.ndim <= 3 else None
        if letters is None:
            x, letters = x.reshape(x.shape[0], -1), "ab"
        others = list("defg")
        pattern, shape = "", []
        for _ in range(min(y.ndim, 3)):
            unused = [letter for letter in letters if letter not in pattern]
            letter = self.choose([*unused, others[0]])
            if letter in others:
                others.remove(letter)
                shape.append(self.choose([1, 2, 4, 9]))
            else:
                shape.append(x.shape[letters.index(letter)])
            pattern += letter
        y = self.fit(y, shape)
        everything = letters + "".join(letter for letter in pattern if letter not in letters)
        result = "".join(
            letter for letter in everything if self.flip() or letter not in letters or letter not in pattern
        )
        sizes = dict(zip(letters + pattern, x.shape + tuple(shape)))
        while math.prod(sizes[letter] for letter in result) > LARGEST_ARRAY:
            result = result.replace(max(result, key=sizes.get), "")
        if self.flip():
            result = "".join(reversed(result))
        return jnp.einsum(f"{letters},{pattern}->{result}", x, y)

    def convolved(self):
        x = self.floats()
        x = self.fit(x, (2, 3, self.choose([5, 9, 20])))
        kernel = self.fit(self.floats(), (self.choose([1, 4]), 3, self.choose([1, 2, 3])))
        kernel = jnp.where(jnp.isfinite(kernel), kernel, 1)  # see docs/compatibility.md
        gap = self.choose([1, 1, 2])
        return lax.conv_general_dilated(x, kernel, (self.choose([1, 2]),), [(1, 1)], (gap,), (self.choose([1, 2]),))

    def complex_numbers(self):
        x = self.floats()
        z = lax.complex(x, self.fit(self.floats(), x.shape))
        w = lax.complex(jnp.sin(x), jnp.cos(x))
        name = self.choose(["multiply", "divide", "add", "exp", "conj", "sum", "abs"])
        if name == "sum":
            return z.sum(self.some_axes(z))
        functions = {"multiply": z * w, "divide": z / w, "add": z + w, "exp": jnp.exp(z / (9 + jnp.abs(z)))}
        return functions[name] if name in functions else getattr(jnp, name)(z)

    def solved(self):
        n = self.choose([1, 2, 3, 5, 9])
        a, b = self.fit(self.floats(), (n, n)), self.fit(self.floats(), (n, self.choose([1, 2, 6])))
        matrix = jnp.tanh(a) + 2 * n * jnp.eye(n, dtype=a.dtype)
        kind = self.choose(["solve", "cholesky", "triangular", "inverse"])
        if kind == "solve":
            return jnp.linalg.solve(matrix, b)
        if kind == "cholesky":
            return jnp.linalg.cholesky(matrix @ matrix.T)
        if kind == "triangular":
            return jax.scipy.linalg.solve_triangular(matrix, b, lower=self.flip(), trans=self.choose([0, 1]))
        return jnp.linalg.inv(matrix)

    def transformed(self):
        x = self.floats(1)
        x = x.reshape(x.shape[0], -1)[:, :64] if x.ndim > 2 else x
        return self.choose([jnp.fft.fft, jnp.fft.rfft, jnp.fft.ifft])(x, axis=self.axis(x))

    def random_numbers(self):
        x = self.integers(dtype=jnp.int32)
        key = jax.random.key(x.reshape(-1)[0] if x.size else 3)
        distribution = self.choose([jax.random.normal, jax.random.uniform])
        return distribution(key, self.shape(2), self.float_type)

    def converted(self):
        x = self.any_array()
        if self.flip():
            return self.integers()
        return self.floats() if self.flip() else self.converted_to(x, bool)

    # -- control flow --------------------------------------------------------------------------

    def body(self, arrays, results):
        """The results of a program with these arguments have the shapes and types of ``results``."""
        inner = Operations(self.choose, [*self.arrays[-3:], *arrays], self.float_type, self.depth + 1)
        inner.apply(self.choose([1, 2, 3, 4]))
        return [inner.result(result.shape, result.dtype) for result in results]

    def result(self, shape, dtype):
        if jnp.issubdtype(dtype, jnp.bool_):
            return self.fit(self.converted_to(self.any_array(), bool), shape)
        if jnp.issubdtype(dtype, jnp.integer):
            return self.fit(self.integers(dtype=dtype), shape)
        x = self.fit(self.floats(), shape)
        return jnp.sin(x).astype(dtype)

    def state(self):
        arrays = [self.any_array() for _ in range(self.choose([1, 2, 3]))]
        return [x if not jnp.iscomplexobj(x) else x.real for x in arrays]

    def scanned(self):
        state = self.state()
        x = self.any_array(1)
        x = x.real if jnp.iscomplexobj(x) else x
        length = self.choose([3, 9, 9, 40])
        x = x[:length] if x.shape[0] > length else x

        def step(state, element):
            *new, output = self.body([*state, element], [*state, state[0]])
            return new, output if output.size < 100 else output.sum()

        state, outputs = lax.scan(step, state, x, reverse=self.flip(3))
        return self.choose([outputs, *state])

    def repeated(self):
        state = self.state()
        limit = self.choose([1, 2, 5])
        count = self.integers(dtype=jnp.int32)
        count = count.reshape(-1)[0] % (limit + 1) if self.flip() and count.size else jnp.int32(limit)
        step = lambda loop: (loop[0] + 1, self.body([*loop[1], loop[0]], loop[1]))
        return self.choose(lax.while_loop(lambda loop: loop[0] < count, step, (0, state))[1])

    def selected(self):
        operands = self.state()
        index = self.integers(dtype=jnp.int32)
        index = index.reshape(-1)[0] % 4 - 1 if index.size else jnp.int32(0)
        branches = [lambda operands: self.body(operands, operands) for _ in range(self.choose([2, 3]))]
        return self.choose(lax.switch(index, branches, operands))

    def batched(self):
        arrays = [self.any_array(1) for _ in range(self.choose([1, 2]))]
        size = self.choose([x.shape[0] for x in arrays])
        size = min(size, 20)
        axes = [self.axis(x) for x in arrays]
        arrays = [self.fit(x, [*x.shape[:axis], size, *x.shape[axis + 1 :]]) for x, axis in zip(arrays, axes)]
        shape = self.shape(2, 9)
        program = lambda *elements: self.body(elements, [jax.ShapeDtypeStruct(shape, self.float_type)])[0]
        if self.flip(4):
            arrays = [jnp.moveaxis(x, axis, 0) for x, axis in zip(arrays, axes)]
            return lax.map(lambda elements: program(*elements), arrays)
        return jax.vmap(program, axes, self.choose(range(len(shape) + 1)))(*arrays)

    def differentiated(self):
        x = self.floats()
        shape = self.shape(1, 9)
        program = lambda x: self.body([x], [jax.ShapeDtypeStruct(shape, self.float_type)])[0].sum()
        if self.flip():
            return jax.grad(program)(x)
        return jax.jvp(program, [x], [jnp.cos(x)])[1]

    SIMPLE = (
        *(unary, binary, binary, integer, constant, transposed, reshaped, reversed, sliced, padded, concatenated),
        *(dynamic_slice, dynamic_update, taken, taken_along, gathered, scattered, reduced, reduced, reduced_windows),
        *(pooled_gradient, cumulated, sorted, product, product, convolved, complex_numbers, solved, transformed),
        *(random_numbers, converted),
    )
    CONTROL_FLOW = (scanned, repeated, selected, batched, batched, differentiated)

    def apply(self, count):
        for _ in range(count):
            compound = self.depth < 2 and self.choose(range(4)) == 0
            x = self.choose(self.CONTROL_FLOW if compound else self.SIMPLE)(self)
            if x.size > LARGEST_ARRAY:
                x = x.reshape(-1)[:LARGEST_ARRAY]
            self.arrays.append(x)


class Recorder:
    """Repeats its choices whenever the program is traced again."""

    def __init__(self, choose):
        self.new_choice, self.choices, self.position = choose, [], 0

    def __call__(self, options):
        if self.position == len(self.choices):
            self.choices.append(self.new_choice(len(options)))
        self.position += 1
        return options[self.choices[self.position - 1]]


def random_program(new_choice, float_type):
    """A function and its arguments; ``new_choice(n)`` is a random number below n."""
    choose = Recorder(new_choice)
    shapes = Operations(choose, [], float_type)
    values = np.random.default_rng(choose(range(100)))
    arguments = []
    for _ in range(choose([1, 2, 3])):
        shape = shapes.shape()
        kind = choose(["float", "float", "float", "int32", "bool"])
        arguments.append(
            values.normal(size=shape).astype(float_type)
            if kind == "float"
            else (values.integers(-20, 20, shape).astype(np.int32) if kind == "int32" else values.random(shape) < 0.5)
        )
    count, repeats_results = choose(range(1, 13)), choose(range(6)) == 5
    first = choose.position

    def program(*arguments):
        choose.position = first
        operations = Operations(choose, [jnp.asarray(x) for x in arguments], float_type)
        operations.apply(count)
        results = operations.arrays[len(arguments) :][-4:]
        if repeats_results:
            results = [*results, operations.arrays[0], results[-1]]
        return results

    return program, [jnp.asarray(x) for x in arguments]
