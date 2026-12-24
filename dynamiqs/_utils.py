from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeGuard, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike
from jaxtyping import ArrayLike, PyTree, ScalarLike


def type_str(type: Any) -> str:  # noqa: A002
    if type.__module__ in ('builtins', '__main__'):
        return f'`{type.__name__}`'
    else:
        return f'`{type.__module__}.{type.__name__}`'


def obj_type_str(x: Any) -> str:
    return type_str(type(x))


def _get_default_dtype() -> DTypeLike:
    default_dtype = jnp.array(0.0).dtype
    return jnp.float64 if default_dtype == jnp.float64 else jnp.float32


def cdtype() -> DTypeLike:
    # the default dtype for complex arrays is determined by the default floating point
    # dtype
    dtype = _get_default_dtype()
    if dtype is jnp.float32:
        return jnp.complex64
    elif dtype is jnp.float64:
        return jnp.complex128
    else:
        raise ValueError(f'Data type `{dtype}` is not yet supported.')


def tree_str_inline(x: PyTree) -> str:
    # return an inline formatting of a pytree as a string
    return eqx.tree_pformat(x, indent=0).replace('\n', '').replace(',', ', ')


def concatenate_sort(*args: Array) -> Array:
    return jnp.sort(jnp.concatenate(args))


def is_batched_scalar(y: Any) -> TypeGuard[ArrayLike]:
    # check if a qarray-like is a scalar or a set of scalars of shape (..., 1, 1)
    return isinstance(y, get_args(ScalarLike)) or (
        isinstance(y, get_args(ArrayLike))
        and (
            y.ndim == 0
            or (y.ndim == 1 and y.shape == (1,))
            or (y.ndim > 1 and y.shape[-2:] == (1, 1))
        )
    )


def check_compatible_dims(dims1: tuple[int, ...], dims2: tuple[int, ...]):
    if dims1 != dims2:
        raise ValueError(
            f'Qarrays have incompatible dimensions. Got {dims1} and {dims2}.'
        )


# The size from which `odd_sized` pays, tuned on an A100: about the size from which XLA
# unrolls GPU kernels there, the number of threads it runs at once (108
# multiprocessors x 2048).
MIN_SIZE_ODD = 2**18


def flatten_odd(x: Array) -> Array:
    # x flattened, with a trailing zero if it has an even number of elements
    x = jnp.ravel(x)
    return jnp.pad(x, (0, 1 - x.size % 2))


def odd_sized(
    fn: Callable, *xs: Array, odd_tangents: bool = False
) -> tuple[Array, ...]:
    # fn(*xs) for an elementwise fn of arrays of one shape that returns a tuple of
    # arrays of that shape, with its outputs written out flattened to an odd number of
    # elements. XLA unrolls an elementwise GPU kernel by gcd(number of elements, 4),
    # and for complex arrays the unrolled kernels that evaluate a vector field reading
    # its input at many offsets (the fused DIA Lindbladian) and combine it into the
    # next stage input were 1.5-3x slower on an A100 (openxla/xla#50467). The barrier
    # keeps XLA from slicing the outputs back to their shape before writing them.
    # Under vmap, XLA's kernels cover the whole batch, so the whole batch is flattened.
    # Arrays with fewer than `MIN_SIZE_ODD` elements, counting the whole batch, are
    # fn(*xs). So are batches of smaller arrays on a machine with several devices: a
    # batch split across them would no longer split evenly once flattened, and XLA
    # would move data between them. The split may only be set after tracing (by
    # `in_shardings` of `jax.jit`), so it cannot be read from the arrays.
    # The tangents are those of fn. With `odd_tangents`, for a linear fn, they are
    # written out in the same way: `jax.jacfwd` evaluates all of them in one kernel.
    # `custom_vmap` has no transpose rule, so this is for forward mode only.
    size = xs[0].size  # of one batch element under vmap

    @jax.custom_batching.custom_vmap
    def odd(*xs: Array) -> tuple[Array, ...]:
        # xs: the whole batch under vmap
        if size < MIN_SIZE_ODD and (
            xs[0].size < MIN_SIZE_ODD or jax.device_count() > 1
        ):
            return fn(*xs)
        out = jax.lax.optimization_barrier(fn(*map(flatten_odd, xs)))
        return tuple(x[: xs[0].size].reshape(xs[0].shape) for x in out)

    @odd.def_vmap
    def odd_vmap(
        axis_size: int, in_batched: list[bool], *xs: Array
    ) -> tuple[tuple[Array, ...], tuple[bool, ...]]:
        xs = tuple(
            x if batched else jnp.broadcast_to(x, (axis_size, *x.shape))
            for x, batched in zip(xs, in_batched, strict=True)
        )
        out = odd(*xs)
        return out, (True,) * len(out)

    @jax.custom_jvp
    def odd_jvp(*xs: Array) -> tuple[Array, ...]:
        return odd(*xs)

    @odd_jvp.defjvp
    def _(primals: tuple, tangents: tuple) -> tuple:
        if odd_tangents:
            return odd_jvp(*primals), odd_jvp(*tangents)
        return odd_jvp(*primals), jax.jvp(fn, primals, tangents)[1]

    return odd_jvp(*xs)
