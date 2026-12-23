from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from functools import wraps
from typing import Any, Protocol, TypeVar, cast

import jax
import jax.numpy as jnp
from jax import Array
from jax._src.lib import xla_client
from jaxtyping import PRNGKeyArray, PyTree

from .._utils import cdtype, obj_type_str
from ..method import Method, _DEAdaptiveStep
from ..qarrays.qarray import QArray, QArrayLike
from ..qarrays.utils import asqarray
from ..time_qarray import (
    ConstantTimeQArray,
    PWCTimeQArray,
    SummedTimeQArray,
    TimeQArray,
    _unclipped,
)


class HasShape(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...


HasShapeT = TypeVar('HasShapeT', bound=HasShape)


def astimeqarray(x: QArrayLike | TimeQArray, argname: str) -> TimeQArray:
    if isinstance(x, TimeQArray):
        return x
    else:
        try:
            # same as dq.constant() but not checking the shape
            qarray = asqarray(x)
            return ConstantTimeQArray(qarray)
        except (TypeError, ValueError) as e:
            raise TypeError(
                f'Argument `{argname}` must be a qarray-like or a timeqarray, but has'
                f' type {obj_type_str(x)}.'
            ) from e


def asinitialstate(x: QArrayLike) -> QArray:
    # the state is complex during the solve, so it must be from the start
    x = asqarray(x)
    is_complex = jnp.issubdtype(x.dtype, jnp.complexfloating)
    return x if is_complex else x * jnp.ones((), cdtype())


def ispwc(x: TimeQArray) -> bool:
    # check if a timeqarray is constant or piecewise constant
    if isinstance(x, ConstantTimeQArray | PWCTimeQArray):
        return True
    elif isinstance(x, SummedTimeQArray):
        return all(ispwc(timeqarray) for timeqarray in x.timeqarrays)
    else:
        return False


def isconstant(*xs: TimeQArray) -> bool:
    # check if all timeqarrays are constant and not clipped in time
    return all(isinstance(x, ConstantTimeQArray) and _unclipped(x) for x in xs)


NAN_EIGH_ERROR_MSG = (
    'The eigendecomposition of `rho0` returned NaN or infinite values. On GPU, this'
    ' is a known bug of `eigh` (jax-ml/jax#32641).'
)


def catch_xla_runtime_error(func: Callable) -> Callable:
    # Decorator to catch `XlaRuntimeError`` exceptions, and set a more friendly
    # exception message. Note that this will not work for jitted function, as the
    # exception code will be traced out.

    @wraps(func)
    def wrapper(*args, **kwargs):  # noqa: ANN202
        try:
            return func(*args, **kwargs)
        except xla_client.XlaRuntimeError as e:
            # === `max_steps` reached error
            if 'The maximum number of solver steps was reached.' in str(e):
                default_max_steps = _DEAdaptiveStep.max_steps
                raise RuntimeError(
                    'The maximum number of method steps has been reached (the default'
                    f' value is `max_steps={default_max_steps:_}`). Try increasing'
                    ' `max_steps` with the `method` argument, e.g.'
                    ' `method=dq.method.Tsit5(max_steps=1_000_000)`.'
                ) from e
            # === NaN eigendecomposition of `rho0` error
            if NAN_EIGH_ERROR_MSG in str(e):
                raise RuntimeError(NAN_EIGH_ERROR_MSG) from e
            # === other errors
            raise RuntimeError(
                'An internal JAX error interrupted the execution, please report this to'
                ' the Dynamiqs developers by opening an issue on GitHub or sending a'
                ' message on Dynamiqs Slack (links available at'
                ' https://www.dynamiqs.org/stable/community/lets-talk.html).'
            ) from e

    return wrapper


def assert_method_supported(method: Method, supported_methods: Iterable[type[Method]]):
    if not isinstance(method, tuple(supported_methods)):
        supported_str = ', '.join(f'`{x.__name__}`' for x in supported_methods)
        raise TypeError(
            f'Method of type `{type(method).__name__}` is not supported (supported'
            f' method types: {supported_str}).'
        )


BatchedInput = TypeVar('BatchedInput', QArray, TimeQArray)


def broadcast_batched(
    x: BatchedInput, in_axes: PyTree[int | None], bshape: tuple[int, ...]
) -> tuple[BatchedInput, PyTree[int | None]]:
    # broadcast a batched input of `multi_vmap` to `bshape`; an unbatched input is
    # kept as is with `in_axes=None`, so that it is not copied for each batch element
    if x.ndim == 2:
        return x, None
    return cast(BatchedInput, x.broadcast_to(*bshape, *x.shape[-2:])), in_axes


def multi_vmap(
    f: Callable, in_axes: int | Sequence[Any] | None, out_axes: Any, nvmap: int
) -> Callable:
    """Vectorize a function multiple time over multiple shared axes (similar to
    jnp.vectorize).

    The function `f` is mapped multiple time on the input specified by `in_axes`
    and the output specified by `out_axes`. All inputs corresponding to a place where
    `in_axes` is not `None` must be broadcasted to the same shape before calling the
    returned function.

    Args:
        in_axes: Same as `in_axes` of `jax.vmap`.
        out_axes: Same as `out_axes` of `jax.vmap`.
        nvmap: Number of vectorization.

    Examples:
        >>> import jax.numpy as jnp
        >>> from dynamiqs.integrators._utils import multi_vmap
        >>>
        >>> def func(x, y):
        ...     return x.T @ y.T
        >>>
        >>> n = 2
        >>>
        >>> # vmap twice over x
        >>> x = jnp.ones((3, 4, 2, 2))
        >>> y = jnp.ones((2, 2))
        >>> f = multi_vmap(func, (0, None), 0, 2)
        >>> f(x, y).shape
        (3, 4, 2, 2)
        >>>
        >>> # vmap twice over x and y
        >>> y = jnp.ones((4, 2, 2))
        >>> f = multi_vmap(func, (0, 0), 0, 2)
        >>> x, y = jnp.broadcast_arrays(x, y)
        >>> f(x, y).shape
        (3, 4, 2, 2)
        >>>
        >>> # vmap three times over x and y
        >>> y = jnp.ones((5, 3, 1, 2, 2))
        >>> f = multi_vmap(func, (0, 0), 0, 3)
        >>> x, y = jnp.broadcast_arrays(x, y)
        >>> f(x, y).shape
        (5, 3, 4, 2, 2)
    """
    for _ in range(nvmap):
        f = jax.vmap(f, in_axes=in_axes, out_axes=out_axes)
    return f


def cartesian_vmap(
    f: Callable, in_axes: int | Sequence[Any] | None, out_axes: Any, nvmap: PyTree[int]
) -> Callable:
    """Vectorize a function multiple time over distinct axes.

    The function `f` is mapped multiple time over on each input specified by `nvmap`
    and the output specified by `out_axes`. All inputs corresponding to a place where
    `in_axes` is not `None` must be broadcasted to the same shape before calling the
    returned function.

    Args:
        in_axes: Same as `in_axes` of `jax.vmap`.
        out_axes: Same as `out_axes` of `jax.vmap`.
        nvmap: Number of vectorization for each subtree.

    Examples:
        >>> import jax.numpy as jnp
        >>> import equinox as eqx
        >>> from dynamiqs.integrators._utils import cartesian_vmap
        >>>
        >>> def func(x, y):
        ...     return x.T @ y.T
        >>>
        >>> # vmap over all combinations of x and y
        >>> x = jnp.ones((3, 4, 5, 2, 2))
        >>> y = jnp.ones((6, 7, 2, 2))
        >>> f = cartesian_vmap(func, (0, 0), 0, (3, 2))
        >>> f(x, y).shape
        (3, 4, 5, 6, 7, 2, 2)
    """
    keyleaf = jax.tree_util.tree_leaves_with_path(nvmap)

    # apply successive vmaps in reverse order
    for path, n in keyleaf[::-1]:
        if n > 0:
            # set all elements `in_axes` to `None` except for a specific subpart
            keep_path_only = lambda cpath, x, path=path: (
                x if cpath[: len(path)] == path else None
            )
            in_axes_single = jax.tree_util.tree_map_with_path(keep_path_only, in_axes)
            for _ in range(n):
                f = jax.vmap(f, in_axes=in_axes_single, out_axes=out_axes)

    return f


def attach_batch_indices(x: HasShapeT, ndim_suffix: int = 2) -> tuple[HasShapeT, Array]:
    """Bundle an array with an array of batch indices for key-folding through vmap.

    Returns ``(x, indices)`` where *indices* is an arange over the batch
    dimensions (everything except the last *ndim_suffix* axes).
    """
    batch_size = math.prod(x.shape[:-ndim_suffix])
    indices = jnp.arange(batch_size, dtype=jnp.uint32).reshape(x.shape[:-ndim_suffix])
    return x, indices


def fold_keys_with_batch_indices(
    keys: PRNGKeyArray, indices: tuple[Array, ...]
) -> PRNGKeyArray:
    """Fold batch indices into PRNG keys to ensure uniqueness across batch elements.

    Each index in *indices* corresponds to one batched input.  Successive
    ``fold_in`` calls are non-commutative, so distinct index tuples always
    produce distinct keys.
    """
    for idx in indices:
        keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, idx)
    return keys
