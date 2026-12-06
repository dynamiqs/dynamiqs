"""Interaction picture of the diagonal of the Hamiltonian.

With `D` the real diagonal of `H(t0)` and `τ = t - t0`, the solver integrates
`exp(iτD) rho exp(-iτD)`. The Lindbladian keeps its form, with `H` replaced by
`H_I - D` and each jump operator `L` by `L_I`, where `O_I = exp(iτD) O exp(-iτD)` has
the layout of `O`: its element (r, c) is the one of `O` times `u[r] conj(u[c])`, with
`u = exp(iτd)`. The state goes back to the lab frame where it is saved.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Scalar

from ...qarrays.materialized_qarray import MaterializedQArray
from ...qarrays.qarray import QArray
from ...qarrays.sparsedia_dataarray import SparseDIADataArray
from ...time_qarray import TimeQArray


def frame_diagonal(H: TimeQArray, t0: Scalar) -> Array:
    """Returns the real diagonal of `H(t0)`."""
    data = cast(MaterializedQArray, H(t0)).data
    if isinstance(data, SparseDIADataArray) and 0 in data.offsets:
        return data.diags[..., data.offsets.index(0), :].real
    return jnp.diagonal(data.to_jax(), axis1=-2, axis2=-1).real


def _stored(function: Callable[[], Array]) -> Array:
    # The value of `function()`, kept as an array of its own: XLA otherwise inlines an
    # elementwise producer into its consumers, here one exponential per element of the
    # state at each evaluation of the vector field. On GPU a barrier prevents it. On
    # CPU XLA inlines through a barrier, but not out of a loop, and it removes a loop
    # of one iteration: the value comes out of a loop of two. On a Xeon 8581C, a solve
    # at n = 70 with a forward-mode Jacobian takes 4.2 s with this loop and 7.0 s with
    # a barrier.
    if jax.default_backend() == 'gpu':
        return jax.lax.optimization_barrier(function())
    like = jax.eval_shape(function)
    init = jnp.zeros(like.shape, like.dtype)
    out, _ = jax.lax.scan(lambda *_: (function(), None), init, None, length=2)
    return out


def to_frame(
    operators: Sequence[QArray], shifts: Sequence[complex], d: Array, tau: Scalar
) -> list[QArray]:
    """Returns `exp(iτD) O exp(-iτD) + shift * D` for each operator `O` and its `shift`,
    with `D = diag(d)`, in the layout of `O`.
    """
    u = _stored(lambda: jnp.exp(1j * tau * d))
    out = list(operators)

    # the stored diagonals of all sparse DIA operators are framed together: element c
    # of the diagonal of offset k is at row c - k and column c
    dia = {i: cast(MaterializedQArray, q).data for i, q in enumerate(out)}
    dia = {i: x for i, x in dia.items() if isinstance(x, SparseDIADataArray)}
    if dia:
        offsets = [(i, k) for i, x in dia.items() for k in x.offsets]
        diags = jnp.concatenate([x.diags for x in dia.values()], axis=-2)
        shift = [(shifts[i] if k == 0 else 0.0) * d for i, k in offsets]
        shift = jnp.stack(shift, axis=-2)
        rows = jnp.stack([jnp.roll(u, k, axis=-1) for _, k in offsets], axis=-2)
        framed = _stored(lambda: diags * rows * u.conj()[..., None, :] + shift)
        start = 0
        for i, x in dia.items():
            stop = start + len(x.offsets)
            new = replace(x, diags=framed[..., start:stop, :])
            out[i], start = replace(out[i], data=new), stop

    for i, q in enumerate(out):
        if i not in dia:
            out[i] = q.elmul(u[..., None] * u.conj()[..., None, :])
            if shifts[i] != 0:
                out[i] = out[i] + shifts[i] * d[..., None] * jnp.eye(d.shape[-1])
    return out


def from_frame(y: QArray, d: Array, tau: Scalar) -> QArray:
    """Returns `exp(-iτD) y exp(iτD)`, with `D = diag(d)`."""
    u = _stored(lambda: jnp.exp(-1j * tau * d))
    return y.elmul(u[..., None] * u.conj()[..., None, :])
