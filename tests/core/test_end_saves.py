import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq

from ..order import TEST_SHORT

SOLVES = {
    'sesolve': lambda H, a, tsave, **kwargs: dq.sesolve(
        H, dq.fock(4, 1), tsave, exp_ops=[a], **kwargs
    ),
    'mesolve': lambda H, a, tsave, **kwargs: dq.mesolve(
        H, [a], dq.fock(4, 1), tsave, exp_ops=[a], **kwargs
    ),
    'sepropagator': lambda H, a, tsave, **kwargs: dq.sepropagator(  # noqa: ARG005
        H, tsave, method=dq.method.Tsit5(), **kwargs
    ),
}


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('solver', SOLVES)
@pytest.mark.parametrize(
    ('tsave', 't0', 'indices'),
    [([0.0, 1.0], None, [0, 2]), ([0.0], None, [0]), ([0.5, 1.0], 0.0, [1, 2])],
)
def test_end_saves(solver, tsave, t0, indices):
    # a solve which only saves its start and its end takes these outputs from the
    # initial and last states: compare them with those of a solve with one more save
    a = dq.destroy(4)
    H = a.dag() @ a + dq.modulated(jnp.cos, a + a.dag())

    def solve(tsave, t0):
        save_extra = lambda t, y: (t, y.to_jax()[..., 1, 0])
        options = dict(save_extra=save_extra, t0=t0, progress_meter=False)
        return SOLVES[solver](H, a, jnp.array(tsave), **options)._saved

    saved, reference = solve(tsave, t0), solve([0.0, 0.5, 1.0], None)
    for x, y in zip(*map(jax.tree.leaves, (saved, reference)), strict=True):
        time_axis = y.shape.index(3)
        assert x.dtype == y.dtype
        assert jnp.allclose(x, y.take(jnp.array(indices), time_axis), atol=1e-5)
