import diffrax as dx
import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq

from ..order import TEST_SHORT

a = dq.destroy(4)
# the pulse ends at the last save time, where Diffrax stops just before the jump
H = a.dag() @ a + dq.pwc([0.0, 0.5, 1.0], [2.0, -1.0], a + a.dag())
SOLVES = {
    'sesolve': lambda tsave, **kwargs: dq.sesolve(
        H, dq.fock(4, 1), tsave, exp_ops=[a], **kwargs
    ),
    'mesolve': lambda tsave, **kwargs: dq.mesolve(
        H, [a], dq.fock(4, 1), tsave, exp_ops=[a], **kwargs
    ),
    'sepropagator': lambda tsave, **kwargs: dq.sepropagator(
        H, tsave, method=dq.method.Tsit5(), **kwargs
    ),
}


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('solver', SOLVES)
@pytest.mark.parametrize(
    ('backend', 'tsave', 't0', 'only_ends', 'indices'),
    [
        ('gpu', [0.0, 1.0], None, True, [0, 2]),
        ('gpu', [0, 1], None, True, [0, 2]),
        ('gpu', [0.0], None, True, [0]),
        ('gpu', [0.5, 1.0], 0.0, False, [1, 2]),
        ('cpu', [0.0, 1.0], None, False, [0, 2]),
    ],
)
def test_end_saves(monkeypatch, solver, backend, tsave, t0, only_ends, indices):
    # on GPU, a solve that only saves its start and its end does not look for save times
    # in its steps: compare its outputs with those of a solve with one more save time
    saveats = []
    diffeqsolve = dx.diffeqsolve

    def spy(*args, saveat, **kwargs):
        saveats.append(saveat)
        return diffeqsolve(*args, saveat=saveat, **kwargs)

    monkeypatch.setattr(dx, 'diffeqsolve', spy)
    monkeypatch.setattr(jax, 'default_backend', lambda: backend)
    jax.clear_caches()

    def solve(tsave, t0):
        # H(t) differs just before and at the end of the pulse
        save_extra = lambda t, y: (t, (H(t) @ y).to_jax()[..., 1, 0])
        options = dict(save_extra=save_extra, t0=t0, progress_meter=False)
        return SOLVES[solver](jnp.array(tsave), **options)._saved

    saved, reference = solve(tsave, t0), solve([0.0, 0.5, 1.0], None)
    assert [saveat.subs[0].ts is None for saveat in saveats] == [only_ends, False]
    for x, y in zip(*map(jax.tree.leaves, (saved, reference)), strict=True):
        time_axis = y.shape.index(3)
        assert x.dtype == y.dtype
        assert jnp.allclose(x, y.take(jnp.array(indices), time_axis), atol=1e-5)
