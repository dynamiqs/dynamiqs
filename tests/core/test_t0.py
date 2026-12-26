import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq

from ..order import TEST_SHORT

H, L, psi0 = dq.sigmax(), 0 * dq.sigmaz(), dq.fock(2, 0)
key = jax.random.key(0)
SOLVERS = {
    'low-rank': lambda *args, **kwargs: dq.mesolve(
        H, [L], psi0, *args, method=dq.method.LowRank(rank=2, key=key), **kwargs
    ),
    'event': lambda *args, **kwargs: dq.jssesolve(
        H, [L], psi0, *args, key[None], method=dq.method.Event(dtmax=1e-2), **kwargs
    ),
}


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('solver', SOLVERS)
def test_t0(solver):
    # the solve starts at t0, before the first save time: <sz> = cos(2 (t - t0))
    tsave = jnp.array([0.5, 1.0])
    result = SOLVERS[solver](tsave, exp_ops=[dq.sigmaz()], t0=0.2)
    expected = jnp.cos(2 * (tsave - 0.2))
    assert jnp.allclose(result.expects.real.squeeze(), expected, atol=1e-4)
