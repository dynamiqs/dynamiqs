import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.method import EulerJump, EulerMaruyama, Tsit5

from ..order import TEST_LONG


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize('solver', ['mesolve', 'jsmesolve', 'dsmesolve'])
def test_composite_rho0(solver):
    # the state fills its full matrix after one step, so a composite `rho0` must be
    # materialized on entry
    a, b = dq.destroy(2, 2)
    H, Ls = a.dag() @ a, [b]
    rho0 = dq.tensor(dq.fock_dm(2, 1), dq.fock_dm(2, 1), composite=True)
    tsave = jnp.linspace(0.0, 0.01, 2)
    keys = jax.random.split(jax.random.key(0), 1)

    if solver == 'mesolve':
        result = dq.mesolve(H, Ls, rho0, tsave, method=Tsit5())
    elif solver == 'jsmesolve':
        method = EulerJump(dt=0.01)
        result = dq.jsmesolve(H, Ls, [0.0], [0.5], rho0, tsave, keys, method=method)
    else:
        method = EulerMaruyama(dt=0.01)
        result = dq.dsmesolve(H, Ls, [0.5], rho0, tsave, keys, method=method)

    assert result.states.shape[-3:] == (2, 4, 4)
