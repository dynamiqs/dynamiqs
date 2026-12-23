import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.method import EulerJump, Event, Expm, Rouchon1, TimeEvolution

from ..order import TEST_SHORT

H = dq.sigmax()
Ls = [dq.sigmam()]
tsave = jnp.linspace(0.0, 0.5, 3)
keys = jax.random.split(jax.random.key(0), 2)

SOLVES = {
    'sesolve': lambda x: dq.sesolve(H, x, tsave).states,
    'mesolve': lambda x: dq.mesolve(H, Ls, x, tsave).states,
    'mesolve-expm': lambda x: dq.mesolve(H, Ls, x, tsave, method=Expm()).states,
    'mesolve-rouchon': lambda x: (
        dq.mesolve(H, Ls, x, tsave, method=Rouchon1(1e-2)).states
    ),
    'jssesolve-event': lambda x: (
        dq.jssesolve(H, Ls, x, tsave, keys, method=Event(dtmax=0.1)).states
    ),
    'jssesolve-euler': lambda x: (
        dq.jssesolve(H, Ls, x, tsave, keys, method=EulerJump(1e-2)).states
    ),
    'dssesolve': lambda x: (
        dq.dssesolve(H, Ls, x, tsave, keys, method=Rouchon1(1e-2)).states
    ),
    'jsmesolve': lambda x: (
        dq.jsmesolve(H, Ls, [0.0], [0.5], x, tsave, keys, method=EulerJump(1e-2)).states
    ),
    'dsmesolve': lambda x: (
        dq.dsmesolve(H, Ls, [0.5], x, tsave, keys, method=Rouchon1(1e-2)).states
    ),
    'steadystate': lambda x: dq.steadystate(H, Ls, method=TimeEvolution(rho0=x)).state,
}


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('dtype', [int, float])
@pytest.mark.parametrize('solve', SOLVES.values(), ids=SOLVES.keys())
def test_real_initial_state(solve, dtype):
    states = solve(jnp.array([[1], [0]], dtype=dtype)).to_jax()
    assert jnp.allclose(states, solve(dq.fock(2, 0)).to_jax())
