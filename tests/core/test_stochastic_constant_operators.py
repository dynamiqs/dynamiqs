import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.method import Rouchon1

from ..order import TEST_SHORT

# The fixed step stochastic integrators build the operators of a step once per solve
# when H and the jump operators are constant, and at every step otherwise. Each case
# below writes the same operators in two ways.

dt = 0.1
t_on = 5 * dt
tsave = jnp.linspace(0.0, 10 * dt, 3)
keys = jax.random.split(jax.random.key(0), 2)
H, L = dq.sigmax(), dq.sigmam()
psi0 = dq.basis(2, 0)

solvers = {
    'dssesolve': lambda H, L: dq.dssesolve(
        H, [L], psi0, tsave, keys, method=Rouchon1(dt=dt)
    ),
    'dsmesolve': lambda H, L: dq.dsmesolve(
        H, [L], [1.0], psi0, tsave, keys, method=Rouchon1(dt=dt)
    ),
}

cases = {
    # built once per solve, against rebuilt at every step
    'time_dependent': ((H, L), (dq.modulated(lambda _: 1.0, H), L)),
    # a clipped constant is not constant: building it once would freeze its value at
    # the initial time, where it is null
    'clipped': (
        (H, dq.constant(L).clip(t_on, None)),
        (H, dq.modulated(lambda t: jnp.where(t >= t_on, 1.0, 0.0), L)),
    ),
}


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.filterwarnings('ignore:The Hamiltonian or jump operators:UserWarning')
@pytest.mark.parametrize('case', cases.keys())
@pytest.mark.parametrize('solver', solvers.keys())
def test_constant_operators(solver, case):
    x, y = (solvers[solver](*operators) for operators in cases[case])
    assert jnp.allclose(x.states.to_jax(), y.states.to_jax())
    assert jnp.allclose(x.measurements, y.measurements)
