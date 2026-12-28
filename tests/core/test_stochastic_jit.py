import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dynamiqs as dq
from dynamiqs.integrators.core.fixed_step_stochastic_integrator import set_chunk_nsteps
from dynamiqs.method import EulerJump, EulerMaruyama, JumpMonteCarlo, Rouchon1
from dynamiqs.options import Options

from ..order import TEST_LONG, TEST_SHORT

dt = 0.1
keys = jax.random.split(jax.random.PRNGKey(0), 2)

H = dq.sigmax()
jump_ops = [dq.sigmam(), dq.sigmaz()]
psi0 = dq.basis(2, 0)
etas = [1.0, 0.0]  # one measured and one purely dissipative channel
thetas = [0.0, 0.0]

solvers = {
    'jssesolve': lambda tsave, x=1.0: dq.jssesolve(
        x * H, jump_ops, psi0, tsave, keys, method=EulerJump(dt=dt)
    ),
    'dssesolve': lambda tsave, x=1.0: dq.dssesolve(
        x * H, jump_ops, psi0, tsave, keys, method=EulerMaruyama(dt=dt)
    ),
    'jsmesolve': lambda tsave, x=1.0: dq.jsmesolve(
        x * H, jump_ops, thetas, etas, psi0, tsave, keys, method=EulerJump(dt=dt)
    ),
    'dsmesolve': lambda tsave, x=1.0: dq.dsmesolve(
        x * H, jump_ops, etas, psi0, tsave, keys, method=Rouchon1(dt=dt)
    ),
}


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('solver', solvers.keys())
def test_jit(solver):
    # `tsave` is traced, and not linearly spaced
    tsave = jnp.array([0.0, dt, 3 * dt])
    result = jax.jit(solvers[solver])(tsave)
    assert result.states.shape[:2] == (len(keys), len(tsave))


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('solver', solvers.keys())
def test_trajectory_independent_of_tsave(solver):
    # the noise of each step only depends on its index, so saving at more times must
    # not change the trajectory
    coarse = solvers[solver](jnp.array([0.0, 20 * dt]))
    fine = solvers[solver](jnp.linspace(0.0, 20 * dt, 21))
    assert jnp.allclose(coarse.final_state.to_jax(), fine.final_state.to_jax())
    assert jnp.array_equal(coarse.infos.nsteps, fine.infos.nsteps)


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize('solver', solvers.keys())
def test_chunks(monkeypatch, solver):
    # on GPU, an iteration of the loop is a chunk of steps if `tsave` allows it, the
    # CI runs on CPU so force it: the result and the gradient do not change
    tsave = jnp.array([0.0, 10 * dt, 30 * dt])

    def solve(x):
        result = solvers[solver](tsave, x)
        return dq.expect(dq.sigmaz(), result.states).real.sum(), result

    (_, expected), expected_grad = jax.value_and_grad(solve, has_aux=True)(1.0)
    monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
    jax.clear_caches()
    (_, result), grad = jax.value_and_grad(solve, has_aux=True)(1.0)
    jax.clear_caches()

    assert result.options.chunk_nsteps == 10
    assert jnp.array_equal(result.states.to_jax(), expected.states.to_jax())
    assert jnp.array_equal(result.infos.nsteps, expected.infos.nsteps)
    assert jnp.allclose(grad, expected_grad, rtol=1e-4)


@pytest.mark.run(order=TEST_SHORT)
def test_chunks_montecarlo(monkeypatch):
    monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
    method = JumpMonteCarlo(keys, EulerJump(dt=dt))
    tsave = jnp.array([0.0, 10 * dt])
    result = dq.mesolve(H, jump_ops, psi0, tsave, method=method)
    assert result.options.chunk_nsteps == 10


@pytest.mark.run(order=TEST_SHORT)
def test_chunk_nsteps(monkeypatch):
    method = EulerJump(dt=dt)
    chunk_nsteps = lambda ts: set_chunk_nsteps(Options(), ts, method).chunk_nsteps
    tsave = dt * np.array([0, 100, 300])
    monkeypatch.setattr(jax, 'default_backend', lambda: 'cpu')
    assert chunk_nsteps(tsave) == 1

    monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
    assert chunk_nsteps(tsave) == 100
    assert chunk_nsteps(dt * np.array([0, 10, 30])) == 10
    assert chunk_nsteps(dt * np.array([0, 10, 25])) == 1

    # inside `jax.jit`, only a traced `tsave` keeps one step per iteration
    seen = []
    jax.jit(lambda x: seen.extend([chunk_nsteps(tsave), chunk_nsteps(x)]))(tsave)
    assert seen == [100, 1]
