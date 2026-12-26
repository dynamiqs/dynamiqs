import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import optimistix as optx
import pytest

import dynamiqs as dq
from dynamiqs.method import EulerJump, Event, Rouchon2

from ..order import TEST_INSTANT, TEST_LONG, TEST_SHORT
from ..stochastic_tester import StochasticTester, trajectory_norms
from ..systems import (
    backaction_qubit,
    damped_oscillator,
    decay_qubit,
    protected_subspace,
    qnd_qubit,
)

DT = 1e-3


def _event(smart_sampling: bool) -> Event:
    # same root finder setup as the other jssesolve tests
    root_finder = optx.Newton(1e-4, 1e-4, jtu.Partial(optx.rms_norm))
    return Event(root_finder=root_finder, smart_sampling=smart_sampling)


_METHODS = [EulerJump(dt=DT), _event(False), _event(True)]


@pytest.mark.run(order=TEST_LONG)
class TestJSSESolve(StochasticTester):
    SOLVER = 'jsse'

    @pytest.mark.parametrize('method', _METHODS)
    def test_convergence(self, method):
        self._test_convergence(damped_oscillator, method)

    @pytest.mark.parametrize('method', _METHODS)
    def test_no_backaction(self, method):
        self._test_no_backaction(protected_subspace, method)

    @pytest.mark.parametrize('method', _METHODS)
    def test_statistics(self, method):
        self._test_jump_statistics(qnd_qubit, method)

    @pytest.mark.parametrize('method', _METHODS)
    def test_bernoulli_statistics(self, method):
        self._test_bernoulli_statistics(decay_qubit, method)

    @pytest.mark.parametrize('method', _METHODS)
    def test_backaction_is_detected(self, method):
        self._test_backaction_is_detected(backaction_qubit, method)

    @pytest.mark.parametrize('method', _METHODS)
    def test_reject_wrong_rate(self, method):
        self._test_reject_wrong_rate(qnd_qubit, method)


@pytest.mark.run(order=TEST_INSTANT)
def test_event_unsupported_noclick_method():
    # an adaptive `Rouchon2` must not be reported as a fixed step size method
    with pytest.raises(TypeError, match='but has type `Rouchon2`'):
        Event(noclick_method=Rouchon2(), dtmax=1e-2)


@pytest.mark.run(order=TEST_LONG)
def test_euler_jump_driven_qubit():
    # Driven qubit decaying from |g>: the no-click evolution changes <LdL>, and the
    # click probability is exactly zero at t=0.
    def solve(omega, gradient=None):
        H = 0.5 * omega * dq.sigmax()
        tsave = jnp.linspace(0.0, 1.0, 11)
        keys = jax.random.split(jax.random.key(0), 4)
        return dq.jssesolve(
            H,
            [dq.sigmam()],
            dq.ground(),
            tsave,
            keys,
            exp_ops=[dq.sigmaz()],
            method=EulerJump(dt=1e-2),
            gradient=gradient,
        )

    def mean_sz(omega, gradient=None):
        return solve(omega, gradient).expects[:, 0, -1].real.mean()

    assert jnp.allclose(trajectory_norms(solve(3.0)), 1.0, atol=1e-5)
    forward_grad = jax.jacfwd(mean_sz)(3.0, dq.gradient.Forward())
    assert jnp.allclose(jax.grad(mean_sz)(3.0), forward_grad, rtol=1e-4)


@pytest.mark.run(order=TEST_LONG)
def test_event_final_state_normalized():
    a = dq.destroy(6)
    H = 0.5 * (a + a.dag())
    psi0 = dq.basis(6, 0)
    tsave = jnp.linspace(0.0, 2.0, 2)
    keys = jax.random.split(jax.random.key(42), 8)

    res = dq.jssesolve(
        H, [a], psi0, tsave, keys=keys, method=_event(False), save_states=False
    )
    assert jnp.allclose(res.final_state.norm(), 1.0, atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_event_click_before_discontinuity():
    # The drive jumps at every save time, and clicks fall in the steps that end just
    # before a jump. Every state must be saved. The jump operator is proportional to the
    # identity, so a click does not change the state: every trajectory must be exact.
    tsave = jnp.linspace(0.0, 2.0, 21)
    values = 2 * jnp.cos(jnp.arange(20.0))
    H = dq.pwc(tsave, values, dq.sigmax())
    keys = jax.random.split(jax.random.key(0), 100)
    method = dq.method.Event(dtmax=0.02)

    result = dq.jssesolve(
        H, [2.0 * dq.eye(2)], dq.fock(2, 0), tsave, keys, method=method
    )

    theta = jnp.concatenate([jnp.zeros(1), jnp.cumsum(values * jnp.diff(tsave))])
    expected = jnp.stack([jnp.cos(theta), -1j * jnp.sin(theta)], axis=-1)[..., None]
    assert jnp.allclose(result.states.to_jax(), expected, atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_event_click_before_jump_operators_swap():
    # Two jump operators swap at t = 1, a save time. A click in the step that ends just
    # before must use the first one: the second one is still zero. Both are
    # proportional to the identity: every trajectory must be exact.
    tsave = jnp.linspace(0.0, 2.0, 11)
    L1 = dq.constant(2.0 * dq.eye(2)).clip(0.0, 1.0)
    L2 = dq.constant(1e-3 * dq.eye(2)).clip(1.0, 2.0)
    keys = jax.random.split(jax.random.key(0), 100)
    method = dq.method.Event(dtmax=0.05)

    result = dq.jssesolve(
        0.7 * dq.sigmax(), [L1, L2], dq.fock(2, 0), tsave, keys, method=method
    )

    theta = 0.7 * tsave
    expected = jnp.stack([jnp.cos(theta), -1j * jnp.sin(theta)], axis=-1)[..., None]
    assert jnp.allclose(result.states.to_jax(), expected, atol=1e-5)
    assert jnp.nanmax(result.clicktimes[:, 0]) <= 1.0
    assert jnp.all(result.nclicks[:, 1] == 0)
