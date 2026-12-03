import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import optimistix as optx
import pytest

import dynamiqs as dq
from dynamiqs.method import EulerJump, Event, Rouchon2

from ..order import TEST_INSTANT, TEST_LONG
from ..stochastic_tester import StochasticTester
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


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('smart_sampling', [False, True])
def test_event_final_state_normalized(smart_sampling):
    a = dq.destroy(6)
    H = 0.5 * (a + a.dag())
    psi0 = dq.basis(6, 0)
    tsave = jnp.linspace(0.0, 2.0, 2)
    keys = jax.random.split(jax.random.key(42), 8)
    n_op = a.dag() @ a

    res = dq.jssesolve(
        H,
        [a],
        psi0,
        tsave,
        keys=keys,
        exp_ops=[n_op],
        method=_event(smart_sampling),
        save_states=False,
    )
    assert res.states is not None
    assert res.expects is not None
    norms = res.final_state.norm()
    assert jnp.allclose(norms, 1.0, atol=1e-5)
    assert jnp.allclose(res.states.norm(), 1.0, atol=1e-5)
    n_final = dq.expect(n_op, res.final_state).real
    assert jnp.allclose(n_final, res.expects[:, 0, -1].real, atol=1e-4)
