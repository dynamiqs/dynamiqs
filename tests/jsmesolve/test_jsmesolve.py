import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.method import EulerJump

from ..order import TEST_LONG
from ..stochastic_tester import StochasticTester
from ..systems import (
    backaction_qubit,
    damped_oscillator,
    decay_qubit,
    protected_subspace,
    qnd_qubit,
)

DT = 1e-3
_METHODS = [EulerJump(dt=DT)]


@pytest.mark.run(order=TEST_LONG)
class TestJSMESolve(StochasticTester):
    SOLVER = 'jsme'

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


@pytest.mark.run(order=TEST_LONG)
def test_euler_jump_gradient_from_ground():
    # the click probability is exactly zero at t=0 when starting from |g>
    def mean_sz(omega, gradient=None):
        res = dq.jsmesolve(
            0.5 * omega * dq.sigmax(),
            [dq.sigmam()],
            thetas=[0.0],
            etas=[1.0],
            rho0=dq.ground(),
            tsave=jnp.linspace(0.0, 1.0, 11),
            keys=jax.random.split(jax.random.key(0), 4),
            exp_ops=[dq.sigmaz()],
            method=EulerJump(dt=1e-2),
            gradient=gradient,
        )
        return res.expects[:, 0, -1].real.mean()

    forward_grad = jax.jacfwd(mean_sz)(3.0, dq.gradient.Forward())
    assert jnp.allclose(jax.grad(mean_sz)(3.0), forward_grad, rtol=1e-4)
