import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.gradient import BackwardCheckpointed, Direct, Forward
from dynamiqs.integrators.core import diffrax_integrator
from dynamiqs.method import Expm, Kvaerno5, Tsit5

from ..integrator_tester import GRADIENT_MAX_STEPS, IntegratorTester
from ..order import TEST_LONG
from ..systems import (
    dense_nojump_cavity,
    dense_ocavity,
    dia_nojump_cavity,
    dia_ocavity,
    otdqubit,
)

# we only test Tsit5 to keep the unit test suite fast, and Kvaerno5 for the vector
# field used by implicit methods


@pytest.mark.run(order=TEST_LONG)
class TestMESolveAdaptive(IntegratorTester):
    @pytest.mark.parametrize('system', [dense_ocavity, dia_ocavity, otdqubit])
    @pytest.mark.parametrize(
        ('vectorized', 'assume_hermitian'),
        [(True, True), (False, True), (False, False)],
    )
    def test_correctness(self, system, vectorized, assume_hermitian):
        self._test_correctness(
            system, Tsit5(), vectorized=vectorized, assume_hermitian=assume_hermitian
        )

    @pytest.mark.parametrize('system', [dense_ocavity, dia_ocavity, otdqubit])
    @pytest.mark.parametrize('gradient', [Direct(), BackwardCheckpointed(), Forward()])
    def test_gradient(self, system, gradient):
        self._test_gradient(system, Tsit5(max_steps=GRADIENT_MAX_STEPS), gradient)

    # otdqubit: the time-dependent drive makes Kvaerno5's root find fail on some steps
    @pytest.mark.parametrize('system', [dense_ocavity, otdqubit])
    def test_correctness_implicit(self, system):
        self._test_correctness(system, Kvaerno5())

    def test_correctness_no_jump_ops(self):
        self._test_correctness(dense_nojump_cavity, Tsit5())


@pytest.mark.run(order=TEST_LONG)
class TestMESolveAdaptiveGPUPaths(IntegratorTester):
    # on GPU, the Runge-Kutta stages are unrolled and the DIA Lindbladian is fused:
    # CI runs on CPU, so these tests force both
    @pytest.fixture(autouse=True)
    def gpu_paths(self, monkeypatch):
        monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
        jax.clear_caches()
        yield
        jax.clear_caches()

    @pytest.mark.parametrize('system', [dense_ocavity, dia_ocavity])
    def test_correctness(self, system):
        self._test_correctness(system, Tsit5())

    def test_gradient(self):
        # forward mode is covered by tests/core/test_unrolled_solvers.py
        self._test_gradient(dia_ocavity, Tsit5(), BackwardCheckpointed())

    def test_correctness_implicit(self):
        self._test_correctness(dia_ocavity, Kvaerno5())

    def test_correctness_no_jump_ops(self):
        self._test_correctness(dia_nojump_cavity, Tsit5())


@pytest.mark.run(order=TEST_LONG)
class TestMESolveAdaptiveRealMatmul(IntegratorTester):
    # on CPU, large dense matrices are multiplied as real ones: these tests force it for
    # small ones
    @pytest.fixture(autouse=True)
    def real_matmul(self, monkeypatch):
        calls = []
        real_matmul = diffrax_integrator._real_matmul

        def spy(*args):
            calls.append(None)
            return real_matmul(*args)

        monkeypatch.setattr(diffrax_integrator, '_real_matmul', spy)
        monkeypatch.setattr(diffrax_integrator, '_MIN_DIMENSION_REAL_MATMUL', 1)
        monkeypatch.setattr(jax, 'default_backend', lambda: 'cpu')
        jax.clear_caches()
        yield
        jax.clear_caches()
        assert calls  # the solve took this path

    def test_correctness(self):
        self._test_correctness(dense_ocavity, Tsit5())

    @pytest.mark.parametrize('gradient', [BackwardCheckpointed(), Forward()])
    def test_gradient(self, gradient):
        self._test_gradient(dense_ocavity, Tsit5(), gradient)

    def test_incompatible_dims(self):
        a = dq.destroy(4, layout=dq.dense)
        rho0 = dq.fock_dm((2, 2), (0, 0))
        with pytest.raises(ValueError, match='incompatible Hilbert space dimensions'):
            dq.mesolve(a.dag() @ a, [a], rho0, jnp.linspace(0.0, 1.0, 2))


explicit_steps_overflow = pytest.mark.xfail(
    reason='explicit steps outside of the stability region amplify the cotangent of '
    'the empty fast components of the state until it overflows; an XPASS means the '
    'steps are now stable for the backward pass: remove the section "NaN gradients in '
    'reverse mode" of the documentation and the warnings of `dq.gradient`',
    raises=AssertionError,
    strict=True,
)


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize(
    'method',
    [pytest.param(Tsit5(), marks=explicit_steps_overflow), Expm()],
    ids=['explicit', 'expm'],
)
def test_reverse_mode_empty_fast_components(method):
    # Kerr oscillator starting in (|0> + |1>) / sqrt(2): Tsit5 only takes 8 steps,
    # because the higher levels, whose coherences oscillate fast, stay empty
    n, kappa, delta, t = 16, 0.09, 0.1, 20.0
    a = dq.destroy(n)
    psi0 = dq.unit(dq.fock(n, 0) + dq.fock(n, 1))

    def quadrature(delta):
        H = delta * a.dag() @ a - 0.5 * a.dag() @ a.dag() @ a @ a
        jump_ops = [jnp.sqrt(kappa) * a]
        result = dq.mesolve(H, jump_ops, psi0, [0.0, t], method=method)
        return dq.expect(a, result.final_state).real

    # Re(<a>(t)) = cos(delta t) exp(-kappa t / 2) / 2
    expected = -0.5 * t * jnp.sin(delta * t) * jnp.exp(-0.5 * kappa * t)
    assert jnp.allclose(jax.grad(quadrature)(delta), expected, rtol=1e-3)
