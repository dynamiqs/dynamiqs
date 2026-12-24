import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.gradient import Forward
from dynamiqs.method import Expm, Tsit5

from ..integrator_tester import IntegratorTester
from ..order import TEST_INSTANT, TEST_LONG, TEST_SHORT
from ..systems import dense_odriven_cavity, dia_odriven_cavity

# the drive of these systems connects neighbouring diagonal elements of the Hamiltonian:
# a wrong phase on it changes the solution


class TestInteractionPicture(IntegratorTester):
    @pytest.mark.run(order=TEST_LONG)
    def test_correctness(self):
        self._test_correctness(
            dense_odriven_cavity,
            Tsit5(),
            assume_hermitian=False,
            interaction_picture=True,
        )

    @pytest.mark.run(order=TEST_LONG)
    def test_gradient(self):
        system = dense_odriven_cavity
        self._test_gradient(system, Tsit5(), Forward(), interaction_picture=True)

    @pytest.mark.run(order=TEST_LONG)
    def test_final_state(self):
        system = dia_odriven_cavity
        result = system.run(Tsit5(), save_states=False, interaction_picture=True)

        true_state = system.state(system.tsave[-1])
        assert jnp.linalg.norm(true_state.to_jax() - result.states.to_jax()) <= 1e-3
        true_Esave = system.expects(system.tsave)
        assert jnp.allclose(true_Esave, result.expects, rtol=1e-3, atol=1e-4)

        # the diagonal of the Hamiltonian sets the step size without the option
        nsteps = system.run(Tsit5(), save_states=False).infos.nsteps
        assert 2 * result.infos.nsteps < nsteps

    @pytest.mark.run(order=TEST_SHORT)
    @pytest.mark.parametrize('layout', [dq.dense, dq.dia])
    def test_composite(self, layout):
        def solve(composite):
            a, b = dq.destroy(4, 3, layout=layout, composite=composite)
            H = 5.0 * a.dag() @ a + b.dag() @ b + 0.5 * (a @ b.dag() + a.dag() @ b)
            H += dq.modulated(jnp.cos, a + a.dag())
            psi0 = dq.fock((4, 3), (1, 0))
            kwargs = {'exp_ops': [b.dag() @ b], 'interaction_picture': True}
            return dq.mesolve(H, [0.5 * a, b], psi0, [0.0, 0.5, 1.0], **kwargs)

        result, expected = solve(True), solve(False)
        assert jnp.allclose(result.states.to_jax(), expected.states.to_jax(), atol=1e-5)
        assert jnp.allclose(result.expects, expected.expects, atol=1e-5)

    @pytest.mark.run(order=TEST_INSTANT)
    @pytest.mark.parametrize(
        'kwargs',
        [{'method': Expm()}, {'vectorized': True}],
        ids=['method', 'vectorized'],
    )
    def test_not_supported(self, kwargs):
        H, L, psi0 = dq.number(4), dq.destroy(4), dq.fock(4, 0)
        with pytest.raises(ValueError, match='interaction_picture=True'):
            dq.mesolve(H, [L], psi0, [0.0, 1.0], interaction_picture=True, **kwargs)
