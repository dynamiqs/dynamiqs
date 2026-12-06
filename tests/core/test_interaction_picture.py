import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.gradient import Forward
from dynamiqs.method import Expm, Tsit5

from ..integrator_tester import IntegratorTester
from ..order import TEST_INSTANT, TEST_LONG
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
