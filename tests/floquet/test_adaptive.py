import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.integrators.core.floquet_integrator import _diagonalize_unitary
from dynamiqs.method import Tsit5

from ..order import TEST_INSTANT, TEST_LONG
from ..systems import floquet_qubit


@pytest.mark.run(order=TEST_LONG)
class TestFloquet:
    def test_correctness(self, ysave_atol: float = 1e-5):
        method = Tsit5()
        tsave = floquet_qubit.tsave
        floquet_result = floquet_qubit.run(method)
        quasienergies = floquet_result.quasienergies
        true_modes = jax.vmap(floquet_qubit.state)(tsave).to_jax()
        true_quasienergies = floquet_qubit.true_quasienergies()
        # sort them appropriately for comparison
        idxs = jnp.argmin(
            jnp.abs(quasienergies - true_quasienergies[..., None]), axis=1
        )
        sorted_modes = floquet_result.modes[:, idxs].to_jax()
        assert jnp.allclose(quasienergies[idxs], true_quasienergies, atol=ysave_atol)
        assert jnp.allclose(true_modes, sorted_modes, atol=ysave_atol)

    def test_degenerate_modes_are_orthonormal(self):
        # resonant ladder: quasienergies cluster at 0 and at the zone edge π/T
        n, T = 4, 1.0
        key_1, key_2 = jax.random.split(jax.random.PRNGKey(42))
        _, R = jnp.linalg.eigh(dq.random.herm(key_1, (n, n)).to_jax())
        H0 = R @ jnp.diag(jnp.pi / T * jnp.arange(n)) @ R.mT.conj()
        V = dq.random.herm(key_2, (n, n))
        H = dq.constant(H0) + dq.modulated(
            lambda t: 1e-3 * jnp.cos(2 * jnp.pi * t / T), V
        )

        result = dq.floquet(H, T, jnp.array([0.0]))
        modes = result.modes.to_jax()[0, ..., 0].T
        U = dq.sepropagator(H, [0.0, T]).final_propagator.to_jax()
        evals = jnp.exp(-1j * result.quasienergies * T)
        assert jnp.allclose(modes.mT.conj() @ modes, jnp.eye(n), atol=1e-5)
        assert jnp.allclose(U @ modes, modes * evals, atol=1e-5)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize(
    'spectrum', ['plus_minus_one', 'opposite_pole', 'spread_out_eigenvector']
)
def test_diagonalize_unitary(spectrum):
    # dq.floquet cannot build exact eigenvalues, so the diagonalization is called
    # directly
    if spectrum == 'plus_minus_one':
        # sigmax has the eigenvalues ±1
        U = dq.sigmax().to_jax()
    else:
        if spectrum == 'opposite_pole':
            # e^{1i}U has an eigenphase next to π, so the rough eigenphases come from
            # the opposite pole; without their shift by π, the final pole falls on
            # the eigenphase a / 2
            key = jax.random.PRNGKey(42)
            _, R = jnp.linalg.eigh(dq.random.herm(key, (4, 4)).to_jax())
            a = jnp.pi - 1 - 1e-4
            phases = jnp.array([0.0, 0.2, a / 2, a])
        else:
            # each pole of e^{1i}U has an eigenphase next to it. The closer one has a
            # spread-out eigenvector: its Cayley transform has the smaller largest
            # entry but the larger norm, and only the other transform is accurate
            n = 80
            key_1, key_2 = jax.random.split(jax.random.PRNGKey(191))
            e_0 = jnp.eye(n)[0]
            M = dq.random.complex(key_1, (n, n))
            R, _ = jnp.linalg.qr(M.at[:, 0].set(e_0).at[:, 1].set(1 - e_0))
            phases = dq.random.real(key_2, (n,), min=-jnp.pi, max=jnp.pi)
            phases = phases.at[:2].set(jnp.array([-1 + 2e-6, jnp.pi - 1 + 1e-7]))
        U = (R * jnp.exp(1j * phases)) @ R.mT.conj()

    evals, evecs = _diagonalize_unitary(U)
    n = U.shape[-1]
    assert jnp.allclose(evecs.mT.conj() @ evecs, jnp.eye(n), atol=1e-5)
    assert jnp.allclose(U @ evecs, evecs * evals, atol=1e-5)
