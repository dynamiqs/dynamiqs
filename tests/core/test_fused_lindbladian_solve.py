import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.integrators.core import diffrax_integrator

from ..order import TEST_LONG, TEST_SHORT


def _final_state():
    # a driven, damped cavity, all its operators in DIA format
    a = dq.destroy(12)
    H = a.dag() @ a + dq.modulated(lambda t: 0.8 * jnp.cos(3.0 * t), a + a.dag())
    result = dq.mesolve(
        H,
        [0.5 * a, 0.2 * a.dag() @ a],
        dq.fock(12, 0),
        jnp.linspace(0.0, 2.0, 5),
        progress_meter=False,
    )
    return result.final_state.to_jax(), result.infos.nsteps


@pytest.mark.run(order=TEST_LONG)
def test_fused_lindbladian_in_mesolve(monkeypatch):
    # at this size, mesolve fuses the DIA Lindbladian on GPU only, so CI forces it here
    reference, reference_steps = _final_state()
    calls = []
    fused_terms = diffrax_integrator.lindbladian_sparsedia_terms

    def spy(*args):
        calls.append(None)
        return fused_terms(*args)

    monkeypatch.setattr(diffrax_integrator, 'lindbladian_sparsedia_terms', spy)
    monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
    jax.clear_caches()
    fused, steps = _final_state()
    assert calls  # the solve took the fused path
    assert steps == reference_steps
    assert jnp.allclose(fused, reference, atol=1e-5)  # single precision
    assert jnp.array_equal(fused, fused.mT.conj())  # exactly Hermitian


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('n', 'threads', 'fused'), [(159, 16, False), (160, 16, True), (160, 1, False)]
)
def test_fused_lindbladian_on_cpu(monkeypatch, n, threads, fused):
    # on CPU, mesolve fuses the DIA Lindbladian from n = 160 with several threads
    # (traced only)
    calls = []
    fused_terms = diffrax_integrator.lindbladian_sparsedia_terms

    def spy(*args):
        calls.append(None)
        return fused_terms(*args)

    monkeypatch.setattr(diffrax_integrator, 'lindbladian_sparsedia_terms', spy)
    monkeypatch.setattr(jax, 'default_backend', lambda: 'cpu')
    monkeypatch.setattr(diffrax_integrator, '_cpu_threads', lambda: threads)
    jax.clear_caches()
    a = dq.destroy(n)
    tsave = jnp.linspace(0.0, 1.0, 2)
    solve = lambda: dq.mesolve(a.dag() @ a, [a], dq.fock(n, 0), tsave)
    jax.eval_shape(solve)
    assert bool(calls) == fused


@pytest.mark.run(order=TEST_SHORT)
def test_fused_lindbladian_with_many_shifts_on_cpu(monkeypatch):
    n = 40
    a = dq.destroy(n)
    L = sum(a.powm(k) + a.dag().powm(k) for k in (1, 2, 3))

    def solve(T, kappa):
        tsave = T * jnp.linspace(0.0, 1.0, 2)
        result = dq.mesolve(a + a.dag(), [kappa * L], dq.fock(n, 0), tsave)
        return result.final_state.to_jax()

    reference = solve(0.1, 0.01)  # at this size, computed with the operator products
    monkeypatch.setattr(jax, 'default_backend', lambda: 'cpu')
    monkeypatch.setattr(diffrax_integrator, '_cpu_threads', lambda: 16)
    monkeypatch.setattr(diffrax_integrator, '_MIN_DIMENSION_FUSED_ON_CPU', 0)
    jax.clear_caches()

    # The weights of the fused sum, one n x n array per pair of diagonals of a jump
    # operator, are not stored during the solve: it takes the memory of about 17 states,
    # and of 53 if XLA moves the weights out of the solver loop.
    compiled = jax.jit(solve).lower(0.1, 0.01).compile()
    stats = compiled.memory_analysis()
    assert stats.temp_size_in_bytes < 30 * reference.nbytes
    assert jnp.allclose(compiled(0.1, 0.01), reference, atol=1e-5)

    # a solve with a NaN save time does not change the other solves of its batch
    batch = jax.vmap(solve, (0, None))(jnp.array([0.1, jnp.nan]), 0.01)
    assert jnp.allclose(batch[0], reference, atol=1e-5)
