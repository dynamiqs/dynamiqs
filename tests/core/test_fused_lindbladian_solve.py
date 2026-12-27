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
    ('n', 'threads', 'gradient', 'fused'),
    [
        (159, 16, None, False),
        (160, 16, None, True),
        (160, 1, None, False),
        (160, 16, dq.gradient.HigherOrder(), False),
        (160, 16, dq.gradient.Direct(), False),
    ],
    ids=['small', 'fused', 'one-thread', 'HigherOrder', 'Direct'],
)
def test_fused_lindbladian_on_cpu(monkeypatch, n, threads, gradient, fused):
    # on CPU, mesolve fuses the DIA Lindbladian from n = 160 with several threads,
    # except with the gradients that allow second derivatives (traced only)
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
    solve = lambda: dq.mesolve(
        a.dag() @ a, [a], dq.fock(n, 0), tsave, gradient=gradient
    )
    jax.eval_shape(solve)
    assert bool(calls) == fused
