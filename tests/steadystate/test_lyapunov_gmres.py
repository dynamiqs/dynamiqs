from functools import partial

import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.gradient import Implicit
from dynamiqs.method import LyapunovGMRES

from ..order import TEST_INSTANT, TEST_LONG
from ..systems import dense_thermal_cavity, dia_thermal_cavity
from ..systems.steady_state_system import DrivenOCavity


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize('system', [dense_thermal_cavity, dia_thermal_cavity])
def test_correctness(system):
    result = system.run(LyapunovGMRES())

    assert result.infos.converged
    assert jnp.allclose(result.state.to_jax(), system.state().to_jax(), atol=1e-3)
    assert jnp.allclose(result.expects.real, system.expect(), rtol=1e-3, atol=1e-4)


@pytest.mark.run(order=TEST_LONG)
def test_frequency_units():
    # rescaling every rate leaves the steady state unchanged
    system, scale = dense_thermal_cavity, 1e-6
    delta, eps, kappa, nth = system.params_default
    params = system.Params(scale * delta, scale * eps, scale * kappa, nth)

    def expects(params):
        result = system.run(LyapunovGMRES(), params=params)
        return result.expects.real, result.infos.converged

    grads, converged = jax.jacrev(expects, has_aux=True)(params)

    assert converged
    assert jnp.allclose(expects(params)[0], system.expect(), rtol=1e-3, atol=1e-4)
    expected = system.grads_expect()
    allclose = partial(jnp.allclose, rtol=1e-3, atol=1e-4)
    assert allclose(scale * grads.delta, expected.delta)
    assert allclose(scale * grads.eps, expected.eps)
    assert allclose(scale * grads.kappa, expected.kappa)


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize(
    ('system', 'jax_jac'),
    [
        (dense_thermal_cavity, jax.jacrev),
        (dia_thermal_cavity, jax.jacrev),
        (dense_thermal_cavity, jax.jacfwd),
    ],
    ids=['dense-rev', 'dia-rev', 'dense-fwd'],
)
def test_gradient(system, jax_jac):
    def expects(params):
        method = LyapunovGMRES()
        return system.run(method, gradient=Implicit(), params=params).expects.real

    grads = jax_jac(expects)(system.params_default)

    allclose = partial(jnp.allclose, rtol=1e-3, atol=1e-4)
    assert all(jax.tree.leaves(jax.tree.map(allclose, grads, system.grads_expect())))


@pytest.mark.run(order=TEST_LONG)
def test_gradient_small_cotangent():
    scale = 1e-14

    def loss(params):
        result = dense_thermal_cavity.run(LyapunovGMRES(), params=params)
        return scale * result.expects[2].real

    grads = jax.grad(loss)(dense_thermal_cavity.params_default)

    expected = dense_thermal_cavity.grads_expect().delta[2]
    assert jnp.allclose(grads.delta / scale, expected, rtol=1e-3)


@pytest.mark.run(order=TEST_LONG)
def test_gradient_slow_mode():
    # a fast qubit next to a slow one, whose <sz> = (p - 1) / (p + 1): the cotangent
    # solution is 1 / gamma times larger than its right-hand side
    gamma = 1e-4
    identity = dq.eye(2)
    H = dq.tensor(dq.sigmax(), identity)
    sm = dq.tensor(identity, dq.sigmam())
    sz = dq.tensor(identity, dq.sigmaz())

    def loss(p):
        Ls = [
            dq.tensor(dq.sigmam(), identity),
            jnp.sqrt(gamma) * sm,
            jnp.sqrt(gamma * p) * sm.dag(),
        ]
        result = dq.steadystate(H, Ls, exp_ops=[sz], method=LyapunovGMRES())
        return result.expects[0].real

    assert jnp.allclose(jax.grad(loss)(0.5), 2 / 1.5**2, rtol=1e-2)


@pytest.mark.run(order=TEST_LONG)
def test_gradient_unresolved_slow_mode():
    # the bit-flip rate of this dissipative cat is too small for single precision, so
    # round-off dominates the cotangent solution of an observable that flips
    a = dq.destroy(20)
    Ls = [a @ a - 4 * dq.eye(20), jnp.sqrt(1e-3) * a]

    def loss(eps):
        H = 1j * eps * (a - a.dag())
        result = dq.steadystate(H, Ls, exp_ops=[a + a.dag()], method=LyapunovGMRES())
        return result.expects[0].real, result.infos.converged

    grad, converged = jax.grad(loss, has_aux=True)(0.0)

    assert converged
    assert jnp.isnan(grad)


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize('jax_jac', [jax.grad, jax.jacfwd], ids=['rev', 'fwd'])
def test_not_converged_gradient(jax_jac):
    # at p = 1 the steady state is the initial guess I/n, so only the derivative solve
    # has work to do
    a = dq.destroy(8)
    H = a.dag() @ a + 0.4 * (a + a.dag())
    method = LyapunovGMRES(krylov_size=2, recycling=0, max_iter=1)

    def loss(p):
        Ls = [a, jnp.sqrt(p) * a.dag()]
        result = dq.steadystate(H, Ls, exp_ops=[a.dag() @ a], method=method)
        return result.expects[0].real, result.infos.converged

    grad, converged = jax_jac(loss, has_aux=True)(1.0)

    assert converged
    assert jnp.isnan(grad)


@pytest.mark.run(order=TEST_LONG)
def test_not_converged():
    max_iter = 1
    method = LyapunovGMRES(krylov_size=2, recycling=0, max_iter=max_iter)

    result = dense_thermal_cavity.run(method)

    assert not result.infos.converged
    assert result.infos.niter == max_iter


@pytest.mark.run(order=TEST_LONG)
def test_correctness_dark_state():
    # a decaying qubit rotated by theta about y: its steady state is dark and an
    # eigenstate of H, with <sz> = -cos(theta)
    def loss(theta):
        U = jnp.cos(theta / 2) * dq.eye(2) - 1j * jnp.sin(theta / 2) * dq.sigmay()
        H = U @ dq.sigmaz() @ U.dag()
        Ls = [U @ dq.sigmam() @ U.dag()]
        result = dq.steadystate(H, Ls, exp_ops=[dq.sigmaz()], method=LyapunovGMRES())
        return result.expects[0].real, result.infos.converged

    (value, converged), grad = jax.value_and_grad(loss, has_aux=True)(1.0)

    assert converged
    assert jnp.allclose(value, -jnp.cos(1.0), atol=1e-4)
    assert jnp.allclose(grad, jnp.sin(1.0), rtol=1e-3)


@pytest.mark.run(order=TEST_LONG)
def test_correctness_exceptional_point():
    # Hnh is not diagonalizable for eps = 1/4, and <sz> = -1 / (1 + 8 eps^2)
    def loss(eps):
        H, Ls = eps * dq.sigmax(), [dq.sigmam()]
        result = dq.steadystate(H, Ls, exp_ops=[dq.sigmaz()], method=LyapunovGMRES())
        return result.expects[0].real, result.infos.converged

    (value, converged), grad = jax.value_and_grad(loss, has_aux=True)(0.25)

    assert converged
    assert jnp.allclose(value, -2 / 3, rtol=1e-3)
    assert jnp.allclose(grad, 16 / 9, rtol=1e-3)


@pytest.mark.run(order=TEST_LONG)
def test_correctness_non_normal():
    # the eigenvectors of Hnh have a condition number of 1e4
    system = DrivenOCavity(n=16, eps=0.5, delta=0.0, kappa=1.0, layout=dq.dense)

    def loss(params):
        result = system.run(LyapunovGMRES(), params=params)
        return system.loss_state(result.state), result

    grads, result = jax.grad(loss, has_aux=True)(system.params_default)

    assert result.infos.converged
    expected = system.steady_state().to_jax()
    assert jnp.allclose(result.state.to_jax(), expected, atol=1e-3)
    allclose = partial(jnp.allclose, rtol=1e-3, atol=1e-4)
    grads_match = jax.tree.map(allclose, grads, system.steady_grads_state())
    assert all(jax.tree.leaves(grads_match))


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'krylov_size': 1}, 'Argument `krylov_size` must be an integer >= 2'),
        ({'recycling': -1}, 'Argument `recycling` must be an integer >= 0'),
        ({'max_iter': 0}, 'Argument `max_iter` must be an integer >= 1'),
    ],
    ids=['krylov_size', 'recycling', 'max_iter'],
)
def test_invalid_args(kwargs, match):
    with pytest.raises(ValueError, match=match):
        LyapunovGMRES(**kwargs)
