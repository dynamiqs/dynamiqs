import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dynamiqs as dq

from ..order import TEST_LONG


def rand_mesolve_args(n, nH, nLs, npsi0, nEs):
    nkeys = len(nLs) + 3
    kH, *kLs, kpsi0, kEs = jax.random.split(jax.random.PRNGKey(42), nkeys)
    H = dq.random.operator(kH, n, batch=nH)
    Ls = [dq.random.operator(kL, n, batch=nL) for kL, nL in zip(kLs, nLs, strict=True)]
    psi0 = dq.random.ket(kpsi0, n, batch=npsi0)
    Es = dq.random.operator(kEs, n, hermitian=False, batch=nEs)
    return H, Ls, psi0, Es


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize('nH', [(), (3,), (3, 4)])
@pytest.mark.parametrize('npsi0', [(), (5,)])
@pytest.mark.parametrize('nL1', [(), (7, 8)])
@pytest.mark.parametrize('nL2', [(), (9,)])
def test_cartesian_batching(nH, npsi0, nL1, nL2):
    n = 2
    nLs = [nL1, nL2]
    nEs = 10
    ntsave = 11

    # run mesolve
    H, Ls, psi0, Es = rand_mesolve_args(n, nH, nLs, npsi0, nEs)
    tsave = jnp.linspace(0, 0.01, ntsave)
    result = dq.mesolve(H, Ls, psi0, tsave, exp_ops=Es)

    # check result shape
    assert result.states.shape == (*nH, *nL1, *nL2, *npsi0, ntsave, n, n)
    assert result.expects.shape == (*nH, *nL1, *nL2, *npsi0, nEs, ntsave)


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize(
    ('cartesian_batching', 'nH', 'nL', 'npsi0'),
    [(True, (2,), (3,), (4,)), (False, (3, 1), (), (4,))],
)
def test_lowrank_batching(cartesian_batching, nH, nL, npsi0):
    n, rank = 4, 2
    nEs = 2
    ntsave = 11

    # run mesolve
    H, Ls, psi0, Es = rand_mesolve_args(n, nH, [nL], npsi0, nEs)
    tsave = jnp.linspace(0, 0.01, ntsave)
    method = dq.method.LowRank(rank=rank, key=jax.random.PRNGKey(0))
    result = dq.mesolve(
        H,
        Ls,
        psi0,
        tsave,
        exp_ops=Es,
        method=method,
        cartesian_batching=cartesian_batching,
    )

    # check result shape
    if cartesian_batching:
        bshape = (*nH, *nL, *npsi0)
    else:
        bshape = jnp.broadcast_shapes(nH, nL, npsi0)
    assert result.lowrank_states.shape == (*bshape, ntsave, n, rank)
    assert result.states.shape == (*bshape, ntsave, n, n)
    assert result.expects.shape == (*bshape, nEs, ntsave)


@pytest.mark.run(order=TEST_LONG)
def test_composite_batching():
    # only the coefficient of the composite H is batched, not its factors
    a, I = dq.destroy(2), dq.eye(2)
    omegas = jnp.linspace(0.0, 1.0, 3)[:, None, None]
    H = omegas * dq.tensor(a.dag() @ a, I, composite=True)
    L = dq.tensor(I, a, composite=True)
    psi0 = dq.tensor(dq.fock(2, 1), dq.fock(2, 1))
    ntsave = 11

    tsave = jnp.linspace(0, 0.01, ntsave)
    result = dq.mesolve(H, [L], psi0, tsave)

    assert result.states.shape == (3, ntsave, 4, 4)


# H has fixed shape (3, 4, n, n) for the next test case, we test a broad ensemble of
# compatible broadcastable shape
@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize('nL1', [(), (5, 1, 4)])
@pytest.mark.parametrize('npsi0', [(), (1,), (4,), (3, 1), (3, 4), (5, 1, 4)])
def test_flat_batching(nL1, npsi0):
    n = 2
    nH = (3, 4)
    nLs = [nL1, ()]
    nEs = 6
    ntsave = 11

    # run mesolve
    H, Ls, psi0, Es = rand_mesolve_args(n, nH, nLs, npsi0, nEs)
    tsave = jnp.linspace(0, 0.01, ntsave)
    result = dq.mesolve(H, Ls, psi0, tsave, exp_ops=Es, cartesian_batching=False)

    # check result shape
    broadcast_shape = jnp.broadcast_shapes(nH, nL1, npsi0)
    assert result.states.shape == (*broadcast_shape, ntsave, n, n)
    assert result.expects.shape == (*broadcast_shape, nEs, ntsave)


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize(
    ('nH', 'nL2', 'npsi0'), [((3,), (3,), (3,)), ((), (3,), ()), ((2, 1), (), (3,))]
)
def test_flat_batching_values(nH, nL2, npsi0):
    # flat batching, with unbatched or partially batched inputs (the first jump
    # operator always unbatched), gives the same results as solving each batch element
    # on its own
    H, (L1, L2), psi0, Es = rand_mesolve_args(4, nH, [(), nL2], npsi0, 2)
    tsave = jnp.linspace(0, 0.1, 5)
    result = dq.mesolve(H, [L1, L2], psi0, tsave, exp_ops=Es, cartesian_batching=False)
    for index in np.ndindex(jnp.broadcast_shapes(nH, nL2, npsi0)):
        expected = dq.mesolve(
            _element(H, nH, index),
            [L1, _element(L2, nL2, index)],
            _element(psi0, npsi0, index),
            tsave,
            exp_ops=Es,
        )
        assert jnp.allclose(result.states[index].to_jax(), expected.states.to_jax())
        assert jnp.allclose(result.expects[index], expected.expects)


def _element(x, shape, index):
    # the inputs of batch element `index` of a flat batch, with broadcasting
    if len(shape) == 0:
        return x
    return x[
        tuple(
            i if d > 1 else 0 for i, d in zip(index[-len(shape) :], shape, strict=True)
        )
    ]


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.parametrize(
    'kwargs',
    [{'method': dq.method.Expm()}, {'vectorized': True}],
    ids=['expm', 'vectorized'],
)
def test_vectorized_final_state(kwargs):
    # with save_states=False, the final state skips `save()`, which unvectorizes states
    H = dq.tensor(dq.sigmax(), dq.eye(3))
    jump_ops = [dq.tensor(dq.eye(2), dq.destroy(3))]
    rho0 = dq.tensor(dq.fock_dm(2, 0), dq.fock_dm(3, 1))
    result = dq.mesolve(H, jump_ops, rho0, [0, 0.1], save_states=False, **kwargs)
    assert result.final_state.shape == rho0.shape
    assert result.final_state.dims == rho0.dims


@pytest.mark.run(order=TEST_LONG)
def test_batching_boris():
    n = 9
    a = dq.destroy(n)

    # first modulated operator (1, 5, 9, 9)
    omega1 = jnp.linspace(0, 1, 5)[None, :]
    f = lambda t: jnp.cos(omega1 * t)
    H1 = dq.modulated(f, a + a.dag())

    # second modulated operator 2 (7, 1, 9, 9)
    omega2 = jnp.linspace(0, 1, 7)[:, None]
    f = lambda t: jnp.cos(omega2 * t)
    H2 = dq.modulated(f, 1j * a - 1j * a.dag())

    # Hamiltonian
    H = H1 + H2

    rho0 = dq.fock_dm(n, range(3))  # (3, 9, 9)
    jump_ops = [a]
    result = dq.mesolve(H, jump_ops, rho0, [0, 1])
    assert result.states.shape == (7, 5, 3, 2, 9, 9)
    assert result.tsave is not None
