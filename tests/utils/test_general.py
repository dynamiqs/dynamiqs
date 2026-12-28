import jax
import jax.numpy as jnp
import pytest
import qutip as qt
from jax import Array

import dynamiqs as dq
from dynamiqs.qarrays.composite_qarray import CompositeQArray
from dynamiqs.qarrays.materialized_qarray import MaterializedQArray

from ..order import TEST_INSTANT, TEST_SHORT

# prepare inputs
key = jax.random.PRNGKey(42)
k1, k2, k3, k4, k5 = jax.random.split(key, 5)
a = pytest.fixture(lambda: dq.random.ket(k1, 4))
b = pytest.fixture(lambda: dq.random.ket(k2, 4))
x = pytest.fixture(lambda: dq.random.dm(k3, 4))
y = pytest.fixture(lambda: dq.random.dm(k4, 4))
z = pytest.fixture(lambda: dq.random.dm(k5, 4))
# a composite operator and states of the same dims (3, 4)
O = pytest.fixture(
    lambda: dq.tensor(
        dq.random.operator(k1, 3, hermitian=False),
        dq.random.operator(k2, 4, hermitian=False),
        composite=True,
    )
)
psi = pytest.fixture(lambda: dq.random.ket(k3, (3, 4)))
rho = pytest.fixture(lambda: dq.random.dm(k4, (3, 4)))


@pytest.mark.run(order=TEST_INSTANT)
def test_dag(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.dag).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_powm(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.powm, static_argnums=(1,)).trace(x, 2)


@pytest.mark.run(order=TEST_INSTANT)
def test_expm(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.expm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_cosm(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.cosm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_sinm(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.sinm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_signm(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.signm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_signm_batching():
    # Pauli products are Hermitian and unitary, hence their own operator sign
    paulis = dq.stack([dq.sigmaz() & dq.sigmaz(), dq.sigmax() & dq.sigmax()])
    sign = dq.signm(paulis)
    assert sign.dims == (2, 2)
    assert jnp.allclose(sign.to_jax(), paulis.to_jax(), atol=1e-6)


@pytest.mark.run(order=TEST_INSTANT)
def test_trace(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.trace).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_tracemm(x, y):
    # check that no error is raised while tracing the function
    jax.jit(dq.tracemm).trace(x, y)


@pytest.mark.run(order=TEST_INSTANT)
def test_ptrace():
    # prepare inputs
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    a = dq.random.ket(k1, 5)
    b = dq.random.ket(k2, 8)
    x = dq.random.dm(k3, 5)
    y = dq.random.dm(k4, 8)

    # check that no error is raised while tracing the function
    jax.jit(dq.ptrace, static_argnums=(1,)).trace(a & b, 0)
    jax.jit(dq.ptrace, static_argnums=(1,)).trace(x & y, 0)

    # test correctness
    ap = dq.ptrace(a & b, 0)
    assert jnp.allclose(a.todm().to_jax(), ap.to_jax())

    xp = dq.ptrace(x & y, 0)
    assert jnp.allclose(x.to_jax(), xp.to_jax())


@pytest.mark.run(order=TEST_INSTANT)
def test_tensor(x, y):
    # check that no error is raised while tracing the function
    jax.jit(dq.tensor).trace(x, y)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize(
    ('layout_a', 'layout_b'),
    [(dq.dense, dq.dense), (dq.dia, dq.dia), (dq.dense, dq.dia)],
)
def test_tensor_composite(layout_a, layout_b):
    A = dq.destroy(3, layout=layout_a)
    B = dq.number(4, layout=layout_b) + dq.create(4, layout=layout_b)
    x = dq.tensor(A, B, composite=True)
    expected = dq.tensor(A, B)
    assert type(x) is CompositeQArray
    assert x.dims == expected.dims
    assert x.layout is expected.layout
    assert jnp.allclose(x.to_jax(), expected.to_jax())


@pytest.fixture
def composite_default():
    dq.set_composite(True)
    yield
    dq.set_composite(False)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.usefixtures('composite_default')
def test_tensor_composite_default():
    # operators are composite by default, states and explicit opt-outs are not
    assert type(dq.destroy(3, 4)[0]) is CompositeQArray
    assert type(dq.tensor(dq.fock(3, 0), dq.fock(4, 0))) is MaterializedQArray
    assert type(dq.thermal_dm((3, 4), (0.1, 0.2))) is MaterializedQArray
    a = dq.destroy(3, 4)[0]
    assert type(dq.tensor(a, dq.eye(2), composite=False)) is MaterializedQArray
    # integer factors stay integer, as in the full matrix
    i = [[1, 0], [0, 2]]
    x = dq.tensor(i, i)
    for y in (x, dq.tensor(x, i), dq.tensor(i, x)):
        assert y.to_jax().dtype == jnp.int32


@pytest.mark.run(order=TEST_INSTANT)
def test_tracemm_composite(O, rho):
    # tr(O rho) = tr(rho O), with the composite operand on either side
    expected = dq.tracemm(O._materialize(), rho)
    assert jnp.allclose(dq.tracemm(O, rho), expected)
    assert jnp.allclose(dq.tracemm(rho, O), expected)


@pytest.mark.run(order=TEST_INSTANT)
def test_expect_composite_list(O, psi):
    # a list of composite operators is not stacked into one array
    expected = dq.expect([O._materialize(), 2 * O._materialize()], psi)
    assert jnp.allclose(dq.expect([O, 2 * O], psi), expected)
    # as for full matrices, each element of the list is a single operator
    with pytest.raises(ValueError, match=r'must have shape \(n, n\)'):
        dq.expect([jnp.ones((2, 1, 1)) * O], psi)


@pytest.mark.run(order=TEST_INSTANT)
def test_expect_composite_batched(O, psi):
    # the coefficient is batched, the factors are not
    omegas = jnp.array([1.0, 2.0])[:, None, None]
    expected = dq.expect(omegas * O._materialize(), psi)
    assert jnp.allclose(dq.expect(omegas * O, psi), expected)


@pytest.mark.run(order=TEST_INSTANT)
def test_expect(a, x, y):
    # check that no error is raised while tracing the function
    jax.jit(dq.expect).trace(x, a)
    jax.jit(dq.expect).trace(x, y)


@pytest.mark.run(order=TEST_INSTANT)
def test_norm(a, x):
    # check that no error is raised while tracing the function
    jax.jit(dq.norm).trace(a)
    jax.jit(dq.norm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_unit(a, x):
    # check that no error is raised while tracing the function
    jax.jit(dq.unit).trace(a)
    jax.jit(dq.unit).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_dissipator(x, y):
    # check that no error is raised while tracing the function
    jax.jit(dq.dissipator).trace(x, y)


@pytest.mark.run(order=TEST_INSTANT)
def test_lindbladian(x, y, z):
    # check that no error is raised while tracing the function
    jax.jit(dq.lindbladian).trace(x, [], z)
    jax.jit(dq.lindbladian).trace(x, [y], z)
    jax.jit(dq.lindbladian).trace(x, [y, y], z)


@pytest.mark.run(order=TEST_INSTANT)
def test_isket(a):
    # check that no error is raised while tracing the function
    jax.jit(dq.isket).trace(a)


@pytest.mark.run(order=TEST_INSTANT)
def test_isbra(a):
    # check that no error is raised while tracing the function
    jax.jit(dq.isbra).trace(a)


@pytest.mark.run(order=TEST_INSTANT)
def test_isdm(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.isdm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_isop(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.isop).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_isherm(x):
    # check that no error is raised while tracing the function
    jax.jit(dq.isherm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_toket(a):
    # check that no error is raised while tracing the function
    jax.jit(dq.toket).trace(a)


@pytest.mark.run(order=TEST_INSTANT)
def test_tobra(a):
    # check that no error is raised while tracing the function
    jax.jit(dq.tobra).trace(a)


@pytest.mark.run(order=TEST_INSTANT)
def test_todm(a, x):
    # check that no error is raised while tracing the function
    jax.jit(dq.todm).trace(a)
    jax.jit(dq.todm).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_proj(a):
    # check that no error is raised while tracing the function
    jax.jit(dq.proj).trace(a)


@pytest.mark.run(order=TEST_INSTANT)
def test_braket(a, b):
    # check that no error is raised while tracing the function
    jax.jit(dq.braket).trace(a, b)


@pytest.mark.run(order=TEST_INSTANT)
def test_overlap(a, b, x, y):
    # check that no error is raised while tracing the function
    jax.jit(dq.overlap).trace(a, b)
    jax.jit(dq.overlap).trace(a, y)
    jax.jit(dq.overlap).trace(x, b)
    jax.jit(dq.overlap).trace(x, y)


@pytest.mark.run(order=TEST_INSTANT)
def test_fidelity_tracing(a, b, x, y):
    # === check that no error is raised while tracing the function
    jax.jit(dq.fidelity).trace(a, b)
    jax.jit(dq.fidelity).trace(a, y)
    jax.jit(dq.fidelity).trace(x, b)
    jax.jit(dq.fidelity).trace(x, y)


@pytest.mark.run(order=TEST_SHORT)
def test_fidelity_correctness(a, b, x, y):
    # ket vs ket, dm vs dm, ket vs dm
    for X, Y in [(a, b), (x, y), (a, x)]:
        qt_fid = qt.fidelity(X.to_qutip(), Y.to_qutip()) ** 2
        dq_fid = dq.fidelity(X, Y).item()
        assert qt_fid == pytest.approx(dq_fid, rel=1e-5, abs=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_fidelity_batching(a, b, x, y):
    b1, b2 = 3, 5
    batch = lambda X: dq.asqarray(jnp.tile(X.to_jax(), (3, 5, 1, 1)))
    assert dq.fidelity(batch(a), batch(b)).shape == (b1, b2)
    assert dq.fidelity(batch(x), batch(y)).shape == (b1, b2)
    assert dq.fidelity(batch(a), batch(y)).shape == (b1, b2)


@pytest.mark.run(order=TEST_INSTANT)
def test_purity(a, x):
    # check that no error is raised while tracing the function
    jax.jit(dq.purity).trace(a)
    jax.jit(dq.purity).trace(x)


@pytest.mark.run(order=TEST_INSTANT)
def test_entropy_vn(a, x):
    # check that no error is raised while tracing the function
    jax.jit(dq.entropy_vn).trace(a)
    jax.jit(dq.entropy_vn).trace(x)


def qobj_to_array(x: qt.Qobj) -> Array:
    # todo: support QuTiP >= 5.0, remove once https://github.com/qutip/qutip/pull/2533
    # is merged, and use `jnp.asarray` instead
    if isinstance(x, list):
        return jnp.asarray([qobj_to_array(y) for y in x])
    return jnp.asarray(x.full())


@pytest.mark.run(order=TEST_INSTANT)
def test_entropy_relative(a, b, x, y):
    # === check that no error is raised while tracing the function
    jax.jit(dq.entropy_relative).trace(a, b)  # ket vs ket
    jax.jit(dq.entropy_relative).trace(x, y)  # dm vs dm
    jax.jit(dq.entropy_relative).trace(a, x)  # ket vs dm
    jax.jit(dq.entropy_relative).trace(x, b)  # dm vs ket

    # === check correctness against qutip
    n = 8

    # --- ket vs ket
    psi_qt = qt.rand_ket(n, seed=42)
    phi_qt = qt.rand_ket(n, seed=43)
    qt_val = qt.entropy_relative(psi_qt, phi_qt)

    psi = qobj_to_array(psi_qt)
    phi = qobj_to_array(phi_qt)
    dq_val = dq.entropy_relative(psi, phi).item()
    assert qt_val == pytest.approx(dq_val, rel=1e-6, abs=1e-6)

    # --- dm vs dm
    rho_qt = qt.rand_dm(n, n, seed=44)
    sigma_qt = qt.rand_dm(n, n, seed=45)
    qt_val = qt.entropy_relative(rho_qt, sigma_qt)

    rho = qobj_to_array(rho_qt)
    sigma = qobj_to_array(sigma_qt)
    dq_val = dq.entropy_relative(rho, sigma).item()
    assert qt_val == pytest.approx(dq_val, rel=1e-5, abs=1e-5)

    # --- ket vs dm and dm vs ket
    psi_qt = qt.rand_ket(n, seed=46)
    rho_qt = qt.rand_dm(n, n, seed=47)
    qt_ket_dm = qt.entropy_relative(psi_qt, rho_qt)
    qt_dm_ket = qt.entropy_relative(rho_qt, psi_qt)

    psi = qobj_to_array(psi_qt)
    rho = qobj_to_array(rho_qt)
    dq_ket_dm = dq.entropy_relative(psi, rho).item()
    dq_dm_ket = dq.entropy_relative(rho, psi).item()

    # both are promoted to density matrices: the tolerance of dm vs dm
    assert qt_ket_dm == pytest.approx(dq_ket_dm, rel=1e-5, abs=1e-5)
    assert qt_dm_ket == pytest.approx(dq_dm_ket, rel=1e-5, abs=1e-5)

    # --- sigma with a null eigenvalue, inside and outside the support of rho
    rho = jnp.diag(jnp.array([0.5, 0.5, 0.0, 0.0, 0.0]))
    sigma = jnp.diag(jnp.array([0.25, 0.75, 0.0, 0.0, 0.0]))
    expected = (0.5 * jnp.log(2.0) + 0.5 * jnp.log(2.0 / 3.0)).item()
    dq_val = dq.entropy_relative(rho, sigma).item()
    assert dq_val == pytest.approx(expected, rel=1e-5, abs=1e-5)
    assert dq.entropy_relative(rho, dq.fock_dm(5, 0)) == jnp.inf

    # same states in a rotated basis, where the null eigenvalues are rounding errors
    U = jnp.linalg.qr(dq.random.complex(jax.random.PRNGKey(0), (5, 5)))[0]
    dq_val = dq.entropy_relative(U @ rho @ U.mT.conj(), U @ sigma @ U.mT.conj()).item()
    assert dq_val == pytest.approx(expected, rel=1e-5, abs=1e-5)

    # the gradient is finite on the null eigenvalue
    f = lambda w: dq.entropy_relative(
        jnp.diag(jnp.array([0.4, 0.6, 0.0])), jnp.diag(jnp.stack([w, 1 - w, 0.0]))
    )
    assert jax.grad(f)(0.25).item() == pytest.approx(-0.4 / 0.25 + 0.6 / 0.75, rel=1e-5)

    # === check batching
    b1, b2 = 3, 5

    # same batching trick used for fidelity
    batch = lambda X: dq.asqarray(jnp.tile(X.to_jax(), (b1, b2, 1, 1)))

    # ket vs ket, dm vs dm, ket vs dm, dm vs ket
    assert dq.entropy_relative(batch(a), batch(b)).shape == (b1, b2)
    assert dq.entropy_relative(batch(x), batch(y)).shape == (b1, b2)
    assert dq.entropy_relative(batch(a), batch(x)).shape == (b1, b2)
    assert dq.entropy_relative(batch(x), batch(b)).shape == (b1, b2)


@pytest.mark.run(order=TEST_INSTANT)
def test_entropy_relative_small_eigenvalues():
    # the small eigenvalues of thermal states are not null
    rho, sigma = dq.thermal_dm(32, 1.0), dq.thermal_dm(32, 0.5)
    r, s = 0.5 ** jnp.arange(1, 33), 2 / 3.0 ** jnp.arange(1, 33)
    expected = (r * jnp.log(r / s)).sum().item()
    assert dq.entropy_relative(rho, sigma).item() == pytest.approx(expected, rel=1e-4)

    # NaNs are not taken for null eigenvalues
    assert jnp.isnan(dq.entropy_relative(jnp.full((3, 3), jnp.nan), jnp.eye(3) / 3))


@pytest.mark.run(order=TEST_INSTANT)
def test_bloch_coordinates():
    # prepare inputs
    k1, k2 = jax.random.split(jax.random.PRNGKey(42), 2)
    a = dq.random.ket(k1, 2)
    x = dq.random.dm(k2, 2)

    # check that no error is raised while tracing the function
    jax.jit(dq.bloch_coordinates).trace(a)
    jax.jit(dq.bloch_coordinates).trace(x)
