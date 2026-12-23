import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs._utils import cdtype
from dynamiqs.qarrays.composite_qarray import CompositeQArray

from ..order import TEST_INSTANT


@pytest.mark.run(order=TEST_INSTANT)
def test_global_dispatch():
    dim = 4

    # default: sparse DIA
    assert dq.eye(dim).layout == dq.dia
    assert dq.eye(dim, layout=dq.dense).layout == dq.dense

    dq.set_layout('dense')
    assert dq.eye(dim).layout == dq.dense
    assert dq.eye(dim, layout=dq.dia).layout == dq.dia

    dq.set_layout('dia')
    assert dq.eye(dim).layout == dq.dia
    assert dq.eye(dim, layout=dq.dense).layout == dq.dense


@pytest.mark.run(order=TEST_INSTANT)
def test_eye():
    # prepare inputs
    dims_1 = (2,)
    dims_2 = (2, 3)

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.eye, static_argnums=(0,)).trace(*dims_1, layout=dq.dense)
    _jit_static_layout(dq.eye, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dense)
    _jit_static_layout(dq.eye, static_argnums=(0,)).trace(*dims_1, layout=dq.dia)
    _jit_static_layout(dq.eye, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.eye(*dims_2, layout=dq.dense).to_jax(),
        dq.eye(*dims_2, layout=dq.dia).to_jax(),
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_eye_like():
    # prepare inputs
    key = jax.random.PRNGKey(0)
    x = dq.random.dm(key, 2)

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.eye_like).trace(x, layout=dq.dense)
    _jit_static_layout(dq.eye_like).trace(x, layout=dq.dia)

    # test default layout
    assert dq.eye_like(dq.sigmax(layout=dq.dense)).layout == dq.dense
    assert dq.eye_like(dq.sigmax(layout=dq.dia)).layout == dq.dia


@pytest.mark.run(order=TEST_INSTANT)
def test_zeros():
    # prepare inputs
    dims_1 = (2,)
    dims_2 = (2, 3)

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.zeros, static_argnums=(0,)).trace(*dims_1, layout=dq.dense)
    _jit_static_layout(dq.zeros, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dense)
    _jit_static_layout(dq.zeros, static_argnums=(0,)).trace(*dims_1, layout=dq.dia)
    _jit_static_layout(dq.zeros, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.zeros(*dims_2, layout=dq.dense).to_jax(),
        dq.zeros(*dims_2, layout=dq.dia).to_jax(),
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_zeros_like():
    # prepare inputs
    key = jax.random.PRNGKey(0)
    x = dq.random.dm(key, 2)

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.zeros_like).trace(x, layout=dq.dense)
    _jit_static_layout(dq.zeros_like).trace(x, layout=dq.dia)

    # test default layout
    assert dq.zeros_like(dq.sigmax(layout=dq.dense)).layout == dq.dense
    assert dq.zeros_like(dq.sigmax(layout=dq.dia)).layout == dq.dia


@pytest.mark.run(order=TEST_INSTANT)
def test_destroy():
    # prepare inputs
    dims_1 = (2,)
    dims_2 = (2, 3)

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.destroy, static_argnums=(0,)).trace(*dims_1, layout=dq.dense)
    _jit_static_layout(dq.destroy, static_argnums=(0, 1)).trace(
        *dims_2, layout=dq.dense
    )
    _jit_static_layout(dq.destroy, static_argnums=(0,)).trace(*dims_1, layout=dq.dia)
    _jit_static_layout(dq.destroy, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.destroy(*dims_2, layout=dq.dense)[0].to_jax(),
        dq.destroy(*dims_2, layout=dq.dia)[0].to_jax(),
    )

    assert jnp.allclose(
        dq.destroy(*dims_2, layout=dq.dense)[1].to_jax(),
        dq.destroy(*dims_2, layout=dq.dia)[1].to_jax(),
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_create():
    # prepare inputs
    dims_1 = (2,)
    dims_2 = (2, 3)

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.create, static_argnums=(0,)).trace(*dims_1, layout=dq.dense)
    _jit_static_layout(dq.create, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dense)
    _jit_static_layout(dq.create, static_argnums=(0,)).trace(*dims_1, layout=dq.dia)
    _jit_static_layout(dq.create, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.create(*dims_2, layout=dq.dense)[0].to_jax(),
        dq.create(*dims_2, layout=dq.dia)[0].to_jax(),
    )

    assert jnp.allclose(
        dq.create(*dims_2, layout=dq.dense)[1].to_jax(),
        dq.create(*dims_2, layout=dq.dia)[1].to_jax(),
    )


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_fdestroy(layout):
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.fdestroy, static_argnums=(0,)).trace(1, layout=layout)
    _jit_static_layout(dq.fdestroy, static_argnums=(0,)).trace(3, layout=layout)

    # {a_j, a_k} = 0
    a = dq.fdestroy(3, layout=layout)
    for j in range(3):
        for k in range(3):
            assert jnp.allclose((a[j] @ a[k] + a[k] @ a[j]).to_jax(), 0)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_fcreate(layout):
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.fcreate, static_argnums=(0,)).trace(1, layout=layout)
    _jit_static_layout(dq.fcreate, static_argnums=(0,)).trace(3, layout=layout)

    # {a_j, a_k^†} = δ_jk
    a = dq.fdestroy(3, layout=layout)
    adag = dq.fcreate(3, layout=layout)
    for j in range(3):
        for k in range(3):
            anticommutator = (a[j] @ adag[k] + adag[k] @ a[j]).to_jax()
            assert jnp.allclose(anticommutator, (j == k) * jnp.eye(8))


@pytest.mark.run(order=TEST_INSTANT)
def test_number():
    # prepare inputs
    dim = 4
    dims_1 = (2,)
    dims_2 = (2, 3)

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.number, static_argnums=(0,)).trace(*dims_1, layout=dq.dense)
    _jit_static_layout(dq.number, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dense)
    _jit_static_layout(dq.number, static_argnums=(0,)).trace(*dims_1, layout=dq.dia)
    _jit_static_layout(dq.number, static_argnums=(0, 1)).trace(*dims_2, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.number(dim, layout=dq.dense).to_jax(), dq.number(dim, layout=dq.dia).to_jax()
    )


# one operator per constructor: the last of each tuple, which has the longest
# Jordan-Wigner string for the fermionic modes
MULTI_MODE_OPERATORS = {
    'destroy': lambda composite: dq.destroy(3, 4, composite=composite)[-1],
    'create': lambda composite: dq.create(3, 4, composite=composite)[-1],
    'number': lambda composite: dq.number(3, 4, composite=composite)[-1],
    'fdestroy': lambda composite: dq.fdestroy(3, composite=composite)[-1],
    'fcreate': lambda composite: dq.fcreate(3, composite=composite)[-1],
    'hadamard': lambda composite: dq.hadamard(2, composite=composite),
}


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize(
    'build', MULTI_MODE_OPERATORS.values(), ids=MULTI_MODE_OPERATORS.keys()
)
def test_multi_mode_composite(build):
    x = build(composite=True)
    expected = build(composite=False)
    assert type(x) is CompositeQArray
    assert jnp.allclose(x.to_jax(), expected.to_jax())


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('constructor', [dq.destroy, dq.create, dq.number])
def test_single_mode_invalid_composite(constructor):
    with pytest.raises(TypeError, match='Argument `composite`'):
        constructor(3, composite='yes')


@pytest.mark.run(order=TEST_INSTANT)
def test_parity():
    # prepare inputs
    dim = 4

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.parity, static_argnums=(0,)).trace(dim, layout=dq.dense)
    _jit_static_layout(dq.parity, static_argnums=(0,)).trace(dim, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.parity(dim, layout=dq.dense).to_jax(), dq.parity(dim, layout=dq.dia).to_jax()
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_displace():
    # prepare inputs
    dim = 4

    # check that no error is raised while tracing the function
    jax.jit(dq.displace, static_argnums=(0,)).trace(dim, 0.0)


@pytest.mark.run(order=TEST_INSTANT)
def test_squeeze():
    # prepare inputs
    dim = 4

    # check that no error is raised while tracing the function
    jax.jit(dq.squeeze, static_argnums=(0,)).trace(dim, 0.0)


@pytest.mark.run(order=TEST_INSTANT)
def test_quadrature():
    # prepare inputs
    dim = 4

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.quadrature, static_argnums=(0,)).trace(
        dim, 0.0, layout=dq.dense
    )
    _jit_static_layout(dq.quadrature, static_argnums=(0,)).trace(
        dim, 0.0, layout=dq.dia
    )

    # test operators dispatch
    assert jnp.allclose(
        dq.quadrature(dim, 0.0, layout=dq.dense).to_jax(),
        dq.quadrature(dim, 0.0, layout=dq.dia).to_jax(),
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_position():
    # prepare inputs
    dim = 4

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.position, static_argnums=(0,)).trace(dim, layout=dq.dense)
    _jit_static_layout(dq.position, static_argnums=(0,)).trace(dim, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.position(dim, layout=dq.dense).to_jax(),
        dq.position(dim, layout=dq.dia).to_jax(),
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_momentum():
    # prepare inputs
    dim = 4

    # check that no error is raised while tracing the function
    _jit_static_layout(dq.momentum, static_argnums=(0,)).trace(dim, layout=dq.dense)
    _jit_static_layout(dq.momentum, static_argnums=(0,)).trace(dim, layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.momentum(dim, layout=dq.dense).to_jax(),
        dq.momentum(dim, layout=dq.dia).to_jax(),
    )


# helper
LAYOUTS = [dq.dense, dq.dia]


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', LAYOUTS)
def test_position_hbar_scaling(layout):
    dim = 4
    # operators scale as sqrt(hbar / 2)
    x1 = dq.position(dim, layout=layout, hbar=0.5).to_jax()
    x2 = dq.position(dim, layout=layout, hbar=2.0).to_jax()
    assert jnp.allclose(x2, 2.0 * x1)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', LAYOUTS)
def test_momentum_hbar_scaling(layout):
    dim = 4
    p1 = dq.momentum(dim, layout=layout, hbar=0.5).to_jax()
    p2 = dq.momentum(dim, layout=layout, hbar=2.0).to_jax()
    assert jnp.allclose(p2, 2.0 * p1)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', LAYOUTS)
def test_quadrature_hbar_scaling(layout):
    dim = 4
    phi = 0.37
    q1 = dq.quadrature(dim, phi, layout=layout, hbar=0.5).to_jax()
    q2 = dq.quadrature(dim, phi, layout=layout, hbar=2.0).to_jax()
    assert jnp.allclose(q2, 2.0 * q1)


HBAR_VALUES = [0.5, 1.0, 2.0]


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('hbar', HBAR_VALUES)
def test_quadrature_zero_equals_position(layout, hbar):
    dim = 4
    q0 = dq.quadrature(dim, 0.0, layout=layout, hbar=hbar).to_jax()
    x = dq.position(dim, layout=layout, hbar=hbar).to_jax()
    assert jnp.allclose(q0, x)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('hbar', HBAR_VALUES)
def test_quadrature_pi_over_2_equals_momentum(layout, hbar):
    dim = 4
    q90 = dq.quadrature(dim, jnp.pi / 2, layout=layout, hbar=hbar).to_jax()
    p = dq.momentum(dim, layout=layout, hbar=hbar).to_jax()
    assert jnp.allclose(q90, p)


@pytest.mark.run(order=TEST_INSTANT)
def test_sigmax():
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.sigmax).trace(layout=dq.dense)
    _jit_static_layout(dq.sigmax).trace(layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.sigmax(layout=dq.dense).to_jax(), dq.sigmax(layout=dq.dia).to_jax()
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_sigmay():
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.sigmay).trace(layout=dq.dense)
    _jit_static_layout(dq.sigmay).trace(layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.sigmay(layout=dq.dense).to_jax(), dq.sigmay(layout=dq.dia).to_jax()
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_sigmaz():
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.sigmaz).trace(layout=dq.dense)
    _jit_static_layout(dq.sigmaz).trace(layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.sigmaz(layout=dq.dense).to_jax(), dq.sigmaz(layout=dq.dia).to_jax()
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_sigmap():
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.sigmap).trace(layout=dq.dense)
    _jit_static_layout(dq.sigmap).trace(layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.sigmap(layout=dq.dense).to_jax(), dq.sigmap(layout=dq.dia).to_jax()
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_sigmam():
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.sigmam).trace(layout=dq.dense)
    _jit_static_layout(dq.sigmam).trace(layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.sigmam(layout=dq.dense).to_jax(), dq.sigmam(layout=dq.dia).to_jax()
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_xyz():
    # check that no error is raised while tracing the function
    _jit_static_layout(dq.xyz).trace(layout=dq.dense)
    _jit_static_layout(dq.xyz).trace(layout=dq.dia)

    # test operators dispatch
    assert jnp.allclose(
        dq.xyz(layout=dq.dense).to_jax(), dq.xyz(layout=dq.dia).to_jax()
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_hadamard():
    # check that no error is raised while tracing the function
    jax.jit(dq.hadamard, static_argnums=(0,)).trace(1)
    jax.jit(dq.hadamard, static_argnums=(0,)).trace(2)

    # test output for:
    # one qubit
    H1 = 2 ** (-1 / 2) * jnp.array([[1, 1], [1, -1]], dtype=cdtype())
    assert jnp.allclose(dq.hadamard(1).to_jax(), H1)

    # two qubits
    H2 = 0.5 * jnp.array(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=cdtype()
    )
    assert jnp.allclose(dq.hadamard(2).to_jax(), H2)

    # three qubits
    H3 = 2 ** (-3 / 2) * jnp.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1, 1, -1],
            [1, 1, -1, -1, 1, 1, -1, -1],
            [1, -1, -1, 1, 1, -1, -1, 1],
            [1, 1, 1, 1, -1, -1, -1, -1],
            [1, -1, 1, -1, -1, 1, -1, 1],
            [1, 1, -1, -1, -1, -1, 1, 1],
            [1, -1, -1, 1, -1, 1, 1, -1],
        ],
        dtype=cdtype(),
    )
    assert jnp.allclose(dq.hadamard(3).to_jax(), H3)


@pytest.mark.run(order=TEST_INSTANT)
def test_rx():
    # check that no error is raised while tracing the function
    jax.jit(dq.rx).trace(0.5)


@pytest.mark.run(order=TEST_INSTANT)
def test_ry():
    # check that no error is raised while tracing the function
    jax.jit(dq.ry).trace(0.5)


@pytest.mark.run(order=TEST_INSTANT)
def test_rz():
    # check that no error is raised while tracing the function
    jax.jit(dq.rz).trace(0.5)


@pytest.mark.run(order=TEST_INSTANT)
def test_sgate():
    # check that no error is raised while tracing the function
    jax.jit(dq.sgate).trace()


@pytest.mark.run(order=TEST_INSTANT)
def test_tgate():
    # check that no error is raised while tracing the function
    jax.jit(dq.tgate).trace()


@pytest.mark.run(order=TEST_INSTANT)
def test_cnot():
    # check that no error is raised while tracing the function
    jax.jit(dq.cnot).trace()


@pytest.mark.run(order=TEST_INSTANT)
def test_toffoli():
    # check that no error is raised while tracing the function
    jax.jit(dq.toffoli).trace()


def _jit_static_layout(f, *args, **kwargs):
    return jax.jit(f, *args, **kwargs, static_argnames=('layout',))
