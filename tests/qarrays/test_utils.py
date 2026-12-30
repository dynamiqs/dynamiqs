import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
import qutip as qt

import dynamiqs as dq
from dynamiqs.qarrays.composite_qarray import CompositeQArray
from dynamiqs.qarrays.qarray import get_dims, to_jax, to_numpy

from ..order import TEST_INSTANT


@pytest.mark.run(order=TEST_INSTANT)
def test_stack_simple(rtol=1e-05, atol=1e-08):
    n = 10
    key = jr.key(42)

    jax_m = jr.uniform(key, (n, n))
    dense_m = dq.asqarray(jax_m, layout=dq.dense)
    sparse_m = dq.asqarray(jax_m, layout=dq.dia)

    assert jnp.allclose(
        dq.stack([dense_m, 2 * dense_m]).to_jax(),
        jnp.stack([jax_m, 2 * jax_m]),
        rtol=rtol,
        atol=atol,
    )

    assert jnp.allclose(
        dq.stack([sparse_m, 2 * sparse_m]).to_jax(),
        jnp.stack([jax_m, 2 * jax_m]),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_stack_double(rtol=1e-05, atol=1e-08):
    n = 10
    key = jr.key(42)
    k1, k2 = jr.split(key)

    jax_m1 = jr.uniform(k1, (n, n))
    dense_m1 = dq.asqarray(jax_m1, layout=dq.dense)
    sparse_m1 = dq.asqarray(jax_m1, layout=dq.dia)
    dense_m1 = dq.stack([dense_m1, 2 * dense_m1, 3 * dense_m1])
    sparse_m1 = dq.stack([sparse_m1, 2 * sparse_m1, 3 * sparse_m1])
    jax_m1 = jnp.stack([jax_m1, 2 * jax_m1, 3 * jax_m1])

    jax_m2 = jr.uniform(k2, (n, n))
    dense_m2 = dq.asqarray(jax_m2, layout=dq.dense)
    sparse_m2 = dq.asqarray(jax_m2, layout=dq.dia)
    dense_m2 = dq.stack([dense_m2, 2 * dense_m2, 3 * dense_m2])
    sparse_m2 = dq.stack([sparse_m2, 2 * sparse_m2, 3 * sparse_m2])
    jax_m2 = jnp.stack([jax_m2, 2 * jax_m2, 3 * jax_m2])

    assert jnp.allclose(
        dq.stack([dense_m1, dense_m2]).to_jax(),
        jnp.stack([jax_m1, jax_m2]),
        rtol=rtol,
        atol=atol,
    )

    assert jnp.allclose(
        dq.stack([sparse_m1, sparse_m2]).to_jax(),
        jnp.stack([jax_m1, jax_m2]),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_conversions(layout):
    sx, sy = dq.sigmax(), dq.sigmay()
    assert jnp.allclose(sx.to_jax(), dq.asqarray(sx, layout=layout).to_jax())
    assert jnp.allclose(
        dq.stack([sx, sy]).to_jax(), dq.asqarray([sx, sy], layout=layout).to_jax()
    )
    assert jnp.allclose(
        jnp.asarray([sx.to_jax(), sy.to_jax()]),
        dq.asqarray([sx, sy], layout=layout).to_jax(),
    )
    assert jnp.allclose(
        sx.to_jax(), dq.asqarray(sx.to_jax().tolist(), layout=layout).to_jax()
    )
    assert jnp.allclose(
        jnp.asarray([[sx.to_jax(), sy.to_jax()]]),
        dq.asqarray([(sx.to_jax().tolist(), sy)], layout=layout).to_jax(),
    )
    assert jnp.allclose(dq.asqarray(sx.to_qutip(), layout=layout).to_jax(), sx.to_jax())
    assert jnp.allclose(
        jnp.asarray(
            [x.full() for x in dq.asqarray([sx, sy], layout=layout).to_qutip()]
        ),
        jnp.asarray([sx.to_qutip().full(), sy.to_qutip().full()]),
    )


@pytest.mark.run(order=TEST_INSTANT)
def test_asqarray_keeps_sparse_sequences_sparse():
    a, adag = dq.destroy(5, layout=dq.dia), dq.create(5, layout=dq.dia)
    x = dq.asqarray([a, adag])
    assert x.layout is dq.dia
    assert jnp.array_equal(x.to_jax(), jnp.stack([a.to_jax(), adag.to_jax()]))
    assert dq.asqarray((a, a)).layout is dq.dia
    assert dq.asqarray([a, adag], layout=dq.dense).layout is dq.dense

    # a sequence mixing layouts still converts to dense
    assert dq.asqarray([a, adag.asdense()]).layout is dq.dense

    # explicit offsets are honored rather than taken from the stacked qarrays
    x = dq.asqarray([a, adag], layout=dq.dia, offsets=(-1, 0, 1))
    assert x.data.offsets == (-1, 0, 1)

    # a sequence with mismatched dims is not stacked, so it converts as before
    a_composite = dq.destroy(5, 1)[0]
    assert dq.asqarray([a, a_composite]).dims == (5,)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', [None, dq.dense, dq.dia])
def test_asqarray_warns_on_ignored_dims(layout):
    x = dq.eye(6, layout=dq.dense)
    with pytest.warns(UserWarning, match='Ignoring the provided `dims`'):
        y = dq.asqarray(x, dims=(2, 3), layout=layout)
    assert y.dims == (6,)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_stack_keeps_vectorized(layout):
    a = dq.destroy(3, layout=layout)
    L = dq.slindbladian(a, [a])
    assert dq.stack([L, L]).vectorized


@pytest.mark.run(order=TEST_INSTANT)
def test_asqarray_composite():
    x_dia = dq.tensor(
        dq.sigmaz(layout=dq.dia), dq.sigmaz(layout=dq.dia), composite=True
    )
    x_dense = x_dia.asdense()

    # already-sparse composite stays composite and works under jax.jit
    res_dia = jax.jit(lambda a: dq.asqarray(a, layout=dq.dia))(x_dia)
    assert type(res_dia) is CompositeQArray
    assert res_dia.layout is dq.dia
    assert jnp.array_equal(res_dia.to_jax(), x_dia.to_jax())

    # layout conversion on a single composite preserves composite structure
    assert type(dq.asqarray(x_dense, layout=dq.dense)) is CompositeQArray
    assert type(dq.asqarray(x_dia, layout=dq.dense)) is CompositeQArray
    assert dq.asqarray(x_dia, layout=dq.dense).layout is dq.dense
    assert type(dq.asqarray(x_dense, layout=dq.dia)) is CompositeQArray
    assert dq.asqarray(x_dense, layout=dq.dia).layout is dq.dia

    # explicit full-matrix offsets materialize and honor offsets
    res_off = dq.asqarray(x_dense, layout=dq.dia, offsets=(0, 1))
    assert res_off.layout is dq.dia
    assert res_off.data.offsets == (0, 1)

    # sequence of sparse composites stacks in sparse DIA layout, matching full matrices
    stacked = dq.asqarray([x_dia, x_dia])
    assert stacked.layout is dq.dia
    assert jnp.array_equal(
        stacked.to_jax(), jnp.stack([x_dia.to_jax(), x_dia.to_jax()])
    )
    assert dq.asqarray([x_dia, x_dense]).layout is dq.dense


@pytest.mark.run(order=TEST_INSTANT)
def test_stack_composite():
    # composite qarrays with different numbers of terms stack as their full matrices
    A = dq.tensor(dq.destroy(3), dq.number(4), composite=True)
    B = A + dq.tensor(dq.number(3), dq.destroy(4), composite=True)
    x = dq.stack([A, B])
    assert jnp.allclose(x.to_jax(), jnp.stack([A.to_jax(), B.to_jax()]))


@pytest.mark.run(order=TEST_INSTANT)
def test_qutip_tensor_compatibility():
    """Test compatibility with qutip v5.2.0 auto_tidyup_dims.

    In qutip v5.2.0, tensor products with trivial dimensions are automatically
    simplified, e.g., [[3, 2], [1, 1]] -> [[3, 2], [1]]. This test ensures
    that asqarray handles such cases correctly.
    """
    # Test single basis state (should work in all versions)
    basis_state = qt.basis(3, 1)
    result = dq.asqarray(basis_state)
    assert result.shape == (3, 1)
    assert result.dims == (3,)

    # Test tensor product (the problematic case)
    tensor_state = qt.tensor(qt.basis(3, 0), qt.basis(2, 1))
    result = dq.asqarray(tensor_state)
    assert result.shape == (6, 1)
    assert result.dims == (3, 2)

    # Test more complex tensor product
    complex_tensor = qt.tensor(qt.basis(2, 0), qt.basis(3, 1), qt.basis(2, 0))
    result = dq.asqarray(complex_tensor)
    assert result.shape == (12, 1)
    assert result.dims == (2, 3, 2)

    # Test that the tensor product has correct values
    tensor_result = dq.asqarray(qt.tensor(qt.basis(3, 0), qt.basis(2, 1)))
    expected_tensor = jnp.zeros((6, 1), dtype=complex)
    expected_tensor = expected_tensor.at[1].set(1.0)  # |01⟩ state
    assert jnp.allclose(tensor_result.to_jax(), expected_tensor)


@pytest.mark.run(order=TEST_INSTANT)
def test_string_does_not_recurse():
    # strings are `Sequence`s of single-character strings, so a naive recursive
    # walk over `Sequence` elements never bottoms out; these helpers must special
    # case `str` to avoid a `RecursionError`
    assert dq.isqarraylike('not a qarray') is False
    with pytest.raises(TypeError):
        to_jax('not a qarray')
    assert to_numpy('not a qarray').item() == 'not a qarray'
    assert get_dims('not a qarray') is None
    with pytest.raises(TypeError):
        dq.asqarray('not a qarray')
