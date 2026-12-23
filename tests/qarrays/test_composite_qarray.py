import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import dynamiqs as dq
from dynamiqs.qarrays.composite_qarray import CompositeQArray, CompositeTerm, _devices
from dynamiqs.qarrays.layout import Layout
from dynamiqs.qarrays.materialized_qarray import MaterializedQArray

from ..order import TEST_SHORT

# === fixtures shared by the invalid-construction cases ===
# a term/qarray that is otherwise entirely valid, used to isolate exactly one bad
# field per case
_OP2 = dq.asqarray(np.eye(2, dtype=complex), dims=(2,))
_OP3 = dq.asqarray(np.eye(3, dtype=complex), dims=(3,))
_OP2_DIA = dq.asqarray(np.eye(2, dtype=complex), dims=(2,), layout=dq.dia)
_OP3_DIA = dq.asqarray(np.eye(3, dtype=complex), dims=(3,), layout=dq.dia)
_VALID_TERM = CompositeTerm(operators=(_OP2, _OP3))


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('build', 'error'),
    [
        pytest.param(
            lambda: CompositeTerm(operators=[_OP2, _OP3]),
            TypeError,
            id='term-operators-not-a-tuple',
        ),
        pytest.param(
            lambda: CompositeTerm(operators=()), ValueError, id='term-operators-empty'
        ),
        pytest.param(
            lambda: CompositeTerm(operators=(jnp.eye(2), _OP3)),
            TypeError,
            id='term-operator-not-materialized-qarray',
        ),
        pytest.param(
            lambda: CompositeTerm(operators=(dq.fock(2, 0),)),
            ValueError,
            id='term-operator-not-square',
        ),
        pytest.param(
            lambda: CompositeTerm(
                operators=(_OP2.broadcast_to(2, 2, 2), _OP3), coeff=jnp.ones(3)
            ),
            ValueError,
            id='term-coeff-batch-shape-mismatch',
        ),
        pytest.param(
            lambda: CompositeTerm(operators=(_OP2, _OP3_DIA)),
            ValueError,
            id='term-mixed-operator-layouts',
        ),
        pytest.param(
            lambda: CompositeQArray((2,), (CompositeTerm(operators=(_OP2,)),)),
            ValueError,
            id='qarray-dims-single-subsystem',
        ),
        pytest.param(
            lambda: CompositeQArray((2, 3), [_VALID_TERM]),
            TypeError,
            id='qarray-terms-not-a-tuple',
        ),
        pytest.param(
            lambda: CompositeQArray((2, 3), ()), ValueError, id='qarray-terms-empty'
        ),
        pytest.param(
            lambda: CompositeQArray((3, 2), (_VALID_TERM,)),
            ValueError,
            id='qarray-dims-term-mismatch',
        ),
        pytest.param(
            lambda: CompositeQArray(
                (2, 3), (_VALID_TERM, CompositeTerm(operators=(_OP2_DIA, _OP3_DIA)))
            ),
            ValueError,
            id='qarray-mixed-term-layouts',
        ),
    ],
)
def test_rejects_invalid_construction(build, error):
    with pytest.raises(error):
        build()


@pytest.mark.run(order=TEST_SHORT)
def test_qarray_matches_independent_oracle():
    # two terms, each with 2 operators, with different batch shapes and
    # non-cancelling values: this exercises `CompositeTerm`'s own combination
    # logic (`reduce(&, operators)`) and the batch broadcast across terms at
    # once, so there is nothing left for a standalone term-level test to add.
    A0 = np.array([[1.0, 2.0], [3.0, 4.0]])  # (2,2)
    B0 = np.diag([1.0, 2.0, 3.0])  # (3,3)
    coeff0 = 2.0

    A1 = np.stack([np.array([[1.0, k + 1.0], [2.0, -k]]) for k in range(4)])  # (4,2,2)
    B1 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])  # (3,3)
    coeff1 = (0.5 + 0.5j) * np.arange(1.0, 5.0)  # (4,)

    # independent oracle, computed from the raw arrays with numpy alone
    # (1,6,6) broadcast (4,6,6) → (4,6,6)
    oracle = coeff0 * np.kron(A0, B0)[None] + coeff1[:, None, None] * np.stack(
        [np.kron(A1[k], B1) for k in range(4)]
    )

    term0 = CompositeTerm(
        operators=(dq.asqarray(A0, dims=(2,)), dq.asqarray(B0, dims=(3,))), coeff=coeff0
    )
    term1 = CompositeTerm(
        operators=(dq.asqarray(A1, dims=(2,)), dq.asqarray(B1, dims=(3,))), coeff=coeff1
    )
    c = CompositeQArray((2, 3), (term0, term1))

    assert c.shape == (4, 6, 6)
    assert c.ndim == 3
    assert c.layout is dq.dense
    assert jnp.iscomplexobj(jnp.zeros((), dtype=c.dtype))

    assert np.allclose(c.to_jax(), oracle, rtol=1e-5, atol=1e-5)
    assert np.allclose(c.to_numpy(), oracle, rtol=1e-5, atol=1e-5)
    assert np.allclose(np.asarray(c), oracle, rtol=1e-5, atol=1e-5)
    assert np.allclose(c.mT.to_jax(), np.swapaxes(oracle, -1, -2), rtol=1e-5, atol=1e-5)

    assert c.devices() == set(jax.devices())

    blocked = c.block_until_ready()
    assert type(blocked) is CompositeQArray
    assert np.allclose(blocked.to_jax(), oracle, rtol=1e-5, atol=1e-5)

    qutip_list = c.to_qutip()
    assert len(qutip_list) == 4
    assert np.allclose(qutip_list[0].full(), oracle[0], rtol=1e-5, atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_ndiags_is_lazy_and_guarded():
    # two dia terms with overlapping and non-overlapping offsets, so `ndiags`
    # must actually union and de-duplicate rather than just count one term
    A0 = dq.asqarray(np.diag([1.0, 2.0]), dims=(2,), layout=dq.dia)
    B0 = dq.asqarray(
        np.diag([1.0, 2.0, 3.0]) + np.diag([4.0, 5.0], k=1), dims=(3,), layout=dq.dia
    )
    A1 = dq.asqarray(np.eye(2), dims=(2,), layout=dq.dia)  # offsets (0,)
    B1 = dq.asqarray(
        np.diag([1.0, 2.0, 3.0]) + np.diag([6.0, 7.0], k=-1), dims=(3,), layout=dq.dia
    )  # offsets (-1, 0)
    term0 = CompositeTerm(operators=(A0, B0))
    term1 = CompositeTerm(operators=(A1, B1))
    # expected offsets {-1, 0, 1}, offset 0 appears once
    c_dia = CompositeQArray((2, 3), (term0, term1))

    assert c_dia.ndiags == 3
    assert c_dia.ndiags == c_dia._materialize().ndiags

    c_dense = CompositeQArray((2, 3), (_VALID_TERM,))
    with pytest.raises(AttributeError):
        _ = c_dense.ndiags


@pytest.mark.run(order=TEST_SHORT)
def test_layout_conversion_stays_lazy():
    A0 = dq.asqarray(np.diag([1.0, 2.0]), dims=(2,), layout=dq.dia)
    B0 = dq.asqarray(np.diag([1.0, 2.0, 3.0]), dims=(3,), layout=dq.dia)
    c_dia = CompositeQArray((2, 3), (CompositeTerm(operators=(A0, B0)),))

    dense = c_dia.asdense()
    assert type(dense) is CompositeQArray
    assert dense.layout is dq.dense
    assert jnp.allclose(dense.to_jax(), c_dia.to_jax())

    c_dense = CompositeQArray((2, 3), (_VALID_TERM,))
    sparse = c_dense.assparsedia()
    assert type(sparse) is CompositeQArray
    assert sparse.layout is dq.dia
    assert jnp.allclose(sparse.to_jax(), c_dense.to_jax())

    # off-diagonal operators, so that wrong per-operator offsets would drop entries
    A = dq.asqarray(np.array([[0.0, 1.0], [1.0, 0.0]]), dims=(2,))
    B = dq.asqarray(np.diag([1.0, 2.0, 3.0]) + np.diag([4.0, 5.0], k=-1), dims=(3,))
    c_off = CompositeQArray((2, 3), (CompositeTerm(operators=(A, B)),))
    offsets = (((-1, 1), (-1, 0)),)

    # static per-operator offsets stay lazy under `jax.jit`, where finding the
    # offsets from data is impossible
    with pytest.raises(jax.errors.ConcretizationTypeError):
        jax.jit(lambda c: c.assparsedia())(c_off)
    explicit = jax.jit(lambda c: c.assparsedia(offsets=offsets))(c_off)
    assert type(explicit) is CompositeQArray
    assert explicit.layout is dq.dia
    assert jnp.allclose(explicit.to_jax(), c_off.to_jax())

    with pytest.raises(ValueError, match='one entry per operator'):
        c_off.assparsedia(offsets=(((-1, 1),),))
    with pytest.raises(ValueError, match='one entry per term'):
        c_off.assparsedia(offsets=(None, None))
    # diagonals of the full matrix do not decompose into per-operator offsets
    with pytest.raises(ValueError, match='diagonals of the full matrix'):
        c_off.assparsedia(offsets=c_off._materialize().assparsedia().data.offsets)


@pytest.mark.run(order=TEST_SHORT)
def test_repr_does_not_materialize(monkeypatch):
    c = CompositeQArray(
        (2, 3),
        (
            CompositeTerm(operators=(_OP2, _OP3), coeff=2.0),
            CompositeTerm(operators=(_OP2, _OP3), coeff=3.0),
        ),
    )

    def _boom(self):
        raise AssertionError('`__repr__` must not materialize')

    monkeypatch.setattr(CompositeQArray, '_materialize', _boom)

    text = repr(c)
    assert 'CompositeQArray' in text
    assert 'n_terms=2' in text
    assert str(c.dims) in text
    assert str(c.shape) in text


def _batched_composite(layout: Layout) -> tuple[CompositeQArray, np.ndarray]:
    # two terms with different original batch shapes, so every batch-axis method
    # must first broadcast them to the full batch shape; overall shape (1, 4, 6, 6)
    A0 = dq.asqarray(np.diag([1.0, 2.0]), dims=(2,), layout=layout)
    B0 = dq.asqarray(np.diag([1.0, 2.0, 3.0]), dims=(3,), layout=layout)
    term0 = CompositeTerm(operators=(A0, B0), coeff=2.0)

    A1_data = np.stack([np.diag([1.0, k + 2.0]) for k in range(4)])
    A1 = dq.asqarray(A1_data, dims=(2,), layout=layout)
    B1_data = np.diag([2.0, 1.0, 3.0])
    B1 = dq.asqarray(B1_data, dims=(3,), layout=layout)
    coeff1 = jnp.arange(1.0, 5.0).reshape(1, 4)
    term1 = CompositeTerm(operators=(A1, B1), coeff=coeff1)

    c = CompositeQArray((2, 3), (term0, term1))

    oracle0 = 2.0 * np.kron(np.diag([1.0, 2.0]), np.diag([1.0, 2.0, 3.0]))
    oracle1 = np.stack([(k + 1) * np.kron(A1_data[k], B1_data) for k in range(4)])
    oracle = oracle0[None, None] + oracle1[None]
    return c, oracle


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_reshape_matches_oracle(layout):
    c, oracle = _batched_composite(layout)

    reshaped = c.reshape(4, 6, 6)

    assert type(reshaped) is CompositeQArray
    assert reshaped.layout is layout
    assert reshaped.shape == (4, 6, 6)
    assert jnp.allclose(reshaped.to_jax(), oracle.reshape(4, 6, 6))


@pytest.mark.run(order=TEST_SHORT)
def test_reshape_rejects_matrix_axis_change():
    c, _ = _batched_composite(dq.dense)

    with pytest.raises(ValueError, match='last two dimensions'):
        c.reshape(4, 4, 9)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_broadcast_to_matches_oracle(layout):
    c, oracle = _batched_composite(layout)

    broadcasted = c.broadcast_to(3, 1, 4, 6, 6)

    assert type(broadcasted) is CompositeQArray
    assert broadcasted.layout is layout
    assert broadcasted.shape == (3, 1, 4, 6, 6)
    assert jnp.allclose(broadcasted.to_jax(), np.broadcast_to(oracle, (3, 1, 4, 6, 6)))


@pytest.mark.run(order=TEST_SHORT)
def test_broadcast_to_rejects_matrix_axis_change():
    c, _ = _batched_composite(dq.dense)

    with pytest.raises(ValueError, match='last two dimensions'):
        c.broadcast_to(1, 4, 7, 7)


@pytest.mark.run(order=TEST_SHORT)
def test_swapaxes_matches_oracle():
    c, oracle = _batched_composite(dq.dense)

    swapped = c.swapaxes(0, 1)

    assert type(swapped) is CompositeQArray
    assert swapped.shape == (4, 1, 6, 6)
    assert jnp.allclose(swapped.to_jax(), np.swapaxes(oracle, 0, 1))


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('source', 'destination'),
    [
        pytest.param(0, 1, id='single-axis'),
        pytest.param((0, 1), (1, 0), id='multi-axis'),
    ],
)
def test_moveaxis_matches_oracle(source, destination):
    c, oracle = _batched_composite(dq.dense)

    moved = c.moveaxis(source, destination)
    expected = np.moveaxis(oracle, source, destination)

    assert type(moved) is CompositeQArray
    assert moved.shape == expected.shape
    assert jnp.allclose(moved.to_jax(), expected)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    'axis', [pytest.param(0, id='single-axis'), pytest.param((0, 2), id='multi-axis')]
)
def test_expand_dims_matches_oracle(axis):
    c, oracle = _batched_composite(dq.dense)

    expanded = c.expand_dims(axis)
    expected = np.expand_dims(oracle, axis)

    assert type(expanded) is CompositeQArray
    assert expanded.shape == expected.shape
    assert jnp.allclose(expanded.to_jax(), expected)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_squeeze_batch_axis_stays_lazy(layout):
    c, oracle = _batched_composite(layout)

    squeezed = c.squeeze(0)

    assert type(squeezed) is CompositeQArray
    assert squeezed.layout is layout
    assert squeezed.shape == (4, 6, 6)
    assert jnp.allclose(squeezed.to_jax(), np.squeeze(oracle, 0))


@pytest.mark.run(order=TEST_SHORT)
def test_squeeze_matrix_axis_materializes():
    A = dq.asqarray(np.array([[2.0]]), dims=(1,))
    B = dq.asqarray(np.array([[3.0]]), dims=(1,))
    c = CompositeQArray((1, 1), (CompositeTerm(operators=(A, B)),))

    squeezed = c.squeeze(-1)

    assert not isinstance(squeezed, CompositeQArray)
    assert jnp.allclose(jnp.asarray(squeezed), np.squeeze(np.array([[6.0]]), axis=-1))


def _squeeze_none_batch_axis_case() -> tuple[CompositeQArray, np.ndarray]:
    # matrix dims (6, 6) are not size 1, so an unqualified squeeze() should
    # only remove the size-1 batch axis and stay lazy
    return _batched_composite(dq.dense)


def _squeeze_none_matrix_axis_case() -> tuple[CompositeQArray, np.ndarray]:
    # matrix dims are (1, 1), so an unqualified squeeze() must materialize
    A = dq.asqarray(np.array([[2.0]]), dims=(1,))
    B = dq.asqarray(np.array([[3.0]]), dims=(1,))
    c = CompositeQArray((1, 1), (CompositeTerm(operators=(A, B)),))
    return c, np.array([[6.0]])


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('build', 'stays_lazy'),
    [
        pytest.param(_squeeze_none_batch_axis_case, True, id='batch-axis-only'),
        pytest.param(_squeeze_none_matrix_axis_case, False, id='matrix-dims-size-one'),
    ],
)
def test_squeeze_none_axis_materializes_only_when_matrix_dims_are_one(
    build, stays_lazy
):
    c, oracle = build()

    squeezed = c.squeeze()

    assert isinstance(squeezed, CompositeQArray) is stays_lazy
    assert np.allclose(np.asarray(squeezed), np.squeeze(oracle))


@pytest.mark.run(order=TEST_SHORT)
def test_sum_batch_axis_matches_oracle():
    c, oracle = _batched_composite(dq.dense)

    # both `A1` and the coefficient of the second term vary along axis 1, so
    # Σ_k c_k·A1_k ⊗ B1 is not a single term: the sum materializes
    total = c.sum(axis=1)

    assert type(total) is MaterializedQArray
    assert total.shape == (1, 6, 6)
    assert jnp.allclose(total.to_jax(), oracle.sum(axis=1))

    # with a scalar coefficient only `A1` varies, so the sum factorizes and stays
    # lazy, and the first term, constant along axis 1, is counted 4 times
    term1 = CompositeTerm(operators=c.terms[1].operators, coeff=3.0)
    c_lazy = CompositeQArray((2, 3), (c.terms[0], term1))
    total = c_lazy.sum(axis=-3)

    assert type(total) is CompositeQArray
    assert total.shape == (6, 6)
    assert jnp.allclose(total.to_jax(), c_lazy.to_jax().sum(axis=-3), atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_sum_all_axes_returns_scalar_array():
    c, oracle = _batched_composite(dq.dense)

    total = c.sum(axis=None)

    assert isinstance(total, Array)
    assert jnp.allclose(total, oracle.sum())


@pytest.mark.run(order=TEST_SHORT)
def test_reshape_unchecked_materializes():
    c, oracle = _batched_composite(dq.dense)

    reshaped = c._reshape_unchecked(1, 4, 36)

    assert type(reshaped) is MaterializedQArray
    assert reshaped.shape == (1, 4, 36)
    assert jnp.allclose(reshaped.to_jax(), oracle.reshape(1, 4, 36))


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_getitem_batch_axis_stays_lazy(layout):
    c, oracle = _batched_composite(layout)

    key = (0, slice(1, 3))
    indexed = c[key]

    assert type(indexed) is CompositeQArray
    assert indexed.layout is layout
    assert indexed.shape == (2, 6, 6)
    assert jnp.allclose(indexed.to_jax(), oracle[key])


@pytest.mark.run(order=TEST_SHORT)
def test_getitem_matrix_axis_materializes():
    c, oracle = _batched_composite(dq.dense)

    key = (Ellipsis, 0)
    indexed = c[key]

    assert not isinstance(indexed, CompositeQArray)
    assert jnp.allclose(jnp.asarray(indexed), oracle[key])


# === unary algebra ===
# each method is compared with the same method on `_materialize()`, which
# `test_qarray_matches_independent_oracle` checks against numpy; `_batched_composite`
# is real and diagonal, which most wrong formulas survive, so the builders below use
# complex, non-normal and non-Hermitian data


def _general_composite() -> CompositeQArray:
    # two terms of batch shapes () and (3,), the second with a batched coefficient
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(42), 5)
    A0 = dq.asqarray(dq.random.complex(k0, (2, 2)))
    B0 = dq.asqarray(dq.random.complex(k1, (3, 3)))
    A1 = dq.asqarray(dq.random.complex(k2, (3, 2, 2)))
    B1 = dq.asqarray(dq.random.complex(k3, (3, 3)))
    term0 = CompositeTerm((A0, B0), 1.5 - 0.5j)
    term1 = CompositeTerm((A1, B1), dq.random.complex(k4, 3))
    return CompositeQArray((2, 3), (term0, term1))


def _single_term_composite() -> CompositeQArray:
    # non-normal factors with distinct eigenvalues, the second one batched only
    A = dq.asqarray([[1.0, 2.0], [0.0, 3.0]])
    B = dq.asqarray(dq.random.complex(jax.random.key(42), (3, 3, 3)))
    return CompositeQArray((2, 3), (CompositeTerm((A, B), 0.5j),))


def _hermitian_term_composite() -> CompositeQArray:
    # (iA) ⊗ (iB) = -A ⊗ B with A and B Hermitian: Hermitian, with factors that
    # are not, like iY ⊗ iY
    k0, k1 = jax.random.split(jax.random.key(42))
    iA, iB = 1j * dq.random.herm(k0, (2, 2)), 1j * dq.random.herm(k1, (3, 3))
    return CompositeQArray((2, 3), (CompositeTerm((iA, iB)),))


def _hermitian_sum_composite() -> CompositeQArray:
    # A ⊗ A† + A† ⊗ A: Hermitian by cancellation between terms
    A = dq.asqarray(dq.random.complex(jax.random.key(42), (2, 2)))
    terms = (CompositeTerm((A, A.dag())), CompositeTerm((A.dag(), A)))
    return CompositeQArray((2, 2), terms)


def _nearly_hermitian_composite() -> CompositeQArray:
    # A is Hermitian up to `atol=1e-8` but A ⊗ B is not, since B scales the error
    eps, scale = 5e-9, 100.0
    A, B = dq.asqarray([[1.0, eps], [0.0, 1.0]]), dq.asqarray(scale * np.eye(2))
    return CompositeQArray((2, 2), (CompositeTerm((A, B)),))


def _ptrace_composite(layout: Layout) -> CompositeQArray:
    # dims (2, 3, 2), the second term with an operator spanning subsystems 0 and 1
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(42), 5)
    A0 = dq.asqarray(dq.random.complex(k0, (2, 2)), layout=layout)
    B0 = dq.asqarray(dq.random.complex(k1, (3, 3)), layout=layout)
    C0 = dq.asqarray(dq.random.complex(k2, (2, 2)), layout=layout)
    AB1 = dq.asqarray(dq.random.complex(k3, (6, 6)), dims=(2, 3), layout=layout)
    C1 = dq.asqarray(dq.random.complex(k4, (2, 2)), layout=layout)
    terms = (CompositeTerm((A0, B0, C0), 1.5), CompositeTerm((AB1, C1), 0.5j))
    return CompositeQArray((2, 3, 2), terms)


# one scalar per batch element
_BATCHED_SCALAR = np.array([1.0, 2.0j, -1.5])[:, None, None]


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('build', 'method', 'stays_lazy'),
    [
        pytest.param(_general_composite, lambda x: x.conj(), True, id='conj'),
        pytest.param(
            _general_composite,
            lambda x: x * _BATCHED_SCALAR,
            True,
            id='mul-batched-scalar',
        ),
        pytest.param(
            _general_composite,
            lambda x: x.addscalar(_BATCHED_SCALAR),
            True,
            id='addscalar-batched-scalar',
        ),
        pytest.param(
            _general_composite,
            lambda x: x.addscalar(np.arange(x.shape[-1])),
            False,
            id='addscalar-vector',
        ),
        pytest.param(
            _single_term_composite, lambda x: x.powm(3), True, id='powm-single-term'
        ),
        pytest.param(
            _general_composite, lambda x: x.powm(3), False, id='powm-multi-term'
        ),
        pytest.param(
            _single_term_composite, lambda x: x.elpow(3), True, id='elpow-single-term'
        ),
        pytest.param(
            _general_composite, lambda x: x.elpow(3), False, id='elpow-multi-term'
        ),
        pytest.param(
            _hermitian_term_composite, lambda x: x.elpow(-1), False, id='elpow-negative'
        ),
        pytest.param(
            _single_term_composite, lambda x: x.elpow(0.5), False, id='elpow-fractional'
        ),
    ],
)
def test_qarray_methods_match_materialized(build, method, stays_lazy):
    c = build()

    result = method(c)

    expected = method(c._materialize())
    assert isinstance(result, CompositeQArray) is stays_lazy
    assert result.shape == expected.shape
    assert result.dims == expected.dims
    assert result.dtype == expected.dtype
    assert result.layout is expected.layout
    assert jnp.allclose(result.to_jax(), expected.to_jax(), atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('build', 'method'),
    [
        pytest.param(_general_composite, lambda x: x.trace(), id='trace'),
        pytest.param(
            lambda: _batched_composite(dq.dense)[0],
            lambda x: x.isherm(),
            id='isherm-hermitian-factors',
        ),
        pytest.param(
            lambda: _batched_composite(dq.dense)[0] * 1j,
            lambda x: x.isherm(),
            id='isherm-complex-coefficient',
        ),
        pytest.param(
            _hermitian_term_composite, lambda x: x.isherm(), id='isherm-hermitian-term'
        ),
        pytest.param(
            _hermitian_sum_composite, lambda x: x.isherm(), id='isherm-hermitian-sum'
        ),
        pytest.param(
            _nearly_hermitian_composite,
            lambda x: x.isherm(),
            id='isherm-nearly-hermitian',
        ),
        pytest.param(
            _general_composite, lambda x: x.isherm(), id='isherm-not-hermitian'
        ),
        pytest.param(
            _hermitian_term_composite,
            lambda x: x._eigvalsh(),
            id='eigvalsh-single-term',
        ),
        pytest.param(
            _hermitian_term_composite, lambda x: x.norm(psd=True), id='norm-psd-true'
        ),
        pytest.param(
            _hermitian_term_composite, lambda x: x.norm(psd=False), id='norm-psd-false'
        ),
    ],
)
def test_array_methods_match_materialized(build, method):
    c = build()

    result = method(c)

    expected = method(c._materialize())
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    assert jnp.allclose(result, expected, atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_mul_rejects_non_scalar():
    c = _general_composite()

    with pytest.raises(NotImplementedError, match='element-wise multiplication, use'):
        c * jnp.ones(c.shape[-2:])


@pytest.mark.run(order=TEST_SHORT)
def test_eig_single_term_returns_eigenpairs():
    c = _single_term_composite()
    H = c.to_jax()

    eigvals, V = c._eig()

    # H V = V diag(eigvals), column by column: the order of the eigenvalues and the
    # phase of the eigenvectors differ from those of the materialized `_eig`
    V = V.to_jax()
    assert jnp.allclose(H @ V, V * eigvals[..., None, :], atol=1e-5)
    assert jnp.allclose(c._eigvals(), eigvals)


@pytest.mark.run(order=TEST_SHORT)
def test_isherm_works_under_jit():
    # the sufficient check gives a tracer, which cannot decide a branch
    c, _ = _batched_composite(dq.dense)

    assert bool(jax.jit(lambda x: x.isherm())(c))


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
@pytest.mark.parametrize(
    ('keep', 'stays_lazy'),
    [
        pytest.param((0, 1), True, id='whole-operators'),
        pytest.param((2, 0), True, id='part-of-an-operator'),
        pytest.param((1,), False, id='single-subsystem'),
    ],
)
def test_ptrace_matches_materialized(layout, keep, stays_lazy):
    c = _ptrace_composite(layout)

    reduced = c.ptrace(*keep)

    expected = c._materialize().ptrace(*keep)
    assert isinstance(reduced, CompositeQArray) is stays_lazy
    assert reduced.dims == expected.dims
    assert reduced.layout is expected.layout
    assert jnp.allclose(reduced.to_jax(), expected.to_jax(), atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('keep', 'match'),
    [
        pytest.param((), r'at least one subsystem, but got `keep=\(\)`', id='empty'),
        pytest.param((0, 0), r'duplicates, but got `keep=\(0, 0\)`', id='duplicate'),
        pytest.param((0, 3), 'Hilbert space structure', id='out-of-range'),
    ],
)
def test_ptrace_rejects_invalid_keep(keep, match):
    c = _ptrace_composite(dq.dense)

    with pytest.raises(ValueError, match=match):
        c.ptrace(*keep)


@pytest.mark.run(order=TEST_SHORT)
def test_addscalar_dia_warns_and_converts_to_dense():
    c, oracle = _batched_composite(dq.dia)
    y = 2.0

    with pytest.warns(UserWarning, match='converted to dense layout'):
        shifted = c.addscalar(y)

    assert type(shifted) is CompositeQArray
    assert shifted.layout is dq.dense
    assert np.allclose(shifted.to_jax(), oracle + y)


# === binary algebra ===
# each operation is compared with the same one on the materialized operands; dia
# rows use operators with few diagonals, which keep the eager kernels fast


def _factorizations_composite(seed: int) -> CompositeQArray:
    # dims (2, 3, 4) factorized as (2,)(3,)(4,), (2, 3)(4,) and (2,)(3, 4), so that
    # two terms share both, one or none of their inner boundaries; batch shape (4,)
    k0, k1, k2, k3, k4, k5, k6, k7 = jax.random.split(jax.random.key(seed), 8)
    A0 = dq.asqarray(dq.random.complex(k0, (2, 2)))
    B0 = dq.asqarray(dq.random.complex(k1, (3, 3)))
    C0 = dq.asqarray(dq.random.complex(k2, (4, 4, 4)))
    AB1 = dq.asqarray(dq.random.complex(k3, (6, 6)), dims=(2, 3))
    C1 = dq.asqarray(dq.random.complex(k4, (4, 4)))
    A2 = dq.asqarray(dq.random.complex(k5, (2, 2)))
    BC2 = dq.asqarray(dq.random.complex(k6, (12, 12)), dims=(3, 4))
    terms = (
        CompositeTerm((A0, B0, C0), 1.5),
        CompositeTerm((AB1, C1), dq.random.complex(k7, 4)),
        CompositeTerm((A2, BC2), 0.5j),
    )
    return CompositeQArray((2, 3, 4), terms)


def _shared_boundary_composite(seed: int) -> CompositeQArray:
    # the terms (2,)(3,)(4,) and (2, 3)(4,) of `_factorizations_composite`: every
    # pair of terms shares the boundary before the subsystem of dimension 4
    return CompositeQArray((2, 3, 4), _factorizations_composite(seed).terms[:2])


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('build_x', 'build_y', 'method', 'stays_lazy'),
    [
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda: _factorizations_composite(1),
            lambda x, y: x + y,
            True,
            id='add',
        ),
        pytest.param(
            lambda: _shared_boundary_composite(0),
            lambda: _shared_boundary_composite(1),
            lambda x, y: x @ y,
            True,
            id='matmul',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda: _factorizations_composite(1),
            lambda x, y: x @ y,
            False,
            id='matmul-no-shared-boundary',
        ),
        pytest.param(
            lambda: _shared_boundary_composite(0),
            lambda: _shared_boundary_composite(1),
            lambda x, y: x.elmul(y),
            True,
            id='elmul',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda: _factorizations_composite(1),
            lambda x, y: x.elmul(y),
            False,
            id='elmul-no-shared-boundary',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            _hermitian_term_composite,
            lambda x, y: x & y,
            True,
            id='and',
        ),
        pytest.param(
            lambda: _batched_composite(dq.dense)[0],
            lambda: _batched_composite(dq.dia)[0],
            lambda x, y: x & y,
            True,
            id='and-mixed',
        ),
    ],
)
def test_composite_operations_match_materialized(build_x, build_y, method, stays_lazy):
    x, y = build_x(), build_y()

    result = method(x, y)

    expected = method(x._materialize(), y._materialize())
    assert isinstance(result, CompositeQArray) is stays_lazy
    assert result.shape == expected.shape
    assert result.dims == expected.dims
    assert result.dtype == expected.dtype
    assert result.layout is expected.layout
    assert jnp.allclose(result.to_jax(), expected.to_jax(), atol=1e-4)


def _operator(dims: tuple[int, ...]) -> MaterializedQArray:
    n = np.prod(dims)
    return dq.asqarray(dq.random.complex(jax.random.key(0), (n, n)), dims=dims)


def _density_matrix(dims: tuple[int, ...]) -> MaterializedQArray:
    n = np.prod(dims)
    return dq.asqarray(dq.random.complex(jax.random.key(0), (4, n, n)), dims=dims)


def _ladder_composite() -> CompositeQArray:
    # a ⊗ b† + 0.5j a†a ⊗ b: dia factors with non-zero offsets and no symmetry, so
    # that a transposed operator or a swapped axis changes the product. The first `a`
    # has batch shape (2, 1), which broadcasts against the (4,) of `_density_matrix`
    a, b = dq.destroy(2, layout=dq.dia), dq.destroy(3, layout=dq.dia)
    batched_a = a * jnp.array([1.0, 2.0j])[:, None, None, None]
    terms = (CompositeTerm((batched_a, b.dag())), CompositeTerm((a.dag() @ a, b), 0.5j))
    return CompositeQArray((2, 3), terms)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('build', 'method', 'route'),
    [
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: _operator(x.dims) + x,
            'lazy',
            id='radd-operator',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: sum([x, x]),
            'lazy',
            id='sum',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: x + dq.fock(x.dims, (0, 1, 2)),
            'materialized',
            id='add-ket',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: x + _operator(x.dims).to_jax(),
            'materialized',
            id='add-array',
        ),
        pytest.param(
            _ladder_composite,
            lambda x: x @ _density_matrix(x.dims),
            'kernel',
            id='matmul-dia',
        ),
        pytest.param(
            _ladder_composite,
            lambda x: _density_matrix(x.dims) @ x,
            'kernel',
            id='rmatmul-dia',
        ),
        pytest.param(
            lambda: _batched_composite(dq.dia)[0],
            lambda x: x @ dq.tensor(dq.destroy(2), dq.destroy(3)),
            'materialized',
            id='matmul-dia-operand',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: x @ _density_matrix(x.dims).to_jax(),
            'kernel',
            id='matmul-array',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: _density_matrix(x.dims) @ x,
            'kernel',
            id='rmatmul',
        ),
        pytest.param(
            lambda: _batched_composite(dq.dia)[0],
            lambda x: dq.tensor(dq.destroy(2), dq.destroy(3)) @ x,
            'materialized',
            id='rmatmul-dia-operand',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: x & dq.destroy(5),
            'lazy',
            id='and-operator',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: dq.destroy(5) & x,
            'lazy',
            id='rand-operator',
        ),
        pytest.param(
            lambda: _factorizations_composite(0),
            lambda x: x & dq.fock(5, 0),
            'materialized',
            id='and-ket',
        ),
        pytest.param(
            lambda: _batched_composite(dq.dia)[0],
            lambda x: _operator(x.dims).elmul(x),
            'materialized',
            id='relmul-dia',
        ),
    ],
)
def test_materialized_operations_match_materialized(build, method, route, monkeypatch):
    # `route` is how the result is computed: term-wise ('lazy'), mode by mode into a
    # materialized qarray ('kernel'), or on the full matrix ('materialized')
    x = build()
    materialize = CompositeQArray._materialize
    calls = []

    def _spy(self):
        calls.append(self)
        return materialize(self)

    with monkeypatch.context() as patch:
        patch.setattr(CompositeQArray, '_materialize', _spy)
        result = method(x)

    expected = method(x._materialize())
    assert isinstance(result, CompositeQArray) is (route == 'lazy')
    assert bool(calls) is (route == 'materialized')
    assert result.shape == expected.shape
    assert result.dims == expected.dims
    assert result.dtype == expected.dtype
    assert result.layout is expected.layout
    assert jnp.allclose(result.to_jax(), expected.to_jax(), atol=1e-4)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('layout', [dq.dense, dq.dia])
def test_composite_operations_jit_and_grad(layout):
    rho = _density_matrix((2, 3)).to_jax()

    def loss(g, materialize):
        # `g` enters both an operator and a coefficient
        a, b = dq.destroy(2, layout=layout), dq.destroy(3, layout=layout)
        terms = (
            CompositeTerm((g * a, b.dag())),
            CompositeTerm((a.dag() @ a, b), 1j * g),
        )
        x = CompositeQArray((2, 3), terms)
        if materialize:
            x = x._materialize()
        y = x @ x + x.elmul(x) - x
        outputs = (y & a, y @ rho, rho @ y)
        return sum(jnp.sum(jnp.abs(output.to_jax()) ** 2) for output in outputs)

    grad = jax.jit(jax.grad(loss), static_argnums=1)

    assert jnp.allclose(grad(0.7, False), grad(0.7, True), rtol=1e-4)


@pytest.mark.run(order=TEST_SHORT)
def test_devices_ignores_uncommitted_arrays():
    # only a committed array pins its device, so only those can conflict
    x = dq.destroy(2)
    device = jax.devices()[0]

    assert _devices(x) == set()
    assert _devices(jax.device_put(x, device)) == {device}


@pytest.mark.run(order=TEST_SHORT)
def test_add_mixed_layouts_warns_and_converts_to_dense():
    x, _ = _batched_composite(dq.dense)
    y, _ = _batched_composite(dq.dia)

    with pytest.warns(UserWarning, match='converted to dense layout'):
        total = x + y

    assert type(total) is CompositeQArray
    assert total.layout is dq.dense
    assert jnp.allclose(total.to_jax(), x.to_jax() + y.to_jax())


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    ('method', 'error', 'match'),
    [
        pytest.param(
            lambda x: x + dq.eye(x.shape[-1]),
            ValueError,
            'incompatible Hilbert space dimensions',
            id='add-dims',
        ),
        pytest.param(
            lambda x: x + x[:3], TypeError, 'incompatible shapes', id='add-batch'
        ),
        pytest.param(
            lambda x: x @ dq.eye(x.shape[-1]),
            ValueError,
            'incompatible Hilbert space dimensions',
            id='matmul-dims',
        ),
        # the materialized operand comes first, as in `materialized + materialized`
        pytest.param(
            lambda x: dq.eye(x.shape[-1]) + x,
            ValueError,
            r'Got \(24,\) and \(2, 3, 4\)',
            id='radd-dims',
        ),
        pytest.param(
            lambda x: dq.eye(x.shape[-1]).elmul(x),
            ValueError,
            r'Got \(24,\) and \(2, 3, 4\)',
            id='relmul-dims',
        ),
    ],
)
def test_operations_reject_invalid_operand(method, error, match):
    x = _factorizations_composite(0)

    with pytest.raises(error, match=match):
        method(x)
