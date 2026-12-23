import warnings

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from equinox import EquinoxRuntimeError

import dynamiqs as dq
from dynamiqs import _utils
from dynamiqs.qarrays import sparsedia_primitives
from dynamiqs.qarrays.dense_dataarray import DenseDataArray
from dynamiqs.qarrays.materialized_qarray import MaterializedQArray
from dynamiqs.qarrays.sparsedia_dataarray import SparseDIADataArray
from dynamiqs.qarrays.sparsedia_primitives import (
    _matmul_array_sparsedia,
    _matmul_sparsedia_array,
    _pad_on_gpu,
    _passes,
)

from ..order import TEST_INSTANT, TEST_SHORT

# list of all pairs of operations that are legal
# i.e. all pairs except 'batch-batch'
# and 'batch-batch_broadcast' because of sizes
# (1, 2, n, n) and (3, n, n)
valid_operation_keys = [
    ('simple', 'simple'),
    ('simple', 'batch'),
    ('simple', 'batch_broadcast'),
    ('batch', 'simple'),
    ('batch_broadcast', 'simple'),
    ('batch_broadcast', 'batch'),
    ('batch_broadcast', 'batch_broadcast'),
]


@pytest.mark.run(order=TEST_SHORT)
class TestSparseDIAQArray:
    @pytest.fixture(autouse=True)
    def _setup(self):
        N = 10
        key = jr.key(42)
        keyA, keyB = jr.split(key)
        diagsA = jr.normal(keyA, (3, N))
        diagsB = jr.normal(keyB, (4, N))
        offsetsA = (-2, 0, 2)
        offsetsB = (-2, -1, 1, 3)

        # set out of bounds values to zero
        diagsA = diagsA.at[0, -2:].set(0)
        diagsA = diagsA.at[2, :2].set(0)
        diagsB = diagsB.at[0, -2:].set(0)
        diagsB = diagsB.at[1, -1:].set(0)
        diagsB = diagsB.at[2, :1].set(0)
        diagsB = diagsB.at[3, :3].set(0)

        # matrix A
        make_dictA = lambda x: dict(
            simple=x,
            batch=dq.stack([x, 2 * x]),
            batch_broadcast=dq.stack([x, 2 * x]).reshape(2, 1, N, N),
        )

        sparseA = MaterializedQArray((N,), False, SparseDIADataArray(offsetsA, diagsA))
        denseA = sparseA.asdense()

        self.denseA = make_dictA(denseA)
        self.sparseA = make_dictA(sparseA)

        # matrix B
        make_dictB = lambda x: dict(
            simple=x,
            batch=dq.stack([x, 2 * x, 3 * x]),
            batch_broadcast=dq.stack([x, 2 * x, 3 * x]).reshape(1, 3, N, N),
        )

        sparseB = MaterializedQArray((N,), False, SparseDIADataArray(offsetsB, diagsB))
        denseB = sparseB.asdense()

        self.denseB = make_dictB(denseB)
        self.sparseB = make_dictB(sparseB)

        # matrix C, with a single diagonal of offset 0
        sparseC = MaterializedQArray(
            (N,), False, SparseDIADataArray((0,), diagsA[1][None, :])
        )
        self.denseC = make_dictA(sparseC.asdense())
        self.sparseC = make_dictA(sparseC)

        # scalar
        self.scalar = 2 + 2j
        self.bscalar = jnp.ones((2, 2, 1, 1), dtype=jnp.complex64)

    @pytest.mark.parametrize('kA', ['simple', 'batch', 'batch_broadcast'])
    def test_convert(self, kA):
        d = self.denseA[kA]
        assert _allclose(d.to_jax(), d.assparsedia().to_jax())

    @pytest.mark.parametrize(('kA', 'kB'), valid_operation_keys)
    def test_add(self, monkeypatch, kA, kB):
        dA, sA = self.denseA[kA], self.sparseA[kA]
        dB, sB = self.denseB[kB], self.sparseB[kB]
        out_dense_dense = (dA + dB).to_jax()
        out_dia_dia = (sA + sB).to_jax()

        # check dia + dia
        assert _allclose(out_dense_dense, out_dia_dia)

        # check the GPU stacked dia + dia exactly (CI, on CPU, runs it only in solves)
        with monkeypatch.context() as m:
            m.setattr(jax, 'default_backend', lambda: 'gpu')
            stacked = (sA + sB).data.diags
        assert jnp.array_equal(stacked, (sA + sB).data.diags)

        # check dia + dense
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            out_dia_dense = (sA + dB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dense)

        # check dense + dia
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            out_dense_dia = (dA + sB).to_jax()
        assert _allclose(out_dense_dense, out_dense_dia)

        # check addition with a scalar raises an error
        with pytest.raises(NotImplementedError):
            sA + self.scalar
        with pytest.raises(NotImplementedError):
            sA + self.bscalar

    @pytest.mark.parametrize('kA', ['simple', 'batch', 'batch_broadcast'])
    def test_scalaradd(self, kA):
        d, s = self.denseA[kA], self.sparseA[kA]

        assert _allclose(d.addscalar(self.scalar).to_jax(), d.to_jax() + self.scalar)
        assert _allclose(d.addscalar(self.bscalar).to_jax(), d.to_jax() + self.bscalar)
        assert _allclose(s.addscalar(self.scalar).to_jax(), s.to_jax() + self.scalar)
        assert _allclose(s.addscalar(self.bscalar).to_jax(), s.to_jax() + self.bscalar)

    @pytest.mark.parametrize(('kA', 'kB'), valid_operation_keys)
    def test_sub(self, kA, kB):
        dA, sA = self.denseA[kA], self.sparseA[kA]
        dB, sB = self.denseB[kB], self.sparseB[kB]
        out_dense_dense = (dA - dB).to_jax()
        out_dia_dia = (sA - sB).to_jax()

        # check dia - dia
        assert _allclose(out_dense_dense, out_dia_dia)

        # check dia - dense
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            out_dia_dense = (sA - dB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dense)

        # check dense - dia
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            out_dense_dia = (dA - sB).to_jax()
        assert _allclose(out_dense_dense, out_dense_dia)

        # check subtraction with a scalar raises an error
        with pytest.raises(NotImplementedError):
            sA - self.scalar
        with pytest.raises(NotImplementedError):
            sA - self.bscalar

    def test_sub_zero(self):
        # subtracting zero from the data returns it (sparse), like adding it
        d, s = self.denseA['simple'].data, self.sparseA['simple'].data
        assert (d - 0) is d
        assert (s - 0) is s
        assert (d - 0j) is d
        assert (s - 0j) is s
        assert (d - np.float32(0)) is d
        assert (s - np.float32(0)) is s

    @pytest.mark.parametrize('kA', ['simple', 'batch', 'batch_broadcast'])
    def test_mul(self, kA):
        d, s = self.denseA[kA], self.sparseA[kA]

        assert _allclose((d * self.scalar).to_jax(), d.to_jax() * self.scalar)
        assert _allclose((d * self.bscalar).to_jax(), d.to_jax() * self.bscalar)
        assert _allclose((s * self.scalar).to_jax(), s.to_jax() * self.scalar)
        assert _allclose((s * self.bscalar).to_jax(), s.to_jax() * self.bscalar)

        # check multiplication with a qarray raises an error
        with pytest.raises(NotImplementedError):
            s * d
        with pytest.raises(NotImplementedError):
            s * s

    @pytest.mark.parametrize(('kA', 'kB'), valid_operation_keys)
    def test_elmul(self, kA, kB):
        dA, sA = self.denseA[kA], self.sparseA[kA]
        dB, sB = self.denseB[kB], self.sparseB[kB]
        out_dense_dense = dA.elmul(dB).to_jax()

        # check dia * dia
        out_dia_dia = sA.elmul(sB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dia)

        # check dia * dense
        out_dia_dense = sA.elmul(dB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dense)

        # check dense * dia
        out_dense_dia = dA.elmul(sB).to_jax()
        assert _allclose(out_dense_dense, out_dense_dia)

    @pytest.mark.parametrize(('kA', 'kB'), valid_operation_keys)
    def test_matmul(self, kA, kB):
        dA, sA = self.denseA[kA], self.sparseA[kA]
        dB, sB = self.denseB[kB], self.sparseB[kB]

        out_dense_dense = (dA @ dB).to_jax()

        out_dia_dia = (sA @ sB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dia)

        out_dia_dense = (sA @ dB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dense)

        out_dense_dia = (dA @ sB).to_jax()
        assert _allclose(out_dense_dense, out_dense_dia)

    @pytest.mark.parametrize(('kA', 'kB'), valid_operation_keys)
    def test_matmul_padded(self, kA, kB):
        # DIA x dense products are padded on GPU only (`_MIN_DIAGONALS_TO_PAD`), so CI,
        # on CPU, would otherwise never run that code
        dA, sA = self.denseA[kA], self.sparseA[kA]
        dB, sB = self.denseB[kB], self.sparseB[kB]
        out_dense_dense = (dA @ dB).to_jax()

        out_dia_dense = _matmul_sparsedia_array(
            sA.data.offsets, sA.data.diags, dB.to_jax(), pad=True
        )
        assert _allclose(out_dense_dense, out_dia_dense)

        out_dense_dia = _matmul_array_sparsedia(
            dA.to_jax(), sB.data.offsets, sB.data.diags, pad=True
        )
        assert _allclose(out_dense_dense, out_dense_dia)

    def test_pad_on_gpu(self):
        # the GPU pads the products of operators with many diagonals or of large dense
        # arrays; CI, on CPU, never selects the padded branch itself
        small, large = jnp.zeros((64, 64)), jnp.zeros((512, 512))
        assert not _pad_on_gpu((-1, 0, 1), small)
        assert _pad_on_gpu((-2, -1, 0, 1), small)
        assert _pad_on_gpu((-1, 0, 1), large)

    @pytest.mark.parametrize(('kA', 'kB'), valid_operation_keys)
    def test_tracemm(self, kA, kB):
        # a DIA operand only reads the diagonals of the other that it meets
        dA, sA = self.denseA[kA], self.sparseA[kA]
        dB, sB = self.denseB[kB], self.sparseB[kB]
        out_dense = dq.tracemm(dA, dB)
        assert _allclose(out_dense, dq.tracemm(sA, dB))
        assert _allclose(out_dense, dq.tracemm(dA, sB))

    @pytest.mark.parametrize(('kA', 'kB'), valid_operation_keys)
    def test_lindbladian_fused(self, kA, kB):
        # DIA operators take the fused `lindbladian_sparsedia` path, dense ones the
        # products; A is not Hermitian, which the two must treat alike
        rho = self.denseA['simple'] @ self.denseB['simple'].dag()
        H_dense, H_dia = self.denseA[kA], self.sparseA[kA]
        L_dense = [self.denseB[kB], 0.5 * self.denseA['simple']]
        L_dia = [self.sparseB[kB], 0.5 * self.sparseA['simple']]
        out_dense = dq.lindbladian(H_dense, L_dense, rho).to_jax()
        out_dia = dq.lindbladian(H_dia, L_dia, rho)
        assert isinstance(out_dia.data, DenseDataArray)
        # the terms are summed in another order: compare at the output's scale
        atol = 1e-6 * jnp.abs(out_dense).max()
        assert _allclose(out_dense, out_dia.to_jax(), atol=atol)

    def test_lindbladian_many_shifts(self):
        # a jump operator with 6 diagonals reads 36 shifted copies of rho, more than
        # MAX_FUSED_SHIFTS, so lindbladian sums its terms in two passes
        a = dq.destroy(10, layout=dq.dia)
        L = a + a @ a + a @ a @ a + 0.5 * (a + a @ a + a @ a @ a).dag()
        H = a.dag() @ a + 0.3 * (a + a.dag())
        r = self.denseA['batch']
        rho = r @ r.dag()
        out_dense = dq.lindbladian(H.asdense(), [L.asdense()], rho).to_jax()
        jaxpr = jax.make_jaxpr(lambda rho: dq.lindbladian(H, [L], rho).to_jax())(rho)
        assert 'optimization_barrier' in str(jaxpr)
        out_dia = dq.lindbladian(H, [L], rho).to_jax()
        assert _allclose(out_dense, out_dia, atol=1e-6 * jnp.abs(out_dense).max())
        # a shift and its mirror share a pass: run eagerly, the sum is exactly Hermitian
        assert jnp.array_equal(out_dia, out_dia.mT.conj())

    def test_lindbladian_many_shifts_on_gpu(self, monkeypatch):
        # on GPU the first pass of two is written out with an odd number of elements
        # when it is large, which has its own batching and differentiation rules: CI
        # forces that path
        monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
        monkeypatch.setattr(sparsedia_primitives, 'MIN_SIZE_ODD', 0)
        sizes = []
        flatten_odd = _utils.flatten_odd

        def spy(x):
            out = flatten_odd(x)
            sizes.append(out.size)
            return out

        monkeypatch.setattr(_utils, 'flatten_odd', spy)
        a = dq.destroy(10, layout=dq.dia)
        L = a + a @ a + a @ a @ a + 0.5 * (a + a @ a + a @ a @ a).dag()
        H = a.dag() @ a + 0.3 * (a + a.dag())
        # a complex state and a complex coefficient: a pass written transposed, or a
        # conjugated tangent, changes the result
        rho = dq.random.dm(jax.random.key(0), (10,))

        def loss(H, L, x):
            out = dq.lindbladian(H, [(1 + 0.5j) * x * L], rho)
            return jnp.sum(jnp.abs(out.to_jax()) ** 2)

        x = jnp.linspace(0.5, 1.5, 3)
        grads = lambda H, L: jax.vmap(jax.grad(lambda x: loss(H, L, x)))(x)
        out_dense, out_dia = grads(H.asdense(), L.asdense()), grads(H, L)
        # under vmap, the pass is padded from the 300 elements of the batch to 301
        assert 301 in sizes
        assert _allclose(out_dense, out_dia, rtol=1e-5)

    @pytest.mark.parametrize(
        ('sizes', 'expected'),
        [
            # 71 shifts: balanced passes, not 32, 32 and 7
            ([1] + [2] * 35, [23, 24, 24]),
            # 62 shifts: passes of 31 would end at 30 and need a third pass
            ([2] * 31, [32, 30]),
            # 48 shifts: passes of 24 would give 23, 24 and 1
            ([2] * 11 + [1] + [2] * 12 + [1], [25, 23]),
            # 64 shifts: passes of 32 would give 31, 32 and 1
            ([2] * 15 + [1] + [2] * 15 + [1] * 3, [32, 32]),
            # no shift at all
            ([], []),
        ],
    )
    def test_lindbladian_passes(self, sizes, expected):
        # shifts read by each pass; an item of size 2 is a shift and its mirror
        loads = [sum(sizes[i] for i in indices) for indices in _passes(sizes)]
        assert loads == expected

    def test_kronecker(self):
        dA, sA = self.denseA['simple'], self.sparseA['simple']
        dB, sB = self.denseB['simple'], self.sparseB['simple']

        out_dense_dense = (dA & dB).to_jax()

        out_dia_dia = (sA & sB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dia)

        out_dia_dense = (sA & dB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dense)

    def test_kronecker_batch_batch(self):
        # Kronecker product of two operands sharing the same non-1 batch size,
        # a case `valid_operation_keys` never exercises.
        sA = dq.stack([self.sparseA['simple'], 2 * self.sparseA['simple']])
        sB = dq.stack([self.sparseB['simple'], 3 * self.sparseB['simple']])
        dA, dB = sA.asdense(), sB.asdense()

        out_dense_dense = (dA & dB).to_jax()
        assert out_dense_dense.shape[0] == 2

        out_dia_dia = (sA & sB).to_jax()
        assert _allclose(out_dense_dense, out_dia_dia)

    def test_devices(self):
        d, s = self.denseA['simple'], self.sparseA['simple']
        assert s.devices() == d.devices() == set(jax.devices())

    def test_outofbounds(self):
        # every element outside the matrix bounds is checked, and only those: the
        # last 2 of offset -2, none of offset 0, the first 3 of offset 3
        N = 5
        offsets = (-2, 0, 3)
        outside = [(0, 3), (0, 4), (2, 0), (2, 1), (2, 2)]
        diags = jnp.ones((2, len(offsets), N))
        for i, j in outside:
            diags = diags.at[:, i, j].set(0)
        SparseDIADataArray(offsets, diags)

        error_str = 'must contain zeros outside the matrix bounds'
        for i, j in outside:
            with pytest.raises(EquinoxRuntimeError, match=error_str):
                SparseDIADataArray(offsets, diags.at[1, i, j].set(1))

    @pytest.mark.parametrize('k', ['simple', 'batch', 'batch_broadcast'])
    def test_elpow(self, k):
        d, s = self.denseA[k], self.sparseA[k]

        out_dense = d.elpow(3).to_jax()
        out_dia = s.elpow(3).to_jax()

        assert _allclose(out_dia, out_dense)

    @pytest.mark.parametrize('k', ['simple', 'batch', 'batch_broadcast'])
    def test_powm(self, k):
        d, s = self.denseA[k], self.sparseA[k]

        out_dense = d.powm(3).to_jax()
        out_dia = s.powm(3).to_jax()

        assert _allclose(out_dia, out_dense)

    @pytest.mark.parametrize('k', ['simple', 'batch', 'batch_broadcast'])
    def test_expm(self, k):
        # matrix A has several diagonals, it is converted to the dense layout
        dA, sA = self.denseA[k], self.sparseA[k]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            out_dia = sA.expm()
        assert out_dia.layout is dq.dense
        assert _allclose(out_dia.to_jax(), dA.expm().to_jax(), rtol=1e-4)

        # matrix C has a single diagonal of offset 0, it stays in the dia layout and
        # does not warn
        dC, sC = self.denseC[k], self.sparseC[k]
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=UserWarning)
            out_dia = sC.expm()
        assert out_dia.layout is dq.dia
        assert _allclose(out_dia.to_jax(), dC.expm().to_jax(), rtol=1e-4)


def _allclose(a, b, rtol=1e-05, atol=1e-08):
    return jnp.allclose(a, b, rtol=rtol, atol=atol)


@pytest.mark.run(order=TEST_INSTANT)
def test_repr_keeps_values_starting_with_zero():
    x = dq.sparsedia_from_dict({0: [1.5, 2.5, 3.5], 1: [10.0, 0.5]})
    assert '0.5' in repr(x)
