from __future__ import annotations

from collections.abc import Sequence
from functools import partial, reduce
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._checks import check_hermitian, check_shape
from ..qarrays.composite_qarray import CompositeQArray, CompositeTerm, get_composite
from ..qarrays.dense_dataarray import DenseDataArray
from ..qarrays.materialized_qarray import MaterializedQArray
from ..qarrays.qarray import QArray, QArrayLike, get_dims
from ..qarrays.sparsedia_dataarray import SparseDIADataArray
from ..qarrays.sparsedia_primitives import (
    lindbladian_sparsedia,
    tracemm_sparsedia_array,
)
from ..qarrays.utils import asqarray, init_dims, to_jax

__all__ = [
    'bloch_coordinates',
    'braket',
    'cosm',
    'dag',
    'dissipator',
    'entropy_vn',
    'entropy_relative',
    'expect',
    'expm',
    'fidelity',
    'purity',
    'isbra',
    'isdm',
    'isherm',
    'isket',
    'isop',
    'lindbladian',
    'norm',
    'overlap',
    'powm',
    'proj',
    'ptrace',
    'sinm',
    'tensor',
    'tobra',
    'todm',
    'toket',
    'trace',
    'tracemm',
    'unit',
    'signm',
]


def dag(x: QArrayLike) -> QArray:
    r"""Returns the adjoint (complex conjugate transpose) of a matrix.

    Args:
        x (qarray-like of shape (..., m, n)): Matrix.

    Returns:
       (qarray of shape (..., n, m)): Adjoint of `x`.

    Note-: Equivalent syntax
        This function is equivalent to `x.mT.conj()`.

    Examples:
        >>> dq.fock(2, 0)
        QArray: shape=(2, 1), dims=(2,), dtype=complex64, layout=dense
        [[1.+0.j]
         [0.+0.j]]
        >>> dq.dag(dq.fock(2, 0))
        QArray: shape=(1, 2), dims=(2,), dtype=complex64, layout=dense
        [[1.-0.j 0.-0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., m, n)')
    return x.mT.conj()


def powm(x: QArrayLike, n: int) -> QArray:
    """Returns a qarray raised to an integer matrix power.

    Args:
        x (qarray-like of shape (..., n, n)): Square matrix.
        n: Integer exponent.

    Returns:
        (qarray of shape (..., n, n)): Matrix power of `x` with exponent `n`.

    Examples:
        >>> dq.powm(dq.sigmax(), 2)
        QArray: shape=(2, 2), dims=(2,), dtype=complex64, layout=dia, ndiags=1
        [[1.+0.j   ⋅   ]
         [  ⋅    1.+0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, n)')
    return x.powm(n)


def expm(x: QArrayLike, *, max_squarings: int = 16) -> QArray:
    """Returns the matrix exponential of a qarray.

    The exponential is computed using the scaling-and-squaring approximation method.

    Args:
        x (qarray-like of shape (..., n, n)): Square matrix.
        max_squarings: Maximum number of squarings.

    Returns:
        (qarray of shape (..., n, n)): Matrix exponential of `x`.

    Note-: Equivalent JAX syntax
        This function is equivalent to
        `jax.scipy.linalg.expm(x, max_squarings=max_squarings)`.

    Examples:
        >>> dq.expm(dq.sigmaz())
        QArray: shape=(2, 2), dims=(2,), dtype=complex64, layout=dia, ndiags=1
        [[2.718+0.j     ⋅    ]
         [    ⋅     0.368+0.j]]

        >>> dq.expm(dq.sigmax())
        QArray: shape=(2, 2), dims=(2,), dtype=complex64, layout=dense
        [[1.543+0.j 1.175+0.j]
         [1.175+0.j 1.543+0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, n)')
    return x.expm(max_squarings=max_squarings)


def cosm(x: QArrayLike) -> QArray:
    r"""Returns the cosine of a qarray.

    Args:
        x (qarray-like of shape (..., n, n)): Square matrix.

    Returns:
        (qarray of shape (..., n, n)): Cosine of `x`.

    Note:
        This function uses [`jax.scipy.linalg.expm()`](https://jax.readthedocs.io/en/latest/_autosummary/jax.scipy.linalg.expm.html)
        to compute the cosine of a matrix $A$:
        $$
            \cos(A) = \frac{e^{iA} + e^{-iA}}{2}
        $$

    Examples:
        >>> dq.cosm(jnp.pi * dq.sigmax())
        QArray: shape=(2, 2), dims=(2,), dtype=complex64, layout=dense
        [[-1.+0.j  0.+0.j]
         [ 0.+0.j -1.+0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, n)')
    return 0.5 * (expm(1j * x) + expm(-1j * x))


def sinm(x: QArrayLike) -> QArray:
    r"""Returns the sine of a qarray.

    Args:
        x (qarray-like of shape (..., n, n)): Square matrix.

    Returns:
        (qarray of shape (..., n, n)): Sine of `x`.

    Note:
        This function uses [`jax.scipy.linalg.expm()`](https://jax.readthedocs.io/en/latest/_autosummary/jax.scipy.linalg.expm.html)
        to compute the sine of a matrix $A$:
        $$
            \sin(A) = \frac{e^{iA} - e^{-iA}}{2i}
        $$

    Examples:
        >>> dq.sinm(0.5 * jnp.pi * dq.sigmax())
        QArray: shape=(2, 2), dims=(2,), dtype=complex64, layout=dense
        [[0.-0.j 1.-0.j]
         [1.-0.j 0.-0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, n)')
    return -0.5j * (expm(1j * x) - expm(-1j * x))


def signm(x: QArrayLike) -> QArray:
    r"""Returns the operator sign function of a Hermitian qarray.

    The operator sign function $\mathrm{sign}(A)$ of a Hermitian matrix $A$ with
    eigendecomposition $A = U\, \text{diag}(\lambda_1,\dots,\lambda_n)\, U^\dagger$,
    with $(\lambda_1,\dots,\lambda_n)\in\R^n$ the eigenvalues of $A$, is defined by
    $$
        \mathrm{sign}(A) = U\,\mathrm{diag}(\mathrm{sign}(\lambda_1),\dots,\mathrm{sign}(\lambda_n))\,U^\dagger,
    $$
    where $\mathrm{sign}(x)$ is the sign of $x\in\R$.

    Args:
        x (qarray-like of shape (..., n, n)): Square Hermitian matrix.

    Returns:
        (qarray of shape (..., n, n)): Operator sign function of `x`.

    Note:
        The operator sign is generally dense, and is different from the element-wise
        sign of the operator.

    Examples:
        >>> dq.signm(dq.sigmax())
        QArray: shape=(2, 2), dims=(2,), dtype=complex64, layout=dense
        [[0.+0.j 1.+0.j]
         [1.+0.j 0.+0.j]]
        >>> dq.position(3)
        QArray: shape=(3, 3), dims=(3,), dtype=complex64, layout=dia, ndiags=2
        [[    ⋅     0.5  +0.j     ⋅    ]
         [0.5  +0.j     ⋅     0.707+0.j]
         [    ⋅     0.707+0.j     ⋅    ]]
        >>> dq.signm(dq.position(3))
        QArray: shape=(3, 3), dims=(3,), dtype=complex64, layout=dense
        [[-0.667+0.j  0.577+0.j  0.471+0.j]
         [ 0.577+0.j  0.   +0.j  0.816+0.j]
         [ 0.471+0.j  0.816+0.j -0.333+0.j]]
    """  # noqa: E501
    x = asqarray(x)
    x = check_hermitian(x, 'x')
    L, Q = x.asdense()._eigh()
    array = (Q * jnp.sign(L)[..., None, :]) @ Q.conj().mT
    return asqarray(array, dims=x.dims)


def trace(x: QArrayLike) -> Array:
    r"""Returns the trace of a qarray along its last two dimensions.

    Args:
        x (qarray-like of shape (..., n, n)): Qarray-like.

    Returns:
        (array of shape (...)): Trace of `x`.

    Examples:
        >>> x = jnp.ones((3, 3))
        >>> dq.trace(x)
        Array(3., dtype=float32)
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, n)')
    return x.trace()


def tracemm(x: QArrayLike, y: QArrayLike) -> Array:
    r"""Return the trace of a matrix multiplication using a fast implementation.

    The trace is computed as `sum(x * y.T)` where `*` is the element-wise product,
    instead of `trace(x @ y)` where `@` is the matrix product. Indeed, we have:

    $$
        \tr{xy} = \sum_i (xy)_{ii}
                = \sum_{i,j} x_{ij} y_{ji}
                = \sum_{i,j} x_{ij} (y^\intercal)_{ij}
                = \sum_{i,j} (x * y^\intercal)_{ij}
    $$

    Args:
        x (qarray-like of shape (..., n, n)): Qarray-like.
        y (qarray-like of shape (..., n, n)): Qarray-like.

    Returns:
        (array of shape (...)): Trace of `x @ y`.

    Note:
        The resulting time complexity for $n\times n$ matrices is $\mathcal{O}(n^2)$
        instead of $\mathcal{O}(n^3)$ with the naive formula.

    Examples:
        >>> x = jnp.ones((3, 3))
        >>> y = jnp.ones((3, 3))
        >>> dq.tracemm(x, y)
        Array(9., dtype=float32)
    """
    x = asqarray(x)
    y = asqarray(y)
    check_shape(x, 'x', '(..., n, n)')
    check_shape(y, 'y', '(..., n, n)')
    # the product of two composites stays lazy; a composite times a full matrix is
    # slower than the full matrix of the composite, which also keeps its layout
    if isinstance(x, CompositeQArray) and isinstance(y, CompositeQArray):
        return trace(x @ y)
    x, y = x._materialize(), y._materialize()
    # with one operand in sparse DIA format, only the diagonals of the other that meet
    # its diagonals are read (tr(xy) = tr(yx))
    x_data, y_data = getattr(x, 'data', None), getattr(y, 'data', None)
    x_dia = isinstance(x_data, SparseDIADataArray)
    y_dia = isinstance(y_data, SparseDIADataArray)
    if x_dia and not y_dia:
        return tracemm_sparsedia_array(x_data.offsets, x_data.diags, y.to_jax())
    if y_dia and not x_dia:
        return tracemm_sparsedia_array(y_data.offsets, y_data.diags, x.to_jax())
    # todo: fix perf
    return (x.to_jax() * y.to_jax().mT).sum((-2, -1))


def _hdim(x: QArrayLike) -> int:
    x = asqarray(x)
    return x.shape[-2] if isket(x) else x.shape[-1]


@partial(jax.jit, static_argnums=(1, 2))
def ptrace(
    x: QArrayLike, keep: int | tuple[int, ...], dims: tuple[int, ...] | None = None
) -> QArray:
    r"""Returns the partial trace of a ket, bra or density matrix.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., 1, n) or (..., n, n)): Ket, bra
            or density matrix of a composite system.
        keep (int or tuple of ints): Indices of the subsystems to keep after the
            partial trace.
        dims (tuple of ints or None): Hilbert space dimension of each subsystem.
            Defaults to `None` (`x.dims` if available, individual system `dims=(n,)`
            otherwise).

    Returns:
        (qarray of shape (..., m, m)): Density matrix (with `m <= n`).

    Note:
        The returned object is always a density matrix, even if the input is a ket or a
        bra.

    Examples:
        >>> psi_abc = dq.fock((3, 4, 5), (0, 2, 1))
        >>> psi_abc.dims
        (3, 4, 5)
        >>> psi_abc.shape
        (60, 1)
        >>> rho_a = dq.ptrace(psi_abc, 0)
        >>> rho_a.dims
        (3,)
        >>> rho_a.shape
        (3, 3)
        >>> rho_bc = dq.ptrace(psi_abc, (1, 2))
        >>> rho_bc.dims
        (4, 5)
        >>> rho_bc.shape
        (20, 20)

        If the input qarray-like `x` does not hold Hilbert space dimensions, you
        can specify them with the argument `dims`. For example, to trace out the second
        subsystem of the Bell state $(\ket{00}+\ket{11})/\sqrt2$:
        >>> bell_state = np.array([1, 0, 0, 1])[:, None] / np.sqrt(2)
        >>> bell_state.shape
        (4, 1)
        >>> dq.ptrace(bell_state, 0, dims=(2, 2))
        QArray: shape=(2, 2), dims=(2,), dtype=float32, layout=dense
        [[0.5 0. ]
         [0.  0.5]]
    """
    xdims = get_dims(x)
    x = to_jax(x)
    dims = init_dims(xdims, dims, x.shape)
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)', '(..., n, n)')

    # convert keep and dims to numpy arrays
    _keep = np.asarray([keep] if isinstance(keep, int) else keep)  # e.g. [1, 2]
    _dims = np.asarray(dims)  # e.g. [20, 2, 5]
    ndims = len(_dims)  # e.g. 3

    # check that input dimensions match
    hdim = _hdim(x)
    prod_dims = np.prod(_dims)
    if prod_dims != hdim:
        dims_prod_str = '*'.join(str(d) for d in _dims) + f'={prod_dims}'
        raise ValueError(
            'Argument `dims` must match the Hilbert space dimension of `x` of'
            f' {hdim}, but the product of its values is {dims_prod_str}.'
        )
    if np.any(_keep < 0) or np.any(_keep > len(_dims) - 1):
        raise ValueError(
            'Argument `keep` must match the Hilbert space structure specified by'
            ' `dims`.'
        )

    # sort keep
    _keep.sort()

    # create einsum alphabet
    alphabet = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'

    # compute einsum equations
    eq1 = alphabet[:ndims]  # e.g. 'abc'
    unused = iter(alphabet[ndims:])
    eq2 = ''.join(
        [next(unused) if i in _keep else eq1[i] for i in range(ndims)]
    )  # e.g. 'ade'

    bshape = x.shape[:-2]

    # trace out x over unkept dimensions
    if isket(x) or isbra(x):
        x = x.reshape(*bshape, *_dims)  # e.g. (..., 20, 2, 5)
        eq = f'...{eq1},...{eq2}'  # e.g. '...abc,...ade'
        x = jnp.einsum(eq, x, x.conj())  # e.g. (..., 2, 5, 2, 5)
    else:
        x = x.reshape(*bshape, *_dims, *_dims)  # e.g. (..., 20, 2, 5, 20, 2, 5)
        eq = f'...{eq1}{eq2}'  # e.g. '...abcade'
        x = jnp.einsum(eq, x)  # e.g. (..., 2, 5, 2, 5)

    new_dims = tuple(_dims[_keep].tolist())
    prod_new_dims = np.prod(new_dims)  # e.g. 10
    x = x.reshape(*bshape, prod_new_dims, prod_new_dims)  # e.g. (..., 10, 10)

    return asqarray(x, dims=new_dims)


def tensor(*args: QArrayLike, composite: bool | None = None) -> QArray:
    r"""Returns the tensor product of multiple kets, bras, density matrices or
    operators.

    The returned qarray shape is:

    - $(..., n, 1)$ with $n=\prod_k n_k$ if all input qarrays are kets with shape
      $(..., n_k, 1)$,
    - $(..., 1, n)$ with $n=\prod_k n_k$ if all input qarrays are bras with shape
      $(..., 1, n_k)$,
    - $(..., n, n)$ with $n=\prod_k n_k$ if all input qarrays are density matrices or
      operators with shape $(..., n_k, n_k)$.

    If `composite` is `True`, the tensor product of operators is stored as its factors
    $A_1\otimes\dots\otimes A_N$, and the $n\times n$ matrix is never built. Such a
    composite qarray behaves exactly like the full matrix, and the solvers apply it to
    a state mode by mode. Kets and bras are always stored as full vectors. See the
    [Composite qarrays](../../../documentation/basics/composite-qarrays.md) tutorial for
    more details.

    Args:
        *args (qarray-like of shape (..., n_k, 1) or (..., 1, n_k) or (..., n_k, n_k)):
            Variable length argument list of kets, bras, density matrices or operators.
        composite: Whether to store a tensor product of operators as its factors
            (`True`, `False` or `None`). If `False`, the result is a full matrix, even if
            an input is composite. If `None`, uses the default set by
            [`dq.set_composite()`][dynamiqs.set_composite].

    Returns:
        (qarray of shape (..., n, 1) or (..., 1, n) or (..., n, n)): Tensor product of
            the input qarrays.

    Examples:
        >>> psi = dq.tensor(dq.fock(3, 0), dq.fock(4, 2), dq.fock(5, 1))
        >>> psi.shape
        (60, 1)
        >>> H = dq.tensor(dq.number(3), dq.number(4), composite=True)
        >>> H
        CompositeQArray: shape=(12, 12), dims=(3, 4), dtype=complex64, layout=dia, n_terms=1
          term[0]: coeff=1.0, op_dims=((3,), (4,))
    """  # noqa: E501
    _args = [asqarray(arg) for arg in args]
    # `&` keeps a composite operand composite
    if composite is False:
        _args = [x._materialize() for x in _args]
    # the factors of a composite qarray are materialized operators
    are_operators = all(
        isinstance(x, MaterializedQArray) and x.isop() and not x.vectorized
        for x in _args
    )
    if get_composite(composite) and len(_args) > 1 and are_operators:
        # dense ⊗ dia is dense
        if len({x.layout for x in _args}) > 1:
            _args = [x.asdense() for x in _args]
        dims = tuple(d for x in _args for d in x.dims)
        # the default float coefficient would promote integer factors
        inexact = any(jnp.issubdtype(x.dtype, jnp.inexact) for x in _args)
        operators = cast(tuple[MaterializedQArray, ...], tuple(_args))
        term = CompositeTerm(operators, coeff=1.0 if inexact else 1)
        return CompositeQArray(dims=dims, terms=(term,))
    return reduce(lambda x, y: x & y, _args)  # TODO: (guilmin) use jax.lax.reduce


def expect(O: QArrayLike, x: QArrayLike) -> Array:
    r"""Returns the expectation value of an operator or list of operators on a ket, bra
    or density matrix.

    The expectation value $\braket{O}$ of an operator $O$ is computed

    - as $\braket{O}=\braket{\psi|O|\psi}$ if `x` is a ket $\ket\psi$ or bra $\bra\psi$,
    - as $\braket{O}=\tr{O\rho}$ if `x` is a density matrix $\rho$.

    Args:
        O (qarray-like of shape (nO?, n, n)): Arbitrary operator or list of _nO_
            operators.
        x (qarray-like of shape (..., n, 1) or (..., 1, n) or (..., n, n)): Ket,
            bra or density matrix.

    Returns:
        (array of shape (nO?, ...)): Complex-valued expectation value.

    Warning:
        The returned array is complex-valued. If the operator $O$ corresponds to a
        physical observable, it is Hermitian: $O^\dag=O$, and the expectation value
        is real. One can then keep only the real values of the returned array using
        `dq.expect(O, x).real`.

    Examples:
        >>> O = dq.number(16)
        >>> psi = dq.coherent(16, 2.0)
        >>> dq.expect(O, psi)
        Array(4.+0.j, dtype=complex64)
        >>> psis = [dq.fock(16, i) for i in range(5)]
        >>> dq.expect(O, psis).shape
        (5,)
        >>> Os = [dq.position(16), dq.momentum(16)]
        >>> dq.expect(Os, psis).shape
        (2, 5)
    """
    # stacking a list with composite operators would materialize them
    if isinstance(O, list | tuple) and any(isinstance(_O, CompositeQArray) for _O in O):
        Os = [asqarray(_O) for _O in O]
        for i, _O in enumerate(Os):
            check_shape(_O, f'O[{i}]', '(n, n)')
        return jnp.stack([expect(_O, x) for _O in Os])

    O = asqarray(O)
    # `vmap` maps every leaf, so the factors of a composite qarray must carry its full
    # batch shape
    if isinstance(O, CompositeQArray):
        O = O.broadcast_to(*O.shape)
    x = asqarray(x)
    check_shape(O, 'O', '(?, n, n)', subs={'?': 'nO?'})
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)', '(..., n, n)')

    f = _expect_single
    if O.ndim > 2:
        f = jax.vmap(f, in_axes=(0, None))
    return f(O, x)


def _expect_single(O: QArray, x: QArray) -> Array:
    # O: (n, n), x: (..., n, m)
    if isket(x):
        return to_jax(dag(x) @ O @ x).squeeze((-1, -2))  # <x|O|x>
    elif isbra(x):
        return to_jax(x @ O @ dag(x)).squeeze((-1, -2))
    else:
        return tracemm(O, x)  # tr(Ox)


def norm(x: QArrayLike, *, psd: bool = False) -> Array:
    r"""Returns the norm of a ket, bra, density matrix, or Hermitian matrix.

    For a ket or a bra, the returned norm is $\sqrt{\braket{\psi|\psi}}$. For a
    Hermitian matrix, the returned norm is the trace norm defined by:
    $$
        \\|A\\|_1 = \tr{\sqrt{A^\dag A}} = \sum_i |\lambda_i|
    $$
    where $\lambda_i$ are the eigenvalues of $A$. If $A$ is positive semi-definite (set
    `psd=True`), for example for a density matrix, the expression reduces to
    $\|A\|_1 =\tr{A}$.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., 1, n) or (..., n, n)): Ket, bra,
            density matrix, or Hermitian matrix.
        psd: Whether `x` is a positive semi-definite matrix. If `True`, returns the
            trace of `x`, otherwise computes the eigenvalues of `x` to evaluate the
            norm.

    Returns:
        (array of shape (...)): Real-valued norm of `x`.

    Examples:
        For a ket:
        >>> psi = dq.fock(4, 0) + dq.fock(4, 1)
        >>> dq.norm(psi)
        Array(1.414, dtype=float32)

        For a density matrix:
        >>> rho = dq.fock_dm(4, 0) + dq.fock_dm(4, 1) + dq.fock_dm(4, 2)
        >>> dq.norm(rho)
        Array(3., dtype=float32)

    See also:
        - [`dq.unit()`][dynamiqs.unit]: normalize a ket, bra, density matrix, or
            Hermitian matrix to unit norm.
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)', '(..., n, n)')

    if isket(x) or isbra(x):
        return jnp.sqrt((jnp.abs(x.to_jax()) ** 2).sum((-2, -1)))

    if psd:
        return trace(x).real

    x = check_hermitian(x, 'x')
    eigvals = x._eigvalsh()
    return jnp.abs(eigvals).sum(-1)


def unit(x: QArrayLike, *, psd: bool = False) -> QArray:
    r"""Normalize a ket, bra, density matrix or Hermitian matrix to unit norm.

    The returned object is divided by its norm (see [`dq.norm()`][dynamiqs.norm]).

    Args:
        x (qarray-like of shape (..., n, 1) or (..., 1, n) or (..., n, n)): Ket, bra
            or density matrix.
        psd: Whether `x` is a positive semi-definite matrix (see
            [`dq.norm()`][dynamiqs.norm]).

    Returns:
        (qarray of shape (..., n, 1) or (..., 1, n) or (..., n, n)): Normalized ket,
            bra or density matrix.

    Examples:
        >>> psi = dq.fock(4, 0) + dq.fock(4, 1)
        >>> psi.norm()
        Array(1.414, dtype=float32)
        >>> psi = dq.unit(psi)
        >>> psi.norm()
        Array(1., dtype=float32)

    See also:
        - [`dq.norm()`][dynamiqs.norm]: returns the norm of a ket, bra, density matrix,
            or Hermitian matrix.
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)', '(..., n, n)')
    return x / norm(x, psd=psd)[..., None, None]


def dissipator(L: QArrayLike, rho: QArrayLike) -> QArray:
    r"""Applies the Lindblad dissipation superoperator to a density matrix.

    The dissipation superoperator $\mathcal{D}[L]$ is defined by:
    $$
        \mathcal{D}[L] (\rho) = L\rho L^\dag - \frac{1}{2}L^\dag L \rho
        - \frac{1}{2}\rho L^\dag L.
    $$

    Args:
        L (qarray-like of shape (..., n, n)): Jump operator.
        rho (qarray-like of shape (..., n, n)): Density matrix.

    Returns:
        (qarray of shape (..., n, n)): Resulting operator (it is not a density matrix).

    Examples:
        >>> L = dq.destroy(4)
        >>> rho = dq.fock_dm(4, 2)
        >>> dq.dissipator(L, rho)
        QArray: shape=(4, 4), dims=(4,), dtype=complex64, layout=dense
        [[ 0.+0.j  0.+0.j  0.+0.j  0.+0.j]
         [ 0.+0.j  2.+0.j  0.+0.j  0.+0.j]
         [ 0.+0.j  0.+0.j -2.+0.j  0.+0.j]
         [ 0.+0.j  0.+0.j  0.+0.j  0.+0.j]]

    See also:
        - [`dq.sdissipator()`][dynamiqs.sdissipator]: returns the dissipation
            superoperator in matrix form (vectorized).
    """
    L = asqarray(L)
    rho = asqarray(rho)
    check_shape(L, 'L', '(..., n, n)')
    check_shape(rho, 'rho', '(..., n, n)')

    Ldag = dag(L)
    LdagL = Ldag @ L
    return asqarray(L @ rho @ Ldag - 0.5 * LdagL @ rho - 0.5 * rho @ LdagL)


def lindbladian(
    H: QArrayLike, jump_ops: Sequence[QArrayLike], rho: QArrayLike
) -> QArray:
    r"""Applies the Lindbladian superoperator to a density matrix.

    The Lindbladian superoperator $\mathcal{L}$ is defined by:
    $$
        \mathcal{L} (\rho) = -i[H,\rho] + \sum_{k=1}^N \mathcal{D}[L_k] (\rho),
    $$

    where $H$ is the system Hamiltonian, $\{L_k\}$ is a set of $N$ jump operators
    (arbitrary operators) and $\mathcal{D}[L]$ is the Lindblad dissipation superoperator
    (see [`dq.dissipator()`][dynamiqs.dissipator]).

    Args:
        H (qarray-like of shape (..., n, n)): Hamiltonian.
        jump_ops (list of qarray-like, each of shape (..., n, n)): List of jump
            operators.
        rho (qarray-like of shape (..., n, n)): Density matrix.

    Returns:
        (qarray of shape (..., n, n)): Resulting operator (it is not a density matrix).

    Note:
        This superoperator is also sometimes called *Liouvillian*.

    Examples:
        >>> a = dq.destroy(4)
        >>> H = a.dag() @ a
        >>> L = [a, a.dag() @ a]
        >>> rho = dq.fock_dm(4, 1)
        >>> dq.lindbladian(H, L, rho)
        QArray: shape=(4, 4), dims=(4,), dtype=complex64, layout=dense
        [[ 1.+0.j  0.+0.j  0.+0.j  0.+0.j]
         [ 0.+0.j -1.+0.j  0.+0.j  0.+0.j]
         [ 0.+0.j  0.+0.j  0.+0.j  0.+0.j]
         [ 0.+0.j  0.+0.j  0.+0.j  0.+0.j]]

    See also:
        - [`dq.slindbladian()`][dynamiqs.slindbladian]: returns the Lindbladian
            superoperator in matrix form (vectorized).
    """
    H = asqarray(H)
    _jump_ops = [asqarray(L) for L in jump_ops]
    rho = asqarray(rho)

    # === check H shape
    check_shape(H, 'H', '(..., n, n)')

    # === check jump_ops shape
    for i, L in enumerate(_jump_ops):
        check_shape(L, f'jump_ops[{i}]', '(..., n, n)')

    # === check rho shape
    check_shape(rho, 'rho', '(..., n, n)')

    if all(
        isinstance(getattr(x, 'data', None), SparseDIADataArray)
        for x in [H, *_jump_ops]
    ):
        half_LdL = 0.5 * sum([L.dag() @ L for L in _jump_ops])
        fused = lindbladian_sparsedia_terms(
            -1j * H - half_LdL, 1j * H - half_LdL, _jump_ops, rho
        )
        if fused is not None:
            return fused

    return asqarray(
        -1j * H @ rho + 1j * rho @ H + sum([dissipator(L, rho) for L in _jump_ops])
    )


def lindbladian_sparsedia_terms(
    A: QArray, B: QArray, jump_ops: list[QArray], rho: QArray
) -> QArray | None:
    r"""Returns $A\rho + \rho B + \sum_k L_k \rho L_k^\dag$, computed by
    `lindbladian_sparsedia`, if $A$, $B$ and the $L_k$ are in sparse DIA format and
    $\rho$ is dense. Returns None otherwise.

    With $A = -iH - \frac12\sum_k L_k^\dag L_k$ and $B = iH - \frac12\sum_k L_k^\dag
    L_k$, this is the Lindbladian.
    """
    operand_data = [getattr(x, 'data', None) for x in [A, B, *jump_ops]]
    rho_data = getattr(rho, 'data', None)
    if not (
        all(isinstance(d, SparseDIADataArray) for d in operand_data)
        and isinstance(rho_data, DenseDataArray)
        and rho.shape[-1] == rho.shape[-2]
    ):
        return None
    a, b, *ls = cast(list[SparseDIADataArray], operand_data)
    out = lindbladian_sparsedia(
        (a.offsets, a.diags),
        (b.offsets, b.diags),
        [(l.offsets, l.diags) for l in ls],
        rho_data.data,
    )
    return MaterializedQArray(rho.dims, False, DenseDataArray(out))


def isket(x: QArrayLike) -> bool:
    r"""Returns True if the qarray is in the format of a ket.

    Args:
        x (qarray-like of shape (...)): Qarray-like.

    Returns:
        (bool): True if the last dimension of `x` is 1, False otherwise.

    Examples:
        >>> dq.isket(jnp.ones((3, 1)))
        True
        >>> dq.isket(jnp.ones((5, 3, 1)))
        True
        >>> dq.isket(jnp.ones((3, 3)))
        False
    """
    x = asqarray(x)
    return x.shape[-1] == 1


def isbra(x: QArrayLike) -> bool:
    r"""Returns True if the qarray is in the format of a bra.

    Args:
        x (qarray-like of shape (...)): Qarray-like.

    Returns:
        (bool): True if the second to last dimension of `x` is 1, False otherwise.

    Examples:
        >>> dq.isbra(jnp.ones((1, 3)))
        True
        >>> dq.isbra(jnp.ones((5, 1, 3)))
        True
        >>> dq.isbra(jnp.ones((3, 3)))
        False
    """
    x = asqarray(x)
    return x.shape[-2] == 1


def isdm(x: QArrayLike) -> bool:
    r"""Returns True if the qarray is in the format of a density matrix.

    Args:
        x (qarray-like of shape (...)): Qarray-like.

    Returns:
        (bool): True if the last two dimensions of `x` are equal, False otherwise.

    Examples:
        >>> dq.isdm(jnp.ones((3, 3)))
        True
        >>> dq.isdm(jnp.ones((5, 3, 3)))
        True
        >>> dq.isdm(jnp.ones((3, 1)))
        False
    """
    x = asqarray(x)
    return x.shape[-1] == x.shape[-2]


def isop(x: QArrayLike) -> bool:
    r"""Returns True if the qarray is in the format of an operator.

    Args:
        x (qarray-like of shape (...)): Qarray-like.

    Returns:
        (bool): True if the last two dimensions of `x` are equal, False otherwise.

    Examples:
        >>> dq.isop(jnp.ones((3, 3)))
        True
        >>> dq.isop(jnp.ones((5, 3, 3)))
        True
        >>> dq.isop(jnp.ones((3, 1)))
        False
    """
    x = asqarray(x)
    return x.shape[-1] == x.shape[-2]


def isherm(x: QArrayLike, rtol: float = 1e-5, atol: float = 1e-8) -> Array:
    r"""Returns True if the qarray is Hermitian.

    Args:
        x (qarray-like of shape (..., n, n)): Qarray-like.
        rtol: Relative tolerance of the check.
        atol: Absolute tolerance of the check.

    Returns:
        (array of shape ()): True if `x` is Hermitian, False otherwise. For a batched
            `x`, a single boolean is returned, which is True only if every matrix of
            the batch is Hermitian.

    Examples:
        >>> dq.isherm(jnp.eye(3))
        Array(True, dtype=bool)
        >>> dq.isherm([[0, 1j], [1j, 0]])
        Array(False, dtype=bool)

        For a batched input, a single boolean is returned:
        >>> dq.isherm([dq.sigmax(), dq.sigmay(), dq.sigmap()])
        Array(False, dtype=bool)
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, n)')
    return x.isherm(rtol=rtol, atol=atol)


def toket(x: QArrayLike) -> QArray:
    r"""Returns the ket representation of a pure quantum state.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., 1, n)): Ket or bra.

    Returns:
        (qarray of shape (..., n, 1)): Ket.

    Examples:
        >>> psi = dq.fock(3, 0).tobra()  # shape: (1, 3)
        >>> psi
        QArray: shape=(1, 3), dims=(3,), dtype=complex64, layout=dense
        [[1.-0.j 0.-0.j 0.-0.j]]
        >>> dq.toket(psi)  # shape: (3, 1)
        QArray: shape=(3, 1), dims=(3,), dtype=complex64, layout=dense
        [[1.+0.j]
         [0.+0.j]
         [0.+0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)')

    if isbra(x):
        return dag(x)
    else:
        return x


def tobra(x: QArrayLike) -> QArray:
    r"""Returns the bra representation of a pure quantum state.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., 1, n)): Ket or bra.

    Returns:
        (qarray of shape (..., 1, n)): Bra.

    Examples:
        >>> psi = dq.fock(3, 0)  # shape: (3, 1)
        >>> psi
        QArray: shape=(3, 1), dims=(3,), dtype=complex64, layout=dense
        [[1.+0.j]
         [0.+0.j]
         [0.+0.j]]
        >>> dq.tobra(psi)  # shape: (1, 3)
        QArray: shape=(1, 3), dims=(3,), dtype=complex64, layout=dense
        [[1.-0.j 0.-0.j 0.-0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)')

    if isbra(x):
        return x
    else:
        return dag(x)


def todm(x: QArrayLike) -> QArray:
    r"""Returns the density matrix representation of a quantum state.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., 1, n) or (..., n, n)): Ket, bra
            or density matrix.

    Returns:
        (qarray of shape (..., n, n)): Density matrix.

    Note:
        This function is an alias of [`dq.proj()`][dynamiqs.proj]. If `x` is already a
        density matrix, it is returned directly.

    Examples:
        >>> psi = dq.fock(3, 0)  # shape: (3, 1)
        >>> psi
        QArray: shape=(3, 1), dims=(3,), dtype=complex64, layout=dense
        [[1.+0.j]
         [0.+0.j]
         [0.+0.j]]
        >>> dq.todm(psi)  # shape: (3, 3)
        QArray: shape=(3, 3), dims=(3,), dtype=complex64, layout=dense
        [[1.+0.j 0.+0.j 0.+0.j]
         [0.+0.j 0.+0.j 0.+0.j]
         [0.+0.j 0.+0.j 0.+0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)', '(..., n, n)')

    if isbra(x) or isket(x):
        return proj(x)
    else:
        return x


def proj(x: QArrayLike) -> QArray:
    r"""Returns the projection operator onto a pure quantum state.

    The projection operator onto the state $\ket\psi$ is defined as
    $P_{\ket\psi} = \ket\psi\bra\psi$.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., 1, n)): Ket or bra.

    Returns:
        (qarray of shape (..., n, n)): Projection operator.

    Examples:
        >>> psi = dq.fock(3, 0)
        >>> dq.proj(psi)
        QArray: shape=(3, 3), dims=(3,), dtype=complex64, layout=dense
        [[1.+0.j 0.+0.j 0.+0.j]
         [0.+0.j 0.+0.j 0.+0.j]
         [0.+0.j 0.+0.j 0.+0.j]]
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., 1, n)')

    if isbra(x):
        return asqarray(dag(x) @ x)
    else:
        return asqarray(x @ dag(x))


def braket(x: QArrayLike, y: QArrayLike) -> Array:
    r"""Returns the inner product $\braket{\psi|\varphi}$ between two kets.

    Args:
        x (qarray-like of shape (..., n, 1)): Left-side ket.
        y (qarray-like of shape (..., n, 1)): Right-side ket.

    Returns:
        (array of shape (...)): Complex-valued inner product.

    Examples:
        >>> fock0 = dq.fock(3, 0)
        >>> fock01 = (dq.fock(3, 0) + dq.fock(3, 1)).unit()
        >>> dq.braket(fock0, fock01)
        Array(0.707+0.j, dtype=complex64)
    """
    x = asqarray(x)
    y = asqarray(y)
    check_shape(x, 'x', '(..., n, 1)')
    check_shape(y, 'y', '(..., n, 1)')

    return to_jax(dag(x) @ y).squeeze((-1, -2))


def overlap(x: QArrayLike, y: QArrayLike) -> Array:
    r"""Returns the overlap between two quantum states.

    The overlap is computed

    - as $\lvert\braket{\psi|\varphi}\rvert^2$ if both arguments are kets $\ket\psi$
      and $\ket\varphi$,
    - as $\lvert\bra\psi \rho \ket\psi\rvert$ if one argument is a ket $\ket\psi$ and
      the other is a density matrix $\rho$,
    - as $\tr{\rho^\dag\sigma}$ if both arguments are density matrices $\rho$ and
      $\sigma$.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density matrix.
        y (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density matrix.

    Returns:
        (array of shape (...)): Real-valued overlap.

    Examples:
        >>> fock0 = dq.fock(3, 0)
        >>> dq.overlap(fock0, fock0)
        Array(1., dtype=float32)
        >>> fock01_dm = 0.5 * (dq.fock_dm(3, 0) + dq.fock_dm(3, 1))
        >>> dq.overlap(fock0, fock01_dm)
        Array(0.5, dtype=float32)
    """
    x = asqarray(x)
    y = asqarray(y)
    check_shape(x, 'x', '(..., n, 1)', '(..., n, n)')
    check_shape(y, 'y', '(..., n, 1)', '(..., n, n)')

    if isket(x) and isket(y):
        return jnp.abs(to_jax(dag(x) @ y).squeeze((-1, -2))) ** 2
    elif isket(x):
        return jnp.abs(to_jax(dag(x) @ y @ x).squeeze((-1, -2)))
    elif isket(y):
        return jnp.abs(to_jax(dag(y) @ x @ y).squeeze((-1, -2)))
    else:
        return tracemm(dag(x), y).real


def fidelity(x: QArrayLike, y: QArrayLike) -> Array:
    r"""Returns the fidelity of two states, kets or density matrices.

    The fidelity is computed

    - as $F(\ket\psi,\ket\varphi)=\left|\braket{\psi|\varphi}\right|^2$ if both
      arguments are kets,
    - as $F(\ket\psi,\rho)=\lvert\braket{\psi|\rho|\psi}\rvert$ if one argument is a
      ket and the other is a density matrix,
    - as $F(\rho,\sigma)=\tr{\sqrt{\sqrt\rho\sigma\sqrt\rho}}^2$ if both arguments are
      density matrices.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density matrix.
        y (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density matrix.

    Returns:
        (array of shape (...)): Real-valued fidelity.

    Warning:
        This definition is different from `qutip.fidelity()` which uses the square root
        fidelity $F_\text{qutip} = \sqrt{F}$.

    Examples:
        >>> fock0 = dq.fock(3, 0)
        >>> dq.fidelity(fock0, fock0)
        Array(1., dtype=float32)
        >>> fock01_dm = 0.5 * (dq.fock_dm(3, 1) + dq.fock_dm(3, 0))
        >>> dq.fidelity(fock01_dm, fock01_dm)
        Array(1., dtype=float32)
        >>> dq.fidelity(fock0, fock01_dm)
        Array(0.5, dtype=float32)
    """
    x = asqarray(x)
    y = asqarray(y)
    check_shape(x, 'x', '(..., n, 1)', '(..., n, n)')
    check_shape(y, 'y', '(..., n, 1)', '(..., n, n)')

    if isket(x) or isket(y):
        return overlap(x, y)
    else:
        return _dm_fidelity(x, y)


def _dm_fidelity(x: QArray, y: QArray) -> Array:
    # returns the fidelity of two density matrices: Tr[sqrt(sqrt(x) @ y @ sqrt(x))]^2
    # x: (..., n, n), y: (..., n, n) -> (...)

    # Note that the fidelity can be rewritten as Tr[sqrt(x @ y)]^2 (see
    # https://arxiv.org/abs/2211.02623). This is cheaper numerically, we just compute
    # the eigenvalues w_i of the matrix product x @ y and compute the fidelity as
    # F = (\sum_i \sqrt{w_i})^2.

    # note that we can't use `eigvalsh` here because x @ y is not necessarily Hermitian
    w = asqarray(x @ y)._eigvals().real
    # we set small negative eigenvalues errors to zero to avoid `nan` propagation
    w = jnp.where(w < 0, 0, w)
    return jnp.sqrt(w).sum(-1) ** 2


def purity(x: QArrayLike) -> Array:
    r"""Returns the purity of a ket or density matrix.

    For a ket (a pure state), the purity is $1$. For a density matrix $\rho$, it is
    defined by $\tr{\rho^2}$.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density matrix.

    Returns:
        (array of shape (...)): Real-valued purity.

    Examples:
        >>> psi = dq.fock(2, 0)
        >>> dq.purity(psi)
        Array(1., dtype=float32)
        >>> rho = (dq.fock_dm(2, 0) + dq.fock_dm(2, 1)).unit()
        >>> dq.purity(rho)
        Array(0.5, dtype=float32)
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., n, n)')
    if x.isket():
        return jnp.ones(x.shape[:-2])
    return tracemm(x, x).real


def entropy_vn(x: QArrayLike) -> Array:
    r"""Returns the von Neumann entropy of a ket or density matrix.

    It is defined by $S(\rho) = -\tr{\rho \ln \rho}$.

    Args:
        x (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density matrix.

    Returns:
        (array of shape (...)): Real-valued von Neumann entropy.

    Examples:
        >>> rho = (dq.fock_dm(2, 0) + dq.fock_dm(2, 1)).unit()
        >>> dq.entropy_vn(rho)
        Array(0.693, dtype=float32)
        >>> psis = [dq.fock(16, i) for i in range(5)]
        >>> dq.entropy_vn(psis).shape
        (5,)
    """
    x = asqarray(x)
    check_shape(x, 'x', '(..., n, 1)', '(..., n, n)')

    if isket(x):
        return jnp.zeros(x.shape[:-2])

    # compute sum(w_i log(w_i)) where w_i are rho's eigenvalues
    w = x._eigvalsh()
    # we set small negative or null eigenvalues to 1.0 to avoid `nan` propagation
    w = jnp.where(w <= 0, 1.0, w)
    return -(w * jnp.log(w)).sum(-1)


def entropy_relative(rho: QArrayLike, sigma: QArrayLike) -> Array:
    r"""Returns the quantum relative entropy between two kets or density matrices.

    It is defined by $S_{KL}(\rho || \sigma) = \tr{\rho (\ln \rho - \ln \sigma)}$.

    Args:
        rho (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density matrix.
        sigma (qarray-like of shape (..., n, 1) or (..., n, n)): Ket or density
            matrix.

    Returns:
        (array of shape (...)): Real-valued quantum relative entropy.

    Note:
        The relative entropy is not symmetric.

    Warning:
        Eigenvalues within their rounding error are treated as null. This error is
        relative for a diagonal matrix, and up to about $n\epsilon$ otherwise, with
        $\epsilon$ the machine precision of the data type. The result is infinite if the
        weight of $\rho$ outside the support of $\sigma$ exceeds $n\epsilon$.

    Examples:
        State with respect to itself:
        >>> rho = dq.fock_dm(2, 0)  # |0><0|
        >>> dq.entropy_relative(rho, rho)
        Array(0., dtype=float32)

        Pure state with respect to a maximally mixed state, and vice versa:
        >>> pure = dq.fock_dm(2, 0)  # |0><0|
        >>> maximally_mixed = (dq.fock_dm(2, 0) + dq.fock_dm(2, 1)).unit()  # I/2
        >>> dq.entropy_relative(pure, maximally_mixed)  # ln 2 ~= 0.693
        Array(0.693, dtype=float32)
        >>> dq.entropy_relative(maximally_mixed, pure)  # support mismatch -> +∞
        Array(inf, dtype=float32)

        Pure state with respect to diagonal state in same basis:
        >>> rho = dq.fock_dm(2, 0)  # |0><0|
        >>> w = 0.3
        >>> sigma = w * dq.fock_dm(2, 0) + (1 - w) * dq.fock_dm(2, 1)
        >>> dq.entropy_relative(rho, sigma)
        Array(1.204, dtype=float32)
        >>> -jnp.log(w)
        Array(1.204, dtype=float32, weak_type=True)

        Orthogonal pure states:
        >>> rho = dq.fock_dm(2, 1)  # |1><1|
        >>> sigma = dq.fock_dm(2, 0)  # |0><0|
        >>> dq.entropy_relative(rho, sigma)
        Array(inf, dtype=float32)
    """
    # convert inputs to internal array type and validate shapes
    rho = asqarray(rho)
    sigma = asqarray(sigma)
    check_shape(rho, 'rho', '(..., n, 1)', '(..., n, n)')
    check_shape(sigma, 'sigma', '(..., n, 1)', '(..., n, n)')

    # promote kets to density operators
    rho = todm(rho)
    sigma = todm(sigma)

    # spectral decompositions:
    #   rho  = Σ_i r_i |r_i⟩⟨r_i|
    #   sigma= Σ_j s_j |s_j⟩⟨s_j|
    # rvals/svals: eigenvalues r_i, s_j  (last axis)
    # rvecs/svecs: eigenvectors |r_i⟩, |s_j⟩ as columns (last two axes form matrices)
    # snull/rnull: which eigenvalues are null
    svals, svecs, snull = _eigh_null(sigma.to_jax())
    rvals, rvecs, rnull = _eigh_null(rho.to_jax())

    # overlap probabilities between eigenbases: P_{ij} = |⟨r_i|s_j⟩|^2
    # we form the matrix of overlaps ⟨r_i|s_j⟩ as rvecs† svecs.
    # using .mT (matrix transpose) with a conjugate on svecs is equivalent
    # up to a global conjugation, and taking |·|^2 removes that phase anyway.
    P = jnp.abs(rvecs.mT @ svecs.conj()) ** 2  # shape (..., n, n)

    # null eigenvalues are replaced by 1 before the log, which keeps the gradient finite
    nrvals = jnp.where(rnull, 1, rvals)
    nsvals = jnp.where(snull, 1, svals)

    # E_i = Σ_j P_{ij} log s_j, summed over the support of sigma
    E = (P * jnp.log(nsvals)[..., None, :]).sum(-1)  # shape (..., n)

    # S = Σ_i r_i (log r_i - E_i), summed over the support of rho
    S = jnp.where(rnull, 0, nrvals * (jnp.log(nrvals) - E)).sum(-1)  # shape (...)

    # weight of rho outside the support of sigma: Σ_i r_i Σ_{j, s_j = 0} P_{ij}
    outside = (P * snull[..., None, :]).sum(-1)  # shape (..., n)
    weight = jnp.where(rnull, 0, rvals * outside).sum(-1)  # shape (...)

    tol = rvals.shape[-1] * jnp.finfo(rvals.dtype).eps
    return jnp.where(weight > tol, jnp.inf, S)


def _eigh_null(x: Array) -> tuple[Array, Array, Array]:
    # The eigenvalues and eigenvectors of a density matrix, and which eigenvalues are
    # null. A null eigenvalue comes out of the eigensolver as a rounding error of either
    # sign, and so can a small one. So each eigenvalue is computed again as v† x v. Its
    # rounding error is relative to the size of its terms: the small eigenvalues of a
    # diagonal x are exact. The rounding error on v itself adds a term in tol².
    vecs = jnp.linalg.eigh(x)[1]
    vals = (vecs.conj() * (x @ vecs)).sum(-2).real
    size = (jnp.abs(vecs) * (jnp.abs(x) @ jnp.abs(vecs))).sum(-2)
    tol = vals.shape[-1] * jnp.finfo(vals.dtype).eps
    return vals, vecs, vals <= tol * size + tol**2


def bloch_coordinates(x: QArrayLike) -> Array:
    r"""Returns the spherical coordinates $(r, \theta, \phi)$ of a ket or density matrix
    on the Bloch sphere.

    The coordinates are such that
    $$
        \begin{cases}
            0\leq r \leq 1, \\\\
            0\leq\theta\leq\pi, \\\\
            0\leq\phi<2\pi.
        \end{cases}
    $$

    By convention, we choose $\phi=0$ if $\theta=0$, and $\theta=\phi=0$ if $r=0$.

    Args:
        x (qarray-like of shape (2, 1) or (2, 2)): Ket or density matrix.

    Returns:
        (array of shape (3,)): Spherical coordinates $(r, \theta, \phi)$.

    Examples:
        The state $\ket0$ is on the north pole at coordinates
        $(r,\theta,\phi) = (1,0,0)$:
        >>> x = dq.basis(2, 0)
        >>> dq.bloch_coordinates(x)
        Array([1., 0., 0.], dtype=float32)

        The state $\ket1$ is on the south pole at coordinates
        $(r,\theta,\phi) = (1,\pi,0)$:
        >>> x = dq.basis(2, 1)
        >>> dq.bloch_coordinates(x)
        Array([1.   , 3.142, 0.   ], dtype=float32)

        The state $\ket+=(\ket0+\ket1)/\sqrt2$ is aligned with the $x$-axis at
        coordinates $(r,\theta,\phi) = (1,\pi/2,0)$:
        >>> plus = dq.unit(dq.basis(2, 0) + dq.basis(2, 1))
        >>> dq.bloch_coordinates(plus)
        Array([1.   , 1.571, 0.   ], dtype=float32)

        The state $\ket-=(\ket0-\ket1)/\sqrt2$ is aligned with the $-x$-axis at
        coordinates $(r,\theta,\phi) = (1,\pi/2,\pi)$:
        >>> minus = dq.unit(dq.basis(2, 0) - dq.basis(2, 1))
        >>> dq.bloch_coordinates(minus)
        Array([1.   , 1.571, 3.142], dtype=float32)

        A fully mixed state $\rho=0.5\ket0\bra0+0.5\ket1\bra1$ is at the center of the
        sphere at coordinates $(r,\theta,\phi) = (0,0,0)$:
        >>> x = 0.5 * dq.basis_dm(2, 0) + 0.5 * dq.basis_dm(2, 1)
        >>> dq.bloch_coordinates(x)
        Array([0., 0., 0.], dtype=float32)

        A partially mixed state $\rho=0.75\ket0\bra0 + 0.25\ket1\bra1$ is halfway
        between the sphere center and the north pole at coordinates
        $(r,\theta,\phi) = (0.5,0,0)$:
        >>> x = 0.75 * dq.basis_dm(2, 0) + 0.25 * dq.basis_dm(2, 1)
        >>> dq.bloch_coordinates(x)
        Array([0.5, 0. , 0. ], dtype=float32)
    """
    x = to_jax(x)  # todo: temporary fix
    check_shape(x, 'x', '(2, 1)', '(2, 2)')

    if isket(x):
        # Quick derivation: x = a |0> + b |1> with a = ra e^{i ta} and b = rb e^{i tb},
        # where ra^2 + rb^2 = 1. The state remains unchanged by a phase factor, so
        # e^{-i ta} x = ra |0> + rb e^{i (tb - ta)} |1>
        #             = cos(theta/2) |0> + e^{i phi} sin(theta/2) |1>
        # with theta = 2 * acos(ra) and phi = tb - ta (if rb != 0 else 0)
        a, b = x[:, 0]
        ra, ta = jnp.abs(a), jnp.angle(a)
        rb, tb = jnp.abs(b), jnp.angle(b)
        r = 1  # for a pure state
        theta = 2 * jnp.acos(ra)
        phi = jax.lax.select(rb != 0, tb - ta, 0.0)

    else:
        # cartesian coordinates
        # see https://en.wikipedia.org/wiki/Bloch_sphere#u,_v,_w_representation
        rx = 2 * x[0, 1].real
        ry = 2 * x[1, 0].imag
        rz = (x[0, 0] - x[1, 1]).real

        # spherical coordinates
        r = jnp.linalg.norm(jnp.array([rx, ry, rz]))
        theta = jax.lax.select(r == 0, 0.0, jnp.arccos(rz / r))
        phi = jax.lax.select(r == 0, 0.0, jnp.arctan2(ry, rx))

    # map phi to [0, 2pi[
    phi = phi % (2 * jnp.pi)

    return jnp.array([r, theta, phi])
