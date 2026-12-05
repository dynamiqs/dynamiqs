from __future__ import annotations

import warnings
from functools import partial
from typing import cast

import diffrax as dx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
from jax import Array
from jaxtyping import DTypeLike, PyTree, Scalar

from ..._checks import check_hermitian
from ...method import (
    Dopri5,
    Dopri8,
    Euler,
    Kvaerno3,
    Kvaerno5,
    LinearSolver,
    LowRank,
    Tsit5,
    _DEFixedStep,
)
from ...qarrays.qarray import QArray
from ...qarrays.utils import asqarray
from ...result import MESolveLowRankResult, Result, SolveSaved
from .._utils import assert_method_supported, ispwc
from .abstract_integrator import BaseIntegrator
from .diffrax_integrator import AdaptiveStepInfos, FixedStepInfos, call_diffeqsolve
from .interfaces import MEInterface, SolveInterface
from .save_mixin import SolveSaveMixin

# An explicit Runge-Kutta step of size dt is stable for a mode that decays at rate
# lambda only while dt * lambda stays inside the stability region of the method, which
# crosses the negative real axis at 3.51 (Tsit5), 3.31 (Dopri5) and 5.17 (Dopri8). The
# values below are 6% smaller: the margin covers modes off the real axis and the
# estimate of the rate, which a power iteration finds a few percent too small.
_STABLE_DECAY_PER_STEP = {Tsit5: 3.3, Dopri5: 3.1, Dopri8: 4.85}


def _cholesky_qr2(A: Array) -> tuple[Array, Array]:
    # Reduced QR factorization of a tall A (n x r) by CholeskyQR2 (Yamamoto et al.,
    # ETNA 44, 306, 2015): R from the Cholesky factorization of A^dag A and Q = A R^-1,
    # repeated once on Q to make it orthonormal to round-off. As accurate as the
    # Householder QR for cond(A) up to ~1e7, and made of matrix products instead of
    # column-by-column reflections. Where a Cholesky factorization fails (cond(A)
    # above ~1e8, e.g. trial stages of a rejected step), the Gram matrix is shifted
    # as in shifted CholeskyQR (Fukaya et al., SIAM J. Sci. Comput. 42, A477, 2020),
    # so that Q R = A still holds and no NaN reaches the step-size controller.
    n, rank = A.shape
    eye = jnp.eye(rank, dtype=A.dtype)
    unit_roundoff = jnp.finfo(A.dtype).eps / 2

    def cholesky_r(gram: Array) -> tuple[Array, Array]:
        # upper-triangular R with R^dag R = gram, and R^-1
        shift = 11 * rank * (n + rank + 1) * unit_roundoff * jnp.trace(gram).real
        lower, shifted = jnp.linalg.cholesky(jnp.stack([gram, gram + shift * eye]))
        lower = jnp.where(jnp.all(jnp.isfinite(lower)), lower, shifted)
        lower_inv = jsp_linalg.solve_triangular(lower, eye, lower=True)
        return lower.conj().T, lower_inv.conj().T

    r1, r1_inv = cholesky_r(_gram(A))
    q1 = A @ r1_inv
    r2, r2_inv = cholesky_r(_gram(q1))
    return q1 @ r2_inv, r2 @ r1


def _gram(A: Array) -> Array:
    # A^dag A. On GPU, a single product sums the n terms of an entry with a rounding
    # error that grows with n (CholeskyQR2's least-squares solves ~1.4x less accurate
    # than Householder's at n = 21952), and XLA merges it with the other products of
    # A by concatenating their operands, dense n x n operators included, at every
    # evaluation. Summing the Gram matrices of blocks of 128 rows avoids both.
    if jax.default_backend() != 'gpu':
        return A.conj().T @ A
    n, rank = A.shape
    blocks = jnp.pad(A, ((0, -n % 128), (0, 0))).reshape(-1, 128, rank)
    return (blocks.conj().mT @ blocks).sum(0)


def _qr_cache(A: Array) -> tuple[Array, Array]:
    # Cache the QR factorization once per vector-field evaluation.
    # We do this explicitly so that AD uses the JVP rule below instead of
    # differentiating through the QR decomposition.
    # CholeskyQR2 needs cond(A) below ~1e8 in double precision, but ~3e3 in single
    # precision, less than the factors' (1/perturbation_scale = 1e5 at t0 by default)
    if A.dtype == jnp.complex128:
        q, r = _cholesky_qr2(A)
    else:
        q, r = jnp.linalg.qr(A, mode='reduced')
    q = jax.lax.stop_gradient(q)
    r = jax.lax.stop_gradient(r)
    return q, r


def _cholesky_cache(A: Array) -> Array:
    # Precompute A^+ = (A^H A)^-1 A^H once per vector-field evaluation.
    a_pseudoinverse = jsp_linalg.solve(A.conj().T @ A, A.conj().T, assume_a='pos')
    return jax.lax.stop_gradient(a_pseudoinverse)


def _qr_pseudoinverse_apply(cache: tuple[Array, Array], rhs: Array) -> Array:
    q, r = cache
    return jsp_linalg.solve_triangular(r, q.conj().T @ rhs, lower=False)


def _qr_pseudoinverse_adjoint_apply(cache: tuple[Array, Array], rhs: Array) -> Array:
    q, r = cache
    # (A^+)^H rhs = Q (R^{-H} rhs), where A = Q R.
    return q @ jsp_linalg.solve_triangular(r, rhs, trans='C', lower=False)


# TODO: Extend these cached custom JVP rules to higher-order AD
@jax.custom_jvp
def _qr_solve_cached(A: Array, cache: tuple[Array, Array], B: Array) -> Array:
    del A
    return _qr_pseudoinverse_apply(cache, B)


@_qr_solve_cached.defjvp
def _qr_solve_cached_jvp(
    primals: tuple[Array, tuple[Array, Array], Array],
    tangents: tuple[Array, tuple[Array, Array], Array],
) -> tuple[Array, Array]:
    A, cache, B = primals
    dA, _cache_tangent, dB = tangents
    solution = _qr_solve_cached(A, cache, B)
    # Pseudoinverse JVP formula (independent columns):
    # dX = A^+ (dB - dA X + (A^+)^H (dA^H (B - A X))).
    residual = B - A @ solution
    tangent_rhs = (
        dB
        - dA @ solution
        + _qr_pseudoinverse_adjoint_apply(cache, dA.conj().T @ residual)
    )
    solution_tangent = _qr_pseudoinverse_apply(cache, tangent_rhs)
    return solution, solution_tangent


@jax.custom_jvp
def _cholesky_solve_cached(A: Array, a_pseudoinverse: Array, B: Array) -> Array:
    del A
    return a_pseudoinverse @ B


@_cholesky_solve_cached.defjvp
def _cholesky_solve_cached_jvp(
    primals: tuple[Array, Array, Array], tangents: tuple[Array, Array, Array]
) -> tuple[Array, Array]:
    A, a_pseudoinverse, B = primals
    dA, _pseudoinverse_tangent, dB = tangents
    solution = _cholesky_solve_cached(A, a_pseudoinverse, B)
    # Same pseudoinverse formula as the QR path, but using cached A^+.
    residual = B - A @ solution
    tangent_rhs = (
        dB - dA @ solution + a_pseudoinverse.conj().T @ (dA.conj().T @ residual)
    )
    solution_tangent = a_pseudoinverse @ tangent_rhs
    return solution, solution_tangent


def normalize_m(m: Array) -> Array:
    norm = jnp.sqrt(jnp.sum(jnp.abs(m) ** 2, axis=(-2, -1), keepdims=True))
    return m / norm


def rho_from_m(m: Array) -> Array:
    rho = m @ m.conj().swapaxes(-2, -1)
    tr = jnp.trace(rho, axis1=-2, axis2=-1)
    return rho / tr[..., None, None]


def initialize_m0_from_ket(psi0: Array, rank: int, eps: float, key: Array) -> Array:
    """Initialize the low-rank d.m. m0 from a pure state |psi0>.

    The first column of m0 is (a rescaled) psi0, and the remaining rank-1 columns
    are small random vectors orthogonal to psi0, scaled by `eps`.
    This ensures the initial density matrix rho0 = m0 @ m0† ≈ |psi0><psi0|
    while making the target rank for numerical stability.
    """
    # psi0 has shape (n, 1)
    n = psi0.shape[0]
    psi0 = psi0 / jnp.linalg.norm(psi0)
    psi0_unit = psi0

    # rescale the leading column so that its weight plus the rank-1 perturbation
    # columns (each with norm eps) sum to 1 in the trace of rho.
    if rank > 1:
        psi0 = psi0_unit * jnp.sqrt(jnp.maximum(1.0 - (rank - 1) * (eps**2), 0.0))

    if rank == 1:
        return normalize_m(psi0)

    # generate random complex vectors for the remaining rank-1 columns.
    key_r, key_i = jax.random.split(key)
    rand_r = jax.random.normal(key_r, (n, rank - 1), dtype=psi0.real.dtype)
    rand_i = jax.random.normal(key_i, (n, rank - 1), dtype=psi0.real.dtype)
    rand = (rand_r + 1j * rand_i) / jnp.sqrt(2.0)

    # project out the psi0 component to make perturbations orthogonal to psi0,
    # then QR-orthonormalize them before scaling by eps.
    rand = rand - psi0_unit @ (psi0_unit.conj().T @ rand)
    q, _ = jnp.linalg.qr(rand, mode='reduced')
    m0 = jnp.concatenate([psi0, q * eps], axis=1)
    return normalize_m(m0)


def initialize_m0_from_dm(
    rho0: Array, rank: int, eps: float, key: Array, eigval_tol: float = 1e-12
) -> tuple[Array, Array]:
    """Initialize the low-rank d.m. m0 from a density matrix rho0.

    The largest `rank` eigenvectors of rho0 are used as columns of m0, scaled by
    the square root of their eigenvalues. Columns corresponding to
    near-zero eigenvalues (below `eigval_tol`) are replaced by small random
    perturbations scaled by `eps`, ensuring that the rank is at least `rank`.
    Also returns whether some column is such a perturbation.
    """
    # eigendecompose rho0 and keep the `rank` largest eigenvalues/vectors.
    evals, evecs = jnp.linalg.eigh(rho0)
    evals = jnp.maximum(evals, 0.0)
    evals_rank = evals[-rank:][::-1]
    cols = evecs[:, -rank:][:, ::-1] * jnp.sqrt(evals_rank)[None, :]

    # for columns with near-zero eigenvalues, add small random perturbations
    # scaled by eps to avoid degeneracies during solve.
    key_r, key_i = jax.random.split(key)
    rand_r = jax.random.normal(key_r, (rho0.shape[0], rank), dtype=cols.real.dtype)
    rand_i = jax.random.normal(key_i, (rho0.shape[0], rank), dtype=cols.real.dtype)
    rand = (rand_r + 1j * rand_i) / jnp.sqrt(2.0)

    # Only perturb columns whose eigenvalue is below the tolerance.
    tol = eigval_tol * jnp.maximum(jnp.max(evals_rank), 1.0)
    mask = (evals_rank <= tol).astype(cols.real.dtype)
    cols = cols + rand * (eps * mask)[None, :]

    return normalize_m(cols), mask.any()


def expval_from_m(m: Array, op: QArray) -> Array:
    op_m = cast(QArray, op @ m).to_jax()
    return jnp.sum(jnp.conj(m) * op_m)


class MESolveLowRankIntegrator(
    BaseIntegrator, MEInterface, SolveSaveMixin, SolveInterface
):
    """Implementation of low-rank method from Goutte, Savona (2025) arxiv:2508.18114.

    Original implementation in Julia:
    https://github.com/leogoutte/low_rank/blob/main/src/low_rank.jl
    """

    method: LowRank

    @property
    def dims(self) -> tuple[int, ...]:
        return self.H.dims

    def __post_init__(self):
        # check that assume_hermitian is True (required for the low-rank solver)
        if not self.options.assume_hermitian:
            raise ValueError(
                'The LowRank method requires `dq.Options(assume_hermitian=True, ...)`'
                '(default value). '
                'If you initial state is not Hermitian, consider using other methods.'
            )

        # check hermiticity for density matrix inputs
        if self.y0.isdm():
            self.y0 = check_hermitian(self.y0, 'rho0')

        # check that the rank is smaller than the initial state size
        n = self.y0.shape[-2]
        if n < self.method.rank:
            raise ValueError(
                'Argument `rank` must be smaller than the initial state size `n`,'
                f'but got rank={self.method.rank} and n={n}.'
            )

        # warn if using Cholesky solver with single precision
        if self.method.linear_solver is LinearSolver.CHOLESKY and not jax.config.read(
            'jax_enable_x64'
        ):
            warnings.warn(
                'Using the Cholesky linear solver with single-precision dtypes can be '
                'numerically unstable; consider enabling double precision with '
                "`dq.set_precision('double')`.",
                stacklevel=2,
            )

        # check internal ODE solver
        supported_ode_methods = (Euler, Dopri5, Dopri8, Tsit5, Kvaerno3, Kvaerno5)
        assert_method_supported(self.method.ode_method, supported_ode_methods)
        self.method.ode_method.assert_supports_gradient(self.gradient)

    def run(self) -> Result:
        # initialize low-rank representation from ket or density matrix input
        eps = self.method.perturbation_scale
        if self.y0.isket():
            psi0 = self.y0.to_jax()
            m0 = initialize_m0_from_ket(psi0, self.method.rank, eps, self.method.key)
            random_columns = self.method.rank > 1
        else:
            rho0 = self.y0.todm().to_jax()
            m0, random_columns = initialize_m0_from_dm(
                rho0, self.method.rank, eps, self.method.key
            )

        linear_solvers = {
            LinearSolver.CHOLESKY: (_cholesky_cache, _cholesky_solve_cached),
            LinearSolver.QR: (_qr_cache, _qr_solve_cached),
        }
        # Keep solver selection outside the ODE RHS loop while carrying both pieces
        # required by the cached solve: (cache_builder, linsolve_with_cache).
        solver_cache_builder, linsolve = linear_solvers[self.method.linear_solver]

        # With constant operators (not clipped in time), the non-Hermitian Hamiltonian
        # -iH - 1/2 sum L^dag L is computed once, before the solve: a vector-field
        # evaluation then applies one operator instead of H and each L^dag (for dense
        # operators, a product with an n x n matrix each).
        constant = self.constant
        Hnh = None
        if constant:
            Hnh = -1j * self.H(self.t0)
            for L in self.Ls:
                L0 = L(self.t0)
                Hnh = Hnh - 0.5 * L0.dag() @ L0

        def vector_field(t, m, _):  # noqa: ANN001, ANN202
            Ls = [L(t) for L in self.Ls]
            dm = (Hnh @ m).to_jax() if constant else (-1j) * (self.H(t) @ m).to_jax()
            # `m` is fixed for this vector-field evaluation, so we compute and reuse
            # the decomposition/pseudoinverse across all jump operators.
            solve_cache = solver_cache_builder(m)

            for L in Ls:
                jump_action = (L @ m).to_jax()
                projected_jump_action = linsolve(m, solve_cache, jump_action)
                dm += 0.5 * (jump_action @ projected_jump_action.conj().T)
                if not constant:
                    dm -= 0.5 * (L.dag() @ jump_action).to_jax()

            return dm

        term = dx.ODETerm(vector_field)
        y0, save, to_m = m0, self.save, lambda y: y
        if isinstance(self.method.ode_method, Kvaerno3 | Kvaerno5):
            # The vector field is not holomorphic in m (it contains m†), so the
            # complex Jacobian used by implicit solvers would be wrong. We solve for
            # (Re m, Im m) instead, whose real Jacobian is exact.
            to_m = lambda y: y[0] + 1j * y[1]
            split = lambda m: (m.real, m.imag)
            term = dx.ODETerm(lambda t, y, args: split(vector_field(t, to_m(y), args)))
            y0 = split(m0)
            save = lambda t, y: self.save(t, to_m(y))

        # call diffrax to solve the ODE and save the results
        solution = call_diffeqsolve(
            self.ts,
            y0,
            term,
            self.method.ode_method,
            self.gradient,
            self.options,
            self.discontinuity_ts,
            save=save,
            dtmax=self.dtmax(Hnh, m0.dtype, random_columns),
        )

        ys = cast(tuple, solution.ys)
        saved = self.postprocess_saved(ys[0], to_m(ys[1]))
        return self.result(saved, infos=self.infos(solution.stats))

    def dtmax(
        self, Hnh: QArray | None, dtype: DTypeLike, random_columns: Array | bool
    ) -> Array | None:
        # The fastest decay of -iH - 1/2 sum L^dag L (the top of a truncated Fock space
        # for a loss operator) limits the step of an explicit method by stability, not
        # by accuracy. The error of a step above this limit grows on the smallest
        # singular directions of m, where the pseudo-inverse amplifies it, so the
        # step-size controller finds the limit by rejecting steps again and again.
        # With operators constant between `discontinuity_ts`, the rate is known before
        # the solve (power iteration on each interval), and the step is capped. With
        # many intervals, the power iterations would cost more than they save.
        # `Hnh` is the precomputed -iH - 1/2 sum L^dag L of constant operators.
        stable_decay = _STABLE_DECAY_PER_STEP.get(type(self.method.ode_method))
        few_intervals = self.discontinuity_ts.size <= 16
        piecewise_constant = all(ispwc(x) for x in [self.H, *self.Ls])
        capped = piecewise_constant and few_intervals and self.method.rank > 1
        if stable_decay is None or not capped:
            return None

        dtype = jnp.result_type(dtype, self.H.dtype, *[L.dtype for L in self.Ls])
        key = jax.random.fold_in(self.method.key, 1)

        def decay_rate(t: Array, v: Array, iterations: int) -> tuple[Array, Array]:
            H, Ls = self.H(t), self.L(t)
            Lds = [L.dag() for L in Ls]

            def apply(v):  # noqa: ANN001, ANN202
                if Hnh is not None:
                    return (Hnh @ v).to_jax()
                out = (-1j) * (H @ v).to_jax()
                for L, Ld in zip(Ls, Lds, strict=True):
                    out -= 0.5 * (Ld @ (L @ v)).to_jax()
                return out

            def iterate(_: int, v: Array) -> Array:
                v = apply(v)
                return v / jnp.linalg.norm(v)

            v = jax.lax.fori_loop(0, iterations, iterate, v)
            w = apply(v)
            rate = jnp.linalg.norm(w)
            # a mode that mostly rotates meets the stability region elsewhere on its
            # boundary: it sets no cap
            return jnp.where(-jnp.vdot(v, w).real > 0.7 * rate, rate, 0.0), v

        t0, t1 = self.ts[0], self.ts[-1]
        edges = jnp.clip(self.discontinuity_ts, t0, t1)
        edges = jnp.concatenate([t0[None], edges, t1[None]])

        def slowest_rate() -> Array:
            # The first interval gets at least 50 iterations. Each next interval starts
            # from the vector of the previous one and gets 10: enough when the fastest
            # mode changes little from an interval to the next. When it moves to a state
            # on which this vector holds no weight, the rate of that interval is
            # underestimated, and the cap is looser than the stability limit.
            v = jax.random.normal(key, (self.y0.shape[-2], 1)).astype(dtype)
            _, v = decay_rate((edges[0] + edges[1]) / 2, v, 40)

            def interval_rate(
                v: Array, interval: tuple[Array, Array]
            ) -> tuple[Array, Array]:
                start, end = interval
                rate, v = decay_rate((start + end) / 2, v, 10)
                # an empty interval (repeated or clipped `discontinuity_ts`) sets no cap
                return v, jnp.where(end > start, rate, jnp.inf)

            return jax.lax.scan(interval_rate, v, (edges[:-1], edges[1:]))[1].min()

        # The interval with the slowest decay sets the cap: a step that is stable in
        # some interval is never refused. Only the random columns of m0 hold every
        # mode. Without them the fastest mode may hold no weight: it then limits no
        # step, a cap would only slow the solve down, and none is set.
        no_rate = lambda: jnp.zeros((), jnp.finfo(dtype).dtype)
        rate = jax.lax.cond(random_columns, slowest_rate, no_rate)
        return jax.lax.stop_gradient(stable_decay / rate).astype(self.ts.dtype)

    def save(self, t: Scalar, y: PyTree) -> SolveSaved:
        m = y
        m = normalize_m(m)

        msave = None
        if self.options.save_states:
            msave = asqarray(m, dims=self.dims)

        extra = None
        if self.options.save_extra:
            if self.method.is_save_extra_low_rank:
                extra = self.options.save_extra(t, cast(QArray, m))
            else:
                rho = asqarray(rho_from_m(m), dims=self.dims)
                extra = self.options.save_extra(t, rho)

        if self.Es is not None:
            Esave = jnp.stack([expval_from_m(m, E) for E in self.Es])
        else:
            Esave = None

        return SolveSaved(ysave=msave, extra=extra, Esave=Esave)

    def postprocess_saved(self, saved: SolveSaved, ylast: PyTree) -> SolveSaved:
        mlast = ylast

        if not self.options.save_states:
            mlast_save = asqarray(normalize_m(mlast), dims=self.dims)
            saved = eqx.tree_at(
                lambda x: x.ysave, saved, mlast_save, is_leaf=lambda x: x is None
            )

        return self.reorder_Esave(saved)

    def infos(self, stats: dict[str, Array]) -> PyTree:
        fixed_step = isinstance(self.method.ode_method, _DEFixedStep)

        if fixed_step:
            return FixedStepInfos(stats['num_steps'])
        else:
            return AdaptiveStepInfos(
                stats['num_steps'],
                stats['num_accepted_steps'],
                stats['num_rejected_steps'],
            )


mesolve_lowrank_integrator_constructor = partial(
    MESolveLowRankIntegrator, result_class=MESolveLowRankResult
)
