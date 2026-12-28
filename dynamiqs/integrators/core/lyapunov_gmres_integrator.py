from __future__ import annotations

from collections.abc import Callable
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from ..._utils import cdtype
from ...method import LyapunovGMRES
from ...qarrays.qarray import QArray
from ...qarrays.utils import asqarray
from ...result import Result, SolveSaved
from ...utils.general import expect, lindbladian
from .abstract_integrator import BaseIntegrator
from .gmres import gmres
from .interfaces import MEInterface, SolveInterface

# truncation of the preconditioner: a rough inverse costs hardly any more GMRES steps
_SMITH_TOLERANCE = 0.3
_SMITH_MAX_SQUARINGS = 24


class GMRESInfos(eqx.Module):
    converged: Array
    niter: Array

    def __str__(self) -> str:
        if self.converged.ndim >= 1:
            return f'{self.converged.sum()}/{self.converged.size} converged'
        status = 'converged' if self.converged else 'not converged'
        return f'{status} after {self.niter} GMRES cycles'


class SteadyStateGMRESIntegrator(BaseIntegrator, MEInterface, SolveInterface):
    """Integrator solving the steady-state equation with preconditioned GMRES, from
    the initial guess `y0`.
    """

    method: LyapunovGMRES

    def run(self) -> Result:
        H = self.H(self.t0)
        Ls = self.L(self.t0)
        n = H.shape[-1]
        I = jnp.eye(n, dtype=cdtype()).reshape(-1)  # vec(I)
        # the initial guess does not change the solution
        rho0 = jax.lax.stop_gradient(self.y0.to_jax()).reshape(-1).astype(I.dtype)

        # 2‖H‖ + 2Σ‖L_k‖² in spectral norm bounds the norm of the Lindbladian induced
        # by the Frobenius norm, as for `TimeEvolution`
        norm = 2 * jnp.abs(jnp.linalg.eigvalsh(H.to_jax())).max()
        norm += 2 * sum(jnp.linalg.eigvalsh((L.dag() @ L).to_jax()).max() for L in Ls)

        # the steady state does not depend on the time unit, so pick the one in which
        # the Lindbladian is commensurate with the deflation term |I><I|
        frequency = jax.lax.stop_gradient(norm) / n
        H = H / frequency
        Ls = [L / jnp.sqrt(frequency) for L in Ls]
        tol = (self.method.atol + self.method.rtol * norm) / frequency
        tol = jax.lax.stop_gradient(tol)
        M, MT = self._preconditioner(H, Ls, I)

        # L - |I><I| is invertible for a unique steady state, unlike L, and
        # (L - |I><I|)(rho) = -I at the unit-trace steady state
        def A(x: Array) -> Array:
            rho = asqarray(x.reshape(n, n), dims=H.dims)
            Lrho = lindbladian(H, Ls, rho).to_jax().reshape(-1)
            return Lrho - (I @ x) * I

        run_gmres = partial(
            gmres,
            krylov_size=self.method.krylov_size,
            recycling=self.method.recycling,
            max_iter=self.method.max_iter,
        )

        def root_solve(_, x0):  # noqa: ANN001, ANN202
            stop = lambda x: jnp.linalg.norm(A(x) + I) <= tol
            x, niter, converged = run_gmres(A, M, -I, x0, stop)
            # jax 0.10 cannot differentiate `custom_root` with a non-float aux
            return x, jnp.array([niter, converged], jnp.float32)

        def derivative_solve(M, A, b):  # noqa: ANN001, ANN202
            # GMRES has an absolute breakdown threshold, so normalize b
            scale = jnp.abs(b).max()
            b = b / jnp.where(scale == 0, 1, scale)
            b_norm = jnp.linalg.norm(b)

            def stop(x: Array) -> Array:
                # slow modes make x much larger than b, and round-off keeps the residual
                # above a fraction of x, so the tolerance is relative to the largest; a
                # residual close to b means that round-off dominates x
                rtol = tol / jnp.sqrt(n)
                threshold = rtol * jnp.maximum(b_norm, jnp.linalg.norm(x))
                threshold = jnp.minimum(threshold, 1e-2 * b_norm)
                return jnp.linalg.norm(A(x) - b) <= threshold

            x, _, converged = run_gmres(A, M, b, jnp.zeros_like(b), stop)
            # an unconverged derivative has no flag to report it, hence the NaN
            return jnp.where(converged, scale * x, jnp.nan)

        def tangent_solve(A, b):  # noqa: ANN001, ANN202
            solve, transpose_solve = (partial(derivative_solve, P) for P in (M, MT))
            return jax.lax.custom_linear_solve(A, b, solve, transpose_solve)

        # implicit differentiation, with GMRES solves of A and A^T for the gradient
        x, (niter, converged) = jax.lax.custom_root(
            lambda x: A(x) + I, rho0, root_solve, tangent_solve, has_aux=True
        )
        niter, converged = niter.astype(int), converged.astype(bool)
        X = x.reshape(n, n)
        rho = 0.5 * (X + X.conj().mT)
        rho = asqarray(rho / jnp.trace(rho), dims=H.dims)

        # === collect and return results
        extra = self.options.save_extra(rho) if self.options.save_extra else None
        Esave = None
        if self.Es is not None:
            Esave = jnp.stack([expect(E, rho) for E in self.Es])
        saved = SolveSaved(rho, extra, Esave)
        return self.result(saved, infos=GMRESInfos(converged, niter))

    def _preconditioner(
        self, H: QArray, Ls: list[QArray], I: Array
    ) -> tuple[Callable[[Array], Array], Callable[[Array], Array]]:
        # M ~ (L - |I><I|)^-1 and its transpose, from the no-jump part
        # S(X) = F X + X F^† of L(X) = S(X) + sum_k L_k X L_k^†
        n = H.shape[-1]
        LdL = sum([(L.dag() @ L).to_jax() for L in Ls])
        Hnh = -1j * H.to_jax() - 0.5 * LdL
        # M changes the convergence of GMRES, not its solution
        LdL, Hnh = jax.lax.stop_gradient((LdL, Hnh))
        # S is singular if Hnh has a dark state, so add a small decay rate
        min_rate = 0.1 * jnp.linalg.norm(LdL) / n
        Id = jnp.eye(n, dtype=Hnh.dtype)
        F = Hnh - min_rate * Id

        # S^-1(X) = -2p sum_j E^j R X R^† E^†j, with R = (F - p)^-1 and E = (F + p) R,
        # summed by squaring E (squared Smith method). F + F^† <= -2 min_rate, so E is a
        # contraction for any p > 0, even for a non-normal Hnh, e.g. for a driven lossy
        # cavity, for which an eigendecomposition is ill-conditioned.
        #
        # The best p is |F| for fast oscillations and sqrt(min_rate |F|) for pure decay,
        # hence a value in between, with |F| <= n / 2 + min_rate in the time unit where
        # |L| = n.
        p = jnp.cbrt(min_rate * (0.5 * n + min_rate) ** 2)
        R = jnp.linalg.inv(F - p * Id)

        # Es[j] = E^(2^j) for j < m, for a relative error |E^(2^m)|^2 on the sum
        def cond_fun(carry):  # noqa: ANN001, ANN202
            m, E, _ = carry
            is_inaccurate = jnp.linalg.norm(E) ** 2 > _SMITH_TOLERANCE
            return (m < _SMITH_MAX_SQUARINGS) & is_inaccurate

        def body_fun(carry):  # noqa: ANN001, ANN202
            m, E, Es = carry
            return m + 1, E @ E, Es.at[m].set(E)

        Es = jnp.zeros((_SMITH_MAX_SQUARINGS, n, n), F.dtype)
        m, _, Es = jax.lax.while_loop(cond_fun, body_fun, (0, (F + p * Id) @ R, Es))

        def Sinv(R: Array, Es: Array, x: Array) -> Array:
            X = -2 * p * R @ x.reshape(n, n) @ R.conj().mT
            add_powers = lambda j, X: X + Es[j] @ X @ Es[j].conj().mT
            return jax.lax.fori_loop(0, m, add_powers, X).reshape(-1)

        # Sherman-Morrison for |I><I|, with a denominator > 1 as S^-1(I) < 0
        def deflate(Sinv: Callable[[Array], Array]) -> Callable[[Array], Array]:
            u = Sinv(I) / (1 - I @ Sinv(I))

            def M(x: Array) -> Array:
                y = Sinv(x)
                return y + (I @ y) * u

            return M

        # S^T has the form of S with F^T
        return deflate(partial(Sinv, R, Es)), deflate(partial(Sinv, R.mT, Es.mT))
