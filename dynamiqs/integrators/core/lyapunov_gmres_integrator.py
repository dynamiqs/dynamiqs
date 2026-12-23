from __future__ import annotations

from collections.abc import Callable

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
        M = self._preconditioner(H, Ls, I)

        # L - |I><I| is invertible for a unique steady state, unlike L, and
        # (L - |I><I|)(rho) = -I at the unit-trace steady state
        def A(x: Array) -> Array:
            rho = asqarray(x.reshape(n, n), dims=H.dims)
            Lrho = lindbladian(H, Ls, rho).to_jax().reshape(-1)
            return Lrho - (I @ x) * I

        def solve(A, b, M, x0, *, derivative):  # noqa: ANN001, ANN202
            # GMRES has an absolute breakdown threshold, so it solves for a b of order
            # one; a zero b, e.g. a cotangent without sensitivity, gives x = 0
            scale = jnp.abs(b).max()
            is_zero = scale == 0
            scale = jnp.where(is_zero, 1, scale)
            b = jnp.where(is_zero, I, b / scale)
            b_norm = jnp.linalg.norm(b)

            def stop(x: Array) -> Array:
                # the tolerance scales with b, and for a derivative also with x:
                # slow modes make x much larger than b, and round-off keeps the
                # residual above a fraction of x
                x_norm = jnp.linalg.norm(x) if derivative else 0.0
                threshold = tol * jnp.maximum(b_norm, x_norm) / jnp.linalg.norm(I)
                return jnp.linalg.norm(A(x) - b) <= threshold

            x, niter, converged = gmres(
                A,
                M,
                b,
                x0 / scale,
                stop,
                self.method.krylov_size,
                self.method.recycling,
                self.method.max_iter,
            )
            return jnp.where(is_zero, 0, scale * x), (niter, converged | is_zero)

        def derivative_solve(A, b, M):  # noqa: ANN001, ANN202
            # an unconverged derivative has no flag to report it, hence the NaN
            x, (_, converged) = solve(A, b, M, jnp.zeros_like(b), derivative=True)
            return jnp.where(converged, x, jnp.nan)

        def forward_solve(A, b):  # noqa: ANN001, ANN202
            return derivative_solve(A, b, M)

        def transpose_solve(AT, b):  # noqa: ANN001, ANN202
            MT = jax.linear_transpose(M, b)
            return derivative_solve(AT, b, lambda x: MT(x)[0])

        def root_solve(_, x0):  # noqa: ANN001, ANN202
            x, (niter, converged) = solve(A, -I, M, x0, derivative=False)
            # jax 0.10 cannot differentiate `custom_root` with a non-float aux
            return x, jnp.array([niter, converged], jnp.float32)

        def tangent_solve(A, b):  # noqa: ANN001, ANN202
            return jax.lax.custom_linear_solve(A, b, forward_solve, transpose_solve)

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
    ) -> Callable[[Array], Array]:
        # M ~ (L - |I><I|)^-1 from the no-jump part S(X) = Hnh X + X Hnh^† of
        # L(X) = S(X) + sum_k L_k X L_k^†, with S^-1 in the eigenbasis of Hnh and
        # Sherman-Morrison for |I><I|
        n = H.shape[-1]
        LdL = sum([(L.dag() @ L).to_jax() for L in Ls])
        Hnh = -1j * H.to_jax() - 0.5 * LdL
        # M changes the convergence of GMRES, not its solution
        LdL, Hnh = jax.lax.stop_gradient((LdL, Hnh))
        e, W = jnp.linalg.eig(Hnh)
        # a dark state of Hnh has a purely imaginary eigenvalue, for which S is
        # singular: give every eigenvalue a minimal decay rate
        min_rate = 0.1 * jnp.linalg.norm(LdL) / n
        e = jnp.minimum(e.real, -min_rate) + 1j * e.imag
        Winv = jnp.linalg.inv(W)
        e_sum = e[:, None] + e[None, :].conj()

        def Sinv(x: Array) -> Array:
            Y = Winv @ x.reshape(n, n) @ Winv.conj().mT
            return (W @ (Y / e_sum) @ W.conj().mT).reshape(-1)

        Sinv_I = Sinv(I)

        # S^-1(I) < 0 for a stable Hnh, so the denominator is > 1
        def M(x: Array) -> Array:
            Sinv_x = Sinv(x)
            return Sinv_x + (I @ Sinv_x) / (1 - I @ Sinv_I) * Sinv_I

        return M
