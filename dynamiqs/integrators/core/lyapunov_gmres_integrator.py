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
        M = self._preconditioner(H, Ls, I)

        # 2‖H‖ + 2Σ‖L_k‖² in spectral norm bounds the norm of the Lindbladian induced
        # by the Frobenius norm, as for `TimeEvolution`
        norm = 2 * jnp.abs(jnp.linalg.eigvalsh(H.to_jax())).max()
        norm += 2 * sum(jnp.linalg.eigvalsh((L.dag() @ L).to_jax()).max() for L in Ls)
        tol = jax.lax.stop_gradient(self.method.atol + self.method.rtol * norm)

        # L - |I><I| is invertible for a unique steady state, unlike L, and
        # (L - |I><I|)(rho) = -I at the unit-trace steady state
        def A(x: Array) -> Array:
            rho = asqarray(x.reshape(n, n), dims=H.dims)
            Lrho = lindbladian(H, Ls, rho).to_jax().reshape(-1)
            return Lrho - (I @ x) * I

        def solve(A, b, M, x0):  # noqa: ANN001, ANN202
            # a zero b, e.g. a cotangent without sensitivity, would divide by zero
            is_zero = jnp.all(b == 0)
            b = jnp.where(is_zero, I, b)
            # the tolerance scales with b, for the tangent solves
            threshold = tol * jnp.linalg.norm(b) / jnp.linalg.norm(I)
            stop = lambda x: jnp.linalg.norm(A(x) - b) <= threshold
            x, niter, converged = gmres(
                A,
                M,
                b,
                x0,
                stop,
                self.method.krylov_size,
                self.method.recycling,
                self.method.max_iter,
            )
            return jnp.where(is_zero, 0, x), (niter, converged)

        def forward_solve(A, b):  # noqa: ANN001, ANN202
            # the solution has trace -Tr[b]/n: 1 for the steady state
            return solve(A, b, M, -rho0 * (I @ b) / n)

        def transpose_solve(AT, b):  # noqa: ANN001, ANN202
            MT = jax.linear_transpose(M, b)
            return solve(AT, b, lambda x: MT(x)[0], jnp.zeros_like(b))

        # implicit differentiation, with GMRES solves of A and A^T for the gradient
        x, (niter, converged) = jax.lax.custom_linear_solve(
            A, -I, forward_solve, transpose_solve, has_aux=True
        )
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
        LdL = sum([L.dag() @ L for L in Ls])
        Hnh = -1j * H - 0.5 * LdL
        # M changes the convergence of GMRES, not its solution
        Hnh = jax.lax.stop_gradient(Hnh.to_jax())
        e, W = jnp.linalg.eig(Hnh)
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
