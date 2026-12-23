from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

# norm below which a new Krylov vector is a (happy) breakdown
_BREAKDOWN = 1e-12


def gmres(
    A: Callable[[Array], Array],
    M: Callable[[Array], Array],
    b: Array,
    x0: Array,
    stop: Callable[[Array], Array],
    krylov_size: int,
    recycling: int,
    max_iter: int,
) -> tuple[Array, Array, Array]:
    # restarted GMRES for A x = b, right-preconditioned by M ~ A^-1, recycling a
    # subspace across cycles as in GCRO-DR (Parks et al. 2006): (U, C) with A M U = C
    # and C orthonormal, up to zero columns

    def cond_fun(carry):  # noqa: ANN001, ANN202
        niter, x, _, _, converged = carry
        return (niter < max_iter) & ~converged & ~jnp.isnan(x).any()

    def body_fun(carry):  # noqa: ANN001, ANN202
        niter, x, U, C, _ = carry
        r = b - A(x)
        # there is nothing to gain once the residual is at round-off
        floor = jnp.finfo(b.dtype).eps * jnp.linalg.norm(b)
        Q, H = _arnoldi(lambda v: A(M(v)), C, r, krylov_size, floor)
        Z = jnp.concatenate([U, Q[:, recycling:-1]], axis=1)  # A M Z = Q H

        # y minimizes ||Q^† r - H y||, ignoring the null singular values of a Krylov
        # space that stopped growing
        W, s, Yh = jnp.linalg.svd(H, full_matrices=False)
        is_null = s <= jnp.finfo(s.dtype).eps * H.shape[0] * s[0]
        Y = Yh.conj().mT / jnp.where(is_null, jnp.inf, s)
        x = x + M(Z @ (Y @ (W.conj().mT @ (Q.conj().mT @ r))))

        # recycle the smallest singular vectors, as A M (Z Y) = Q W
        k = s.shape[0] - recycling
        U = Z @ Y[:, k:]
        C = Q @ jnp.where(is_null, 0, W)[:, k:]
        return niter + 1, x, U, C, stop(x)

    empty = jnp.zeros((b.shape[0], recycling), b.dtype)
    carry = (jnp.array(0), x0, empty, empty, jnp.array(False))
    niter, x, _, _, converged = jax.lax.while_loop(cond_fun, body_fun, carry)
    return x, niter, converged


def _arnoldi(
    AM: Callable[[Array], Array], C: Array, r: Array, krylov_size: int, floor: Array
) -> tuple[Array, Array]:
    # orthonormal basis Q = [C, V], with V the Krylov space of AM from r, orthogonal to
    # C, and H such that A M [U, V_{m-1}] = Q H. V stops growing, which leaves zero
    # columns, once the least-squares residual is below floor.
    p = C.shape[1]
    v, beta = _normalize(r - C @ (C.conj().mT @ r))
    V = jnp.zeros((r.shape[0], krylov_size), r.dtype).at[:, 0].set(v)
    Q = jnp.concatenate([C, V], axis=1)
    H = jnp.eye(p + krylov_size, p + krylov_size - 1, dtype=r.dtype)
    H = H.at[:, p:].set(0)
    # g^T H = 0 on the Krylov columns, so the least-squares residual is beta / ||g||
    g = jnp.zeros(p + krylov_size, r.dtype).at[p].set(1)

    def cond_fun(carry):  # noqa: ANN001, ANN202
        k, _, _, g = carry
        return (k < H.shape[1]) & (beta > floor * jnp.linalg.norm(g))

    def body_fun(carry):  # noqa: ANN001, ANN202
        k, Q, H, g = carry
        w = AM(Q[:, k])
        # classical Gram-Schmidt, twice for orthogonality
        for _ in range(2):
            h = Q.conj().mT @ w
            w = w - Q @ h
            H = H.at[:, k].add(h)
        q, norm = _normalize(w)
        g_next = jnp.where(norm == 0, jnp.inf, -(g @ H[:, k]) / norm)
        g = g.at[k + 1].set(g_next)
        H = H.at[k + 1, k].set(norm)
        return k + 1, Q.at[:, k + 1].set(q), H, g

    _, Q, H, _ = jax.lax.while_loop(cond_fun, body_fun, (p, Q, H, g))
    return Q, H


def _normalize(w: Array) -> tuple[Array, Array]:
    # w / ||w|| and ||w||, both zero at a breakdown
    norm = jnp.linalg.norm(w)
    is_breakdown = norm <= _BREAKDOWN
    return w / jnp.where(is_breakdown, jnp.inf, norm), jnp.where(is_breakdown, 0, norm)
