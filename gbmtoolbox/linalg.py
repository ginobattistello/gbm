"""Small JAX linear-algebra helpers used by filtering and inference."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular


def symmetrize(a):
    """Average a matrix with its transpose, removing round-off asymmetry."""
    return 0.5 * (a + jnp.swapaxes(a, -1, -2))


def covariance_valid(a, *, allow_semidefinite: bool):
    """Check callable covariance values without differentiating validity tests."""
    a = lax.stop_gradient(a)
    scale = jnp.max(jnp.abs(a))
    valid = jnp.all(jnp.isfinite(a)) & jnp.all(jnp.diag(a) >= 0)
    valid = valid & (jnp.max(jnp.abs(a - a.T)) <= 1e-10 * scale)
    symmetric = symmetrize(a)
    if allow_semidefinite:
        eigenvalues = jnp.linalg.eigvalsh(symmetric)
        valid = valid & (jnp.min(eigenvalues) >= -1e-12 * jnp.max(jnp.abs(eigenvalues)))
    else:
        factor = jnp.linalg.cholesky(symmetric)
        valid = valid & jnp.all(jnp.isfinite(factor)) & jnp.all(jnp.diag(factor) > 0)
    return valid


def solve_spd(a, b, *, jitter: float = 0.0):
    """Solve ``a x = b`` for a symmetric positive-definite matrix."""
    a = symmetrize(a)
    if jitter:
        a = a + jitter * jnp.eye(a.shape[-1], dtype=a.dtype)
    L = jnp.linalg.cholesky(a)
    y = solve_triangular(L, b, lower=True)
    return solve_triangular(L.T, y, lower=False)


def logdet_spd(a, *, jitter: float = 0.0):
    """Log determinant of a symmetric positive-definite matrix, via Cholesky.

    Summing ``2*log(diag(L))`` avoids forming the determinant itself, which
    would overflow or underflow for the matrix sizes used here.
    """
    a = symmetrize(a)
    if jitter:
        a = a + jitter * jnp.eye(a.shape[-1], dtype=a.dtype)
    L = jnp.linalg.cholesky(a)
    return 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
