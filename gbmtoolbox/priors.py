"""Gaussian prior containers used by GBM Toolbox."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from scipy.special import digamma, polygamma


def _as_mean(value) -> np.ndarray:
    """Coerce a prior mean to a finite 1-D array, allowing an empty block."""
    arr = np.asarray(value, dtype=float).reshape(-1)
    # An empty mean is allowed: it declares a parameter block with no
    # parameters, which is how an observation-only model states that it has no
    # evolution parameters.
    if not np.all(np.isfinite(arr)):
        raise ValueError("prior mean must be a finite vector")
    return arr


def gamma_log_sd_density(rho, shape, rate):
    """Log density of ``rho = log(sigma)`` when the precision ``sigma**-2`` is Gamma.

    ``shape`` and ``rate`` parameterise the precision. The density includes the
    change-of-variables Jacobian ``|d precision / d rho| = 2 exp(-2 rho)`` and all
    normalising constants, and is summed over independent components.
    """
    return jnp.sum(shape * jnp.log(rate) - gammaln(shape) + jnp.log(2.0) - 2.0 * shape * rho - rate * jnp.exp(-2.0 * rho))


def covariance_matrix(value, dim: int, *, name: str, allow_semidefinite: bool = True) -> np.ndarray:
    """Expand scalar/vector/matrix covariance notation to a square matrix."""
    if value is None:
        raise ValueError(f"{name} cannot be None")
    arr = np.asarray(value, dtype=float)
    if dim == 0:
        return np.zeros((0, 0), dtype=float)
    if arr.ndim == 0:
        cov = np.eye(dim) * float(arr)
    elif arr.ndim == 1:
        if arr.shape != (dim,):
            raise ValueError(f"{name} vector must have length {dim}")
        cov = np.diag(arr)
    elif arr.ndim == 2:
        if arr.shape != (dim, dim):
            raise ValueError(f"{name} matrix must have shape ({dim}, {dim})")
        cov = arr.copy()
    else:
        raise ValueError(f"{name} must be a scalar, vector, or square matrix")
    if not np.all(np.isfinite(cov)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.diag(cov) < 0):
        raise ValueError(f"{name} marginal variances must be non-negative")
    scale = float(np.max(np.abs(cov)))
    if np.max(np.abs(cov - cov.T)) > 1e-10 * scale:
        raise ValueError(f"{name} must be symmetric")
    cov = 0.5 * (cov + cov.T)
    if allow_semidefinite:
        eig = np.linalg.eigvalsh(cov)
        tol = 1e-12 * float(np.max(np.abs(eig)))
        if np.min(eig) < -tol:
            raise ValueError(f"{name} must be positive semidefinite")
    else:
        try:
            np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{name} must be positive definite") from exc
    return cov


@dataclass(frozen=True)
class GaussianPrior:
    """Multivariate Gaussian prior.

    ``covariance`` may be a scalar, diagonal vector, or full matrix. A zero
    marginal variance fixes that parameter at its prior mean. With a full
    covariance matrix, a fixed component must also have zero cross-covariance.
    """

    mean: Sequence[float]
    covariance: object
    names: Sequence[str] | None = None

    def __post_init__(self):
        """Validate the moments and names and store them as arrays."""
        mean = _as_mean(self.mean)
        # Only a full matrix can carry cross-covariance. Check it before the
        # PSD test, which such a matrix would also fail, with a vaguer message.
        raw = np.asarray(self.covariance, dtype=float)
        if raw.ndim == 2 and raw.shape == (len(mean), len(mean)):
            for j in np.flatnonzero(np.diag(raw) == 0.0):
                row = raw[j].copy()
                row[j] = 0.0
                if np.any(row != 0.0):
                    raise ValueError("a zero-variance fixed parameter must have zero cross-covariance")
        cov = covariance_matrix(self.covariance, len(mean), name="prior covariance")
        if self.names is None:
            names = None
        else:
            names = tuple(str(x) for x in self.names)
            if len(names) != len(mean):
                raise ValueError("names must contain one entry per prior parameter")
            if len(set(names)) != len(names):
                raise ValueError("prior parameter names must be unique")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", cov)
        object.__setattr__(self, "names", names)

    @classmethod
    def empty(cls) -> GaussianPrior:
        """A prior over no parameters, for a model with an empty block."""
        return cls([], [], names=())

    @property
    def dim(self) -> int:
        """Number of parameters this prior covers."""
        return int(self.mean.size)

    @property
    def fixed_mask(self) -> np.ndarray:
        """True where the marginal variance is zero, i.e. the parameter is fixed."""
        return np.diag(self.covariance) == 0.0


@dataclass(frozen=True)
class GammaPrecisionPrior:
    """Independent Gamma(shape, rate) precisions, fitted as log standard deviations.

    ``mean`` and ``covariance`` are moments of log SD, not a Gaussian density.
    All components are free; use a fixed covariance to specify known noise.
    """

    shape: object = 1.0
    rate: object = 1.0
    names: Sequence[str] | None = None

    def __post_init__(self):
        """Broadcast shape and rate to one entry per precision and validate them."""
        a, b = np.atleast_1d(self.shape).astype(float), np.atleast_1d(self.rate).astype(float)
        if a.ndim != 1 or b.ndim != 1 or not a.size or not b.size:
            raise ValueError("Gamma shape and rate must be non-empty scalars or vectors")
        try:
            a, b = (v.copy() for v in np.broadcast_arrays(a, b))
        except ValueError as exc:
            raise ValueError("Gamma shape and rate must have compatible dimensions") from exc
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or np.any(a <= 0) or np.any(b <= 0):
            raise ValueError("Gamma shape and rate must be finite and positive")
        names = None if self.names is None else tuple(str(n) for n in self.names)
        if names is not None and (len(names) != a.size or len(set(names)) != len(names)):
            raise ValueError("names must contain one unique entry per Gamma precision")
        object.__setattr__(self, "shape", a)
        object.__setattr__(self, "rate", b)
        object.__setattr__(self, "names", names)

    @property
    def dim(self) -> int:
        """Number of independent precisions."""
        return int(self.shape.size)

    @property
    def mean(self) -> np.ndarray:
        """Exact prior mean of each log SD, ``(log(rate) - digamma(shape)) / 2``."""
        return 0.5 * (np.log(self.rate) - digamma(self.shape))

    @property
    def covariance(self) -> np.ndarray:
        """Exact prior covariance of the log SDs, ``diag(trigamma(shape) / 4)``."""
        return np.diag(0.25 * polygamma(1, self.shape))

    @property
    def fixed_mask(self) -> np.ndarray:
        """Always false: a Gamma precision is never fixed."""
        return np.zeros(self.dim, dtype=bool)

    def log_prob_jax(self, rho):
        """Normalized density in log SD, including |d precision / d rho|."""
        return gamma_log_sd_density(rho, jnp.asarray(self.shape), jnp.asarray(self.rate))

    def sample(self, rng, size=None) -> np.ndarray:
        """Draw log SDs; ``size`` counts draws, each with a trailing dim axis."""
        draw_shape = (self.dim,) if size is None else (size, self.dim)
        precision = rng.gamma(self.shape, 1.0 / self.rate, size=draw_shape)
        if np.any(precision <= 0) or not np.all(np.isfinite(precision)):
            raise FloatingPointError("Gamma precision sampling underflowed or overflowed; check shape/rate")
        return -0.5 * np.log(precision)


def broadcast_prior(prior: GaussianPrior | GammaPrecisionPrior, dim: int, *, prefix: str) -> GaussianPrior | GammaPrecisionPrior:
    """Broadcast a one-dimensional prior independently over ``dim`` entries."""
    if dim < 1:
        raise ValueError("broadcast dimension must be >= 1")
    if isinstance(prior, GammaPrecisionPrior):
        if prior.dim not in {1, dim}:
            raise ValueError(f"{prefix} prior must have dimension 1 or {dim}")
        if prior.names is None:
            names = [f"{prefix}[{i}]" for i in range(dim)]
        elif prior.dim == dim:
            names = prior.names
        else:
            names = [f"{prior.names[0]}[{i}]" for i in range(dim)]
        return GammaPrecisionPrior(np.broadcast_to(prior.shape, (dim,)), np.broadcast_to(prior.rate, (dim,)), names)
    if prior.dim == dim:
        if prior.names is None:
            return GaussianPrior(prior.mean, prior.covariance, names=[f"{prefix}[{i}]" for i in range(dim)])
        return prior
    if prior.dim != 1:
        raise ValueError(f"{prefix} prior must have dimension 1 or {dim}")
    mean = np.repeat(prior.mean[0], dim)
    variance = float(prior.covariance[0, 0])
    cov = np.eye(dim) * variance
    if prior.names is None:
        names = [f"{prefix}[{i}]" for i in range(dim)]
    else:
        base = prior.names[0]
        names = [f"{base}[{i}]" for i in range(dim)]
    return GaussianPrior(mean, cov, names=names)


@dataclass(frozen=True)
class Priors:
    """Separate priors for static evolution and observation parameters.

    ``evolution`` may be omitted for an observation-only model, in which case
    it becomes a prior over zero parameters and ``theta`` is an empty vector::

        Priors(observation=GaussianPrior([0.0], [1.0], names=["slope"]))
    """

    evolution: GaussianPrior | None = None
    observation: GaussianPrior | None = None

    def __post_init__(self):
        """Require an observation prior; an omitted evolution prior becomes empty."""
        if self.observation is None:
            raise ValueError("an observation prior is required")
        if not isinstance(self.observation, GaussianPrior):
            raise TypeError("observation prior must be a GaussianPrior")
        if self.evolution is not None and not isinstance(self.evolution, GaussianPrior):
            raise TypeError("evolution prior must be a GaussianPrior")
        if self.evolution is None:
            object.__setattr__(self, "evolution", GaussianPrior.empty())

    @property
    def dim(self) -> int:
        """Total number of static parameters across both blocks."""
        return self.evolution.dim + self.observation.dim

    @property
    def mean(self) -> np.ndarray:
        """Stacked prior mean ``[theta, phi]``."""
        return np.concatenate([self.evolution.mean, self.observation.mean])

    @property
    def covariance(self) -> np.ndarray:
        """Block-diagonal prior covariance over ``[theta, phi]``."""
        a = self.evolution.covariance
        b = self.observation.covariance
        out = np.zeros((self.dim, self.dim), dtype=float)
        out[: a.shape[0], : a.shape[1]] = a
        out[a.shape[0] :, a.shape[1] :] = b
        # NOTE: block diag matrix assume prior independence between evolution and observation quantities
        return out

    @property
    def names(self) -> tuple[str, ...]:
        """Parameter names in fitted order, rejecting duplicates across blocks."""
        en = self.evolution.names or tuple(f"theta[{i}]" for i in range(self.evolution.dim))
        on = self.observation.names or tuple(f"phi[{i}]" for i in range(self.observation.dim))
        names = tuple(en) + tuple(on)
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique across evolution and observation blocks")
        return names
