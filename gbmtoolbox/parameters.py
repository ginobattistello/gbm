"""Resolved static-parameter layout for GBM Toolbox models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .priors import GammaPrecisionPrior, GaussianPrior, Priors, broadcast_prior, gamma_log_sd_density

#: Prior sample size (``nu0``) of the default observation-noise prior, in
#: pseudo-observations.  ``nu0 = 2`` corresponds to the ``Ga(1, 1)`` prior on
#: observation precision used by default in the VBA toolbox.
DEFAULT_OBSERVATION_NOISE_PRIOR_SAMPLE_SIZE = 2.0


def _observation_noise_names(dim: int) -> tuple[str, ...]:
    """Name the estimated observation-noise SDs."""
    if dim > 1:
        return tuple(f"log_observation_sd[{i}]" for i in range(dim))
    return ("log_observation_sd",)


def _gamma_precision_prior(scale: float, prior_sample_size: float, dim: int) -> GammaPrecisionPrior:
    """Conjugate ``Gamma(nu0/2, nu0*s0**2/2)`` precision prior, broadcast over ``dim``."""
    a0 = prior_sample_size / 2.0
    b0 = prior_sample_size * scale**2 / 2.0
    return GammaPrecisionPrior(np.full(dim, a0), np.full(dim, b0), names=_observation_noise_names(dim))


def default_observation_noise_prior(dim: int) -> GammaPrecisionPrior:
    """Exact VBA Gamma(1, 1) precision prior, evaluated in log SD.

    Its 95% SD interval is [0.52, 6.29], in outcome units. The prior is
    proper and fixed, not scale invariant or inferred from the fitted data.
    """
    if not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("observation noise dimension must be a positive integer")
    return _gamma_precision_prior(1.0, DEFAULT_OBSERVATION_NOISE_PRIOR_SAMPLE_SIZE, int(dim))


def robust_scale(y) -> float:
    """Robust estimate of the scale of ``y`` (``1.4826 * MAD``).

    The constant makes this consistent with the standard deviation for Gaussian
    data, while a handful of outliers leave it essentially unchanged.  With 5%
    contamination the sample standard deviation of a unit-noise outcome inflates
    to roughly 3, whereas this stays near 1.  Returns ``0.0`` when the outcome
    carries no scale information (constant, or a single trial).
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size < 2:
        return 0.0
    mad = float(np.median(np.abs(y - np.median(y))))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 0.0:
        # A median-based scale collapses when more than half the trials share a
        # value; fall back to the standard deviation before giving up.
        sd = float(np.std(y))
        scale = sd if np.isfinite(sd) and sd > 0.0 else 0.0
    return scale


def observation_noise_prior_from_scale(y=None, dim: int = 1, *, prior_scale: float | None = None, prior_sample_size: float = 2.0) -> GammaPrecisionPrior:
    r"""Observation-noise prior specified by a scale and a prior sample size.

    The noise prior is described the way a conjugate analysis would describe
    it -- by the noise scale you expect, ``s0``, and the number of
    pseudo-observations of prior information, ``nu0`` -- rather than by a
    variance on ``log_observation_sd``, which is hard to reason about.

    The result is the exact conjugate prior on the observation *precision*,
    ``lambda ~ Gamma(a0, b0)`` with ``a0 = nu0/2`` and ``b0 = nu0*s0**2/2``, so
    that ``E[lambda] = 1/s0**2``. Like the default, it is evaluated exactly in
    ``log_observation_sd``, including the change-of-variables Jacobian.
    ``prior_scale=1, prior_sample_size=2`` is identical to the default prior.

    ``prior_sample_size`` sets the strength directly: ``nu0 = 2`` (the default)
    gives a central 95% prior interval of about ``[0.52, 6.29]`` times the
    scale, while ``nu0 = 10`` is substantially more informative.

    ``prior_scale`` is ``s0``.  Passing ``y`` instead estimates it robustly from
    the data as ``1.4826 * MAD(y)``, a conservative starting point that assumes
    the model explains none of the variance and that is insensitive to outliers.
    Reading the scale from the data is an empirical-Bayes choice, so it is
    opt-in rather than the default::

        model = StateModel(
            ...,
            observation_noise_prior=observation_noise_prior_from_scale(subject["y"]),
        )

    A change of units requires consistent transformation of predictions and
    affected scientific parameter priors as well as this noise scale.
    """
    if prior_scale is None:
        if y is None:
            raise ValueError("pass either y or prior_scale")
        scale = robust_scale(y)
        if scale <= 0.0:
            raise ValueError("y carries no scale information (constant or a single trial); pass prior_scale instead")
    else:
        scale = float(prior_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("prior_scale must be finite and positive")

    nu0 = float(prior_sample_size)
    if not np.isfinite(nu0) or nu0 <= 0.0:
        raise ValueError("prior_sample_size must be finite and positive")
    if not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("observation noise dimension must be a positive integer")
    return _gamma_precision_prior(scale, nu0, int(dim))


@dataclass(frozen=True)
class ParameterLayout:
    """Bookkeeping for the full fitted vector ``[theta, phi, rho_Q, rho_R]``."""

    mean: np.ndarray
    covariance: np.ndarray
    names: tuple[str, ...]
    theta_slice: slice
    phi_slice: slice
    process_noise_slice: slice
    observation_noise_slice: slice
    process_noise_prior: GaussianPrior | None
    observation_noise_prior: GaussianPrior | GammaPrecisionPrior | None

    @property
    def dim(self) -> int:
        """Length of the full fitted vector."""
        return int(self.mean.size)

    @property
    def fixed_mask(self) -> np.ndarray:
        """True for parameters pinned at their prior mean by a zero variance."""
        fixed = np.diag(self.covariance) == 0.0
        if isinstance(self.observation_noise_prior, GammaPrecisionPrior):
            fixed[self.observation_noise_slice] = False
        return fixed

    @property
    def free_mask(self) -> np.ndarray:
        """True for parameters the optimiser actually searches over."""
        return ~self.fixed_mask

    def unpack(self, parameters):
        """Split a fitted vector into its four blocks, each possibly empty."""
        p = parameters
        return (p[self.theta_slice], p[self.phi_slice], p[self.process_noise_slice], p[self.observation_noise_slice])

    def prior_correction_arguments(self):
        """Dynamic exact-prior quantities, reusable across compiled fits."""
        import jax.numpy as jnp

        prior = self.observation_noise_prior
        if isinstance(prior, GammaPrecisionPrior):
            return tuple(jnp.asarray(v) for v in (prior.shape, prior.rate, prior.mean, np.diag(prior.covariance)))
        return tuple(jnp.zeros((0,), dtype=jnp.float64) for _ in range(4))

    def log_prior_correction_jax(self, parameters, correction_arguments=None):
        """Replace the independent Gaussian moment proxy by the exact density.

        The Gaussian free-space density is evaluated by optimization.py. Gamma
        entries are always free and independent of the other prior blocks.
        """
        import jax.numpy as jnp

        prior = self.observation_noise_prior
        if not isinstance(prior, GammaPrecisionPrior):
            return jnp.asarray(0.0, dtype=jnp.float64)
        rho = parameters[self.observation_noise_slice]
        a, b, mu, var = self.prior_correction_arguments() if correction_arguments is None else correction_arguments
        proxy = -0.5 * jnp.sum(jnp.log(2.0 * jnp.pi * var) + (rho - mu) ** 2 / var)
        return gamma_log_sd_density(rho, a, b) - proxy

    def sample_prior(self, rng, n_samples: int) -> np.ndarray:
        """Sample actual priors, including exact Gamma precisions."""
        if self.dim == 0:
            return np.zeros((n_samples, 0))
        draws = rng.multivariate_normal(self.mean, self.covariance, size=n_samples)
        draws[:, self.fixed_mask] = self.mean[self.fixed_mask]
        if isinstance(self.observation_noise_prior, GammaPrecisionPrior):
            draws[:, self.observation_noise_slice] = self.observation_noise_prior.sample(rng, n_samples)
        return draws


def _block_diag(blocks: list[np.ndarray]) -> np.ndarray:
    """Assemble prior blocks into one block-diagonal covariance."""
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n), dtype=float)
    start = 0
    for b in blocks:
        d = b.shape[0]
        out[start : start + d, start : start + d] = b
        start += d
    return out


def _validate_noise_priors(process_prior, observation_prior, *, process_estimated, observation_estimated):
    """Reject unsupported distributions and supplied priors that would be unused."""
    if process_prior is not None and not isinstance(process_prior, GaussianPrior):
        raise TypeError("process_noise_prior must be a GaussianPrior")
    if observation_prior is not None and not isinstance(observation_prior, (GaussianPrior, GammaPrecisionPrior)):
        raise TypeError("observation_noise_prior must be a GaussianPrior or GammaPrecisionPrior")
    if process_prior is not None and not process_estimated:
        raise ValueError("process_noise_prior requires process_covariance='diagonal'")
    if observation_prior is not None and not observation_estimated:
        raise ValueError("observation_noise_prior requires estimated Gaussian observation covariance")
    if process_estimated and process_prior is None:
        raise ValueError("process_noise_prior is required when process_covariance='diagonal'")


def build_parameter_layout(
    priors: Priors,
    *,
    process_noise_dim: int = 0,
    process_noise_prior: GaussianPrior | None = None,
    observation_noise_dim: int = 0,
    observation_noise_prior: GaussianPrior | GammaPrecisionPrior | None = None,
) -> ParameterLayout:
    """Construct the resolved full parameter vector and block-diagonal prior."""
    _validate_noise_priors(
        process_noise_prior, observation_noise_prior, process_estimated=bool(process_noise_dim), observation_estimated=bool(observation_noise_dim)
    )
    blocks = [priors.evolution, priors.observation]
    theta_slice = slice(0, priors.evolution.dim)
    phi_slice = slice(priors.evolution.dim, priors.dim)
    cursor = priors.dim

    pq = None
    if process_noise_dim:
        if process_noise_prior is None:
            raise ValueError("process_noise_prior is required when process_covariance='diagonal'")
        pq = broadcast_prior(process_noise_prior, process_noise_dim, prefix="log_process_sd")
        blocks.append(pq)
        process_slice = slice(cursor, cursor + pq.dim)
        cursor += pq.dim
    else:
        process_slice = slice(cursor, cursor)

    pr = None
    if observation_noise_dim:
        if observation_noise_prior is None:
            observation_noise_prior = default_observation_noise_prior(observation_noise_dim)
        pr = broadcast_prior(observation_noise_prior, observation_noise_dim, prefix="log_observation_sd")
        blocks.append(pr)
        observation_slice = slice(cursor, cursor + pr.dim)
        cursor += pr.dim
    else:
        observation_slice = slice(cursor, cursor)

    mean = np.concatenate([b.mean for b in blocks])
    covariance = _block_diag([b.covariance for b in blocks])
    names_list = list(priors.names)
    if pq is not None:
        names_list.extend(pq.names or tuple(f"log_process_sd[{i}]" for i in range(pq.dim)))
    if pr is not None:
        names_list.extend(pr.names or tuple(f"log_observation_sd[{i}]" for i in range(pr.dim)))
    names = tuple(names_list)
    if len(set(names)) != len(names):
        raise ValueError("parameter names must be unique across all parameter blocks")

    return ParameterLayout(
        mean=mean,
        covariance=covariance,
        names=names,
        theta_slice=theta_slice,
        phi_slice=phi_slice,
        process_noise_slice=process_slice,
        observation_noise_slice=observation_slice,
        process_noise_prior=pq,
        observation_noise_prior=pr,
    )
