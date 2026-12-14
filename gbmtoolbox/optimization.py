"""MAP optimization and observed-Hessian Laplace inference using JAX AD."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

_COMPILED_OBJECTIVE_CACHE = {}


# Persist compiled executables across processes, unless the user has already
# chosen a cache directory (``jax.config`` or ``JAX_COMPILATION_CACHE_DIR``).
# Disable with ``jax.config.update("jax_enable_compilation_cache", False)``.
def _configure_compilation_cache(config):
    """Set optional cache defaults only when supported and not user-configured."""
    if not hasattr(config, "jax_compilation_cache_dir") or config.jax_compilation_cache_dir is not None:
        return
    config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "gbmtoolbox" / "jax"))
    if hasattr(config, "jax_persistent_cache_min_compile_time_secs"):
        config.update("jax_persistent_cache_min_compile_time_secs", 0.5)


_configure_compilation_cache(jax.config)


@dataclass(frozen=True)
class Config:
    """Individual-fit configuration."""

    num_init: int = 4
    random_state: int | None = 42
    verbose: bool = True
    display: bool = False
    maxiter: int = 1000
    hard_bounds: Sequence[tuple[float | None, float | None] | None] | None = None

    hessian_method: str = "autodiff"
    hessian_relative_step: float = 1e-4
    condition_number_warn: float = 1e12

    filter_max_iter: int = 4
    filter_tol: float = 1e-8
    filter_damping: float = 1.0
    filter_jitter: float = 1e-9

    latent_uncertainty: str = "none"
    latent_samples: int | None = 1000
    latent_interval: float | None = 0.95
    parameter_scaling: bool = False

    #: Worker processes for ``individual_fit``: 1 fits subjects sequentially in
    #: this process, ``n > 1`` fits them in ``n`` processes, ``-1`` uses one per
    #: CPU. Results do not depend on this setting.
    n_jobs: int = 1

    def __post_init__(self):
        """Validate every setting and normalise the latent-uncertainty mode."""
        if not isinstance(self.num_init, int) or self.num_init < 1:
            raise ValueError("num_init must be a positive integer")
        if not isinstance(self.maxiter, int) or self.maxiter < 1:
            raise ValueError("maxiter must be a positive integer")
        if isinstance(self.n_jobs, (bool, np.bool_)) or not isinstance(self.n_jobs, (int, np.integer)) or not (self.n_jobs == -1 or self.n_jobs >= 1):
            raise ValueError("n_jobs must be a positive integer or -1")
        if not isinstance(self.parameter_scaling, bool):
            raise TypeError("parameter_scaling must be a boolean")
        if self.random_state is not None and (
            isinstance(self.random_state, (bool, np.bool_)) or not isinstance(self.random_state, (int, np.integer)) or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None")
        if self.hessian_method not in {"autodiff", "central_fd"}:
            raise ValueError("hessian_method must be 'autodiff' or 'central_fd'")
        if self.hessian_relative_step <= 0:
            raise ValueError("hessian_relative_step must be > 0")
        if self.condition_number_warn <= 1:
            raise ValueError("condition_number_warn must be > 1")
        if self.filter_max_iter < 1:
            raise ValueError("filter_max_iter must be >= 1")
        if self.filter_tol <= 0:
            raise ValueError("filter_tol must be > 0")
        if not (0 < self.filter_damping <= 1.0):
            raise ValueError("filter_damping must lie in (0, 1]")
        if self.filter_jitter < 0:
            raise ValueError("filter_jitter must be >= 0")

        mode = str(self.latent_uncertainty).lower()
        if mode not in {"none", "propagated", "filtered"}:
            raise ValueError("latent_uncertainty must be 'none', 'propagated', or 'filtered'")
        object.__setattr__(self, "latent_uncertainty", mode)
        if mode == "propagated":
            if self.latent_samples is None or int(self.latent_samples) < 2:
                raise ValueError("latent_samples must be >= 2 for propagated uncertainty")
            if self.latent_interval is None or not (0 < float(self.latent_interval) < 1):
                raise ValueError("latent_interval must lie in (0, 1) for propagated uncertainty")
            object.__setattr__(self, "latent_samples", int(self.latent_samples))
            object.__setattr__(self, "latent_interval", float(self.latent_interval))
        else:
            object.__setattr__(self, "latent_samples", None)
            object.__setattr__(self, "latent_interval", None)


@dataclass
class StartRecord:
    """A restart's true score and gradient, with SciPy's raw termination status.

    ``success`` requires both ``optimizer_success`` and ``objective_valid``.
    Finite penalties used during search never count as valid endpoints.
    """

    initial_parameters: np.ndarray
    final_parameters: np.ndarray
    log_joint: float
    success: bool
    status: int
    message: str
    n_iter: int
    gradient_norm: float
    n_evaluations: int = 0
    elapsed_seconds: float = 0.0
    optimizer_success: bool = False
    objective_valid: bool = True


@dataclass
class OptimizationDiagnostics:
    """Everything recorded about a fit other than the estimate itself.

    Covers the multi-start search (``starts``, ``search_path``), the winning
    optimiser run (``lbfgsb_*``, ``abs_grad``) and the separately recomputed
    observed Hessian (``hess_*``, ``laplace_*``). ``laplace_valid`` is false
    when the selected optimizer run has not converged, curvature is unavailable
    or not positive definite, or the mode is actively constrained by a bound.
    Failures have explicit reasons and do not silently repair the statistics.
    """

    starts: list[StartRecord] = field(default_factory=list)
    search_path: np.ndarray | None = None
    search_log_joint: np.ndarray | None = None
    lbfgsb_success: bool = False
    lbfgsb_status: int | None = None
    lbfgsb_message: str = ""
    abs_grad: float = np.nan
    n_invalid_evaluations: int = 0
    at_hard_bounds: np.ndarray | None = None
    hess_method: str = "autodiff"
    hess_raw_min_eig: float = np.nan
    hess_raw_max_eig: float = np.nan
    hess_condition_number: float = np.nan
    hess_ill_conditioned: bool = False
    laplace_valid: bool = False
    laplace_fragile: bool = False
    map_converged: bool = False
    hess_positive_definite: bool = False
    hess_available: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    n_evaluations: int = 0
    parameter_scaling: str = "none"
    objective_valid: bool = False
    boundary_constrained: bool = False
    laplace_failure_reason: str | None = None


@dataclass
class OptimizationResult:
    """MAP estimate for one subject plus its Laplace quantities.

    ``parameters`` is the full vector including any fixed entries, while
    ``free_parameters``, ``hessian`` and ``covariance`` live in the reduced
    free space picked out by ``free_mask``. ``covariance`` and ``log_evidence``
    are ``None``/``nan`` when Laplace inference is rejected. ``hessian`` is
    ``None`` when curvature evaluation itself is unavailable.
    """

    parameters: np.ndarray
    free_parameters: np.ndarray
    log_likelihood: float
    log_prior: float
    log_joint: float
    hessian: np.ndarray | None
    covariance: np.ndarray | None
    log_evidence: float
    diagnostics: OptimizationDiagnostics
    free_mask: np.ndarray


def _free_space(layout):
    """Reduce the prior to the free parameters the optimiser searches."""
    mean = np.asarray(layout.mean, dtype=float)
    covariance = np.asarray(layout.covariance, dtype=float)
    free_mask = layout.free_mask
    free_mean = mean[free_mask]
    free_covariance = covariance[np.ix_(free_mask, free_mask)]
    if free_covariance.size:
        eig = np.linalg.eigvalsh(free_covariance)
        if np.min(eig) <= 0:
            raise ValueError("free-parameter prior covariance must be positive definite")
        precision = np.linalg.inv(free_covariance)
        sign, logdet = np.linalg.slogdet(free_covariance)
        if sign <= 0:
            raise ValueError("free-parameter prior covariance must be positive definite")
        logdet_covariance = float(logdet)
    else:
        precision = np.zeros((0, 0), dtype=float)
        logdet_covariance = 0.0
    return mean, free_mask, free_mean, free_covariance, precision, logdet_covariance


def _reconstruct_host(free_values, mean, free_mask):
    """Put free-parameter values back into the full vector."""
    full = mean.copy()
    full[free_mask] = np.asarray(free_values, dtype=float)
    return full


def resolved_hard_bounds(config: Config, model):
    """Validate ``Config.hard_bounds`` against the model's resolved parameters.

    One entry is required per resolved parameter, in ``model.parameter_layout``
    order and including any estimated noise log-SDs; ``None`` leaves a
    parameter unbounded, as does ``None`` for either side of a pair.
    """
    if config.hard_bounds is None:
        return None
    bounds = tuple(config.hard_bounds)
    if len(bounds) != model.n_parameters:
        raise ValueError(f"hard_bounds must contain one entry per resolved parameter ({model.n_parameters}: {', '.join(model.parameter_layout.names)})")
    for j, pair in enumerate(bounds):
        if pair is None:
            continue
        if len(pair) != 2:
            raise ValueError(f"hard_bounds[{j}] must be (low, high) or None")
        lo, hi = pair
        if lo is not None and hi is not None and not lo < hi:
            raise ValueError(f"hard_bounds[{j}] must satisfy low < high")
        if model.parameter_layout.fixed_mask[j]:
            value = model.parameter_layout.mean[j]
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                raise ValueError(f"fixed parameter {model.parameter_layout.names[j]!r} has mean {value} outside its hard bounds {pair}")
    return bounds


def _free_bounds(resolved_bounds, free_mask):
    """Restrict hard bounds to the free parameters, in their order."""
    if resolved_bounds is None:
        return None
    out = []
    for is_free, pair in zip(free_mask, resolved_bounds):
        if not is_free:
            continue
        out.append((None, None) if pair is None else tuple(pair))
    return out


def _clip_to_bounds(x, bounds):
    """Move an initial point inside the L-BFGS-B bounds."""
    x = np.asarray(x, dtype=float).copy()
    if bounds is None:
        return x
    for j, (lo, hi) in enumerate(bounds):
        if lo is not None:
            x[j] = max(x[j], lo + 1e-10)
        if hi is not None:
            x[j] = min(x[j], hi - 1e-10)
    return x


def _active_bound_sides(parameters, hard_bounds, scales):
    """Identify active lower/upper search bounds with coordinate-relative tolerances."""
    lower = np.zeros(len(parameters), dtype=bool)
    upper = np.zeros(len(parameters), dtype=bool)
    if hard_bounds is None:
        return lower, upper
    for j, (value, pair) in enumerate(zip(parameters, hard_bounds)):
        if pair is None:
            continue
        lo, hi = pair
        if lo is not None:
            lower[j] = abs(value - lo) <= 1e-7 * max(scales[j], abs(value), abs(lo))
        if hi is not None:
            upper[j] = abs(value - hi) <= 1e-7 * max(scales[j], abs(value), abs(hi))
    return lower, upper


def _compiled_objective_functions(model, free_idx, config):
    """Return cached JAX objective/gradient/Hessian functions.

    The compiled functions receive data and prior quantities as arguments,
    rather than capturing their values in Python closures. This allows JAX
    compilation to be reused across repeated fits with the same model
    structure and array shapes.
    """

    free_idx = tuple(int(i) for i in free_idx)
    from .priors import GammaPrecisionPrior

    gamma = isinstance(model.parameter_layout.observation_noise_prior, GammaPrecisionPrior)
    key = (
        model.execution_key,
        free_idx,
        gamma,
        int(config.filter_max_iter),
        float(config.filter_tol),
        float(config.filter_damping),
        float(config.filter_jitter),
    )
    cached = _COMPILED_OBJECTIVE_CACHE.get(key)
    if cached is not None:
        return cached
    free_idx_j = jnp.asarray(free_idx, dtype=jnp.int32)

    def components(z, full_prior_mean, free_prior_mean, prior_precision, logdet_prior_covariance, prepared_data, correction_arguments, offset, transform):
        """Log-likelihood and log-prior at one free-parameter vector."""
        # Reconstruct full parameter vector.
        x = offset + transform @ z
        full = full_prior_mean.at[free_idx_j].set(x)
        run = model.evaluate_jax(
            full,
            prepared_data,
            filter_max_iter=config.filter_max_iter,
            filter_tol=config.filter_tol,
            filter_damping=config.filter_damping,
            filter_jitter=config.filter_jitter,
        )
        loglik = jnp.sum(run["loglik"])
        d = x.shape[0]
        delta = x - free_prior_mean
        quadratic = delta @ prior_precision @ delta
        logprior = -0.5 * (d * jnp.log(2.0 * jnp.pi) + logdet_prior_covariance + quadratic)
        logprior = logprior + model.parameter_layout.log_prior_correction_jax(full, correction_arguments)
        return loglik, logprior

    def negative_log_joint(x, *args):
        """Objective minimised by L-BFGS-B: minus the log joint."""
        loglik, logprior = components(x, *args)
        return -(loglik + logprior)

    def objective_with_components(x, *args):
        """Objective plus its log-likelihood and log-prior, for value_and_grad."""
        loglik, logprior = components(x, *args)
        return -(loglik + logprior), (loglik, logprior)

    compiled = {
        "components": jax.jit(components),
        "value": jax.jit(negative_log_joint),
        "value_and_grad": jax.jit(jax.value_and_grad(objective_with_components, has_aux=True)),
        "hessian": jax.jit(jax.hessian(negative_log_joint)),
    }
    _COMPILED_OBJECTIVE_CACHE[key] = compiled
    return compiled


def _objective_context(model, config, prepared_data):
    """Prepare shared objective arguments for validation and optimization."""
    layout = model.parameter_layout
    mean, mask, free_mean, cov, precision, logdet = _free_space(layout)
    resolved_bounds = resolved_hard_bounds(config, model)
    bounds = _free_bounds(resolved_bounds, mask)
    d = free_mean.size
    if config.parameter_scaling and d:
        offset = free_mean.copy()
        # A full whitening rotates box constraints; diagonal scaling preserves them.
        transform = np.diag(np.sqrt(np.diag(cov))) if bounds is not None else np.linalg.cholesky(cov)
        scaling = "diagonal" if bounds is not None else "cholesky"
    else:
        offset, transform, scaling = np.zeros(d), np.eye(d), "none"
    inverse = np.linalg.inv(transform) if d else transform.copy()
    if bounds is None:
        optimizer_bounds = None
    else:
        optimizer_bounds = [
            (None if lo is None else (lo - offset[i]) / transform[i, i], None if hi is None else (hi - offset[i]) / transform[i, i])
            for i, (lo, hi) in enumerate(bounds)
        ]
    args = (
        jnp.asarray(mean),
        jnp.asarray(free_mean),
        jnp.asarray(precision),
        jnp.asarray(logdet),
        prepared_data,
        layout.prior_correction_arguments(),
        jnp.asarray(offset),
        jnp.asarray(transform),
    )
    return dict(
        mean=mean,
        mask=mask,
        free_mean=free_mean,
        covariance=cov,
        bounds=bounds,
        resolved_bounds=resolved_bounds,
        optimizer_bounds=optimizer_bounds,
        offset=offset,
        transform=transform,
        inverse=inverse,
        scaling=scaling,
        args=args,
        compiled=_compiled_objective_functions(model, np.flatnonzero(mask), config),
    )


def _finite_objective_result(result):
    """Check actual density components and gradient, before SciPy penalties."""
    (value, (ll, lp)), grad = result
    return bool(np.all(np.isfinite([value, ll, lp])) and np.all(np.isfinite(grad)))


def preflight_objective(model, config, prepared_data):
    """Warm and check exactly the executable subsequently used by SciPy."""
    context = _objective_context(model, config, prepared_data)
    x0 = _clip_to_bounds(context["free_mean"], context["bounds"])
    z0 = context["inverse"] @ (x0 - context["offset"])
    result = context["compiled"]["value_and_grad"](jnp.asarray(z0), *context["args"])
    (value, (ll, lp)), grad = jax.device_get(result)
    if not _finite_objective_result(((value, (ll, lp)), grad)):
        full = _reconstruct_host(x0, context["mean"], context["mask"])
        error = model.covariance_error(full, prepared_data)
        if error is not None:
            raise ValueError(error)
        raise ValueError("JAX likelihood, prior or gradient is non-finite at the initial point")
    context["preflight_result"] = ((value, (ll, lp)), grad)
    context["preflight_z"] = z0
    return context


def central_hessian(func, x, relative_step=1e-4):
    """Central finite-difference Hessian retained as a validation backend."""
    x = np.asarray(x, dtype=float).reshape(-1)
    d = x.size
    H = np.zeros((d, d), dtype=float)
    if d == 0:
        return H
    h = relative_step * np.maximum(1.0, np.abs(x))
    f0 = float(func(x))
    if not np.isfinite(f0):
        raise FloatingPointError("objective is non-finite at MAP during Hessian calculation")
    for i in range(d):
        xp = x.copy()
        xm = x.copy()
        xp[i] += h[i]
        xm[i] -= h[i]
        fp, fm = float(func(xp)), float(func(xm))
        H[i, i] = (fp - 2.0 * f0 + fm) / (h[i] ** 2)
        for j in range(i + 1, d):
            xpp = x.copy()
            xpm = x.copy()
            xmp = x.copy()
            xmm = x.copy()
            xpp[i] += h[i]
            xpp[j] += h[j]
            xpm[i] += h[i]
            xpm[j] -= h[j]
            xmp[i] -= h[i]
            xmp[j] += h[j]
            xmm[i] -= h[i]
            xmm[j] -= h[j]
            vals = np.array([func(xpp), func(xpm), func(xmp), func(xmm)], dtype=float)
            if not np.all(np.isfinite(vals)):
                raise FloatingPointError("objective is non-finite near MAP during Hessian calculation")
            Hij = (vals[0] - vals[1] - vals[2] + vals[3]) / (4.0 * h[i] * h[j])
            H[i, j] = H[j, i] = Hij
    return 0.5 * (H + H.T)


def optimize_map(subject_data, model, config: Config, *, rng=None, prepared_data=None, objective_context=None) -> OptimizationResult:
    """Fit one subject: multi-start MAP, then an independent Laplace step.

    The pipeline is deliberately two-stage::

        multi-start L-BFGS-B  ->  MAP  ->  observed Hessian  ->  covariance, evidence

    The quasi-Newton curvature that L-BFGS-B builds up while searching is
    *never* reused for the Laplace approximation. The Hessian is recomputed
    from scratch at the MAP, by automatic differentiation of the same objective
    the optimiser minimised, and it is not repaired by clipping eigenvalues.
    A valid MAP can therefore come back with ``laplace_valid=False``, which is
    reported rather than hidden.

    Parameters fixed by a zero prior variance are removed from the search
    entirely: the optimiser works in the reduced free space and the full vector
    is reassembled afterwards. A model with no free parameters at all is scored
    at its prior mean without optimising.
    """
    from .state_model import prepare_subject_data

    total_started = perf_counter()
    if rng is None:
        rng = np.random.default_rng(config.random_state)
    prepared = prepare_subject_data(subject_data) if prepared_data is None else prepared_data
    context = _objective_context(model, config, prepared) if objective_context is None else objective_context
    mean, free_mask = context["mean"], context["mask"]
    free_mean, free_covariance = context["free_mean"], context["covariance"]
    bounds, resolved_hard_bounds = context["bounds"], context["resolved_bounds"]
    offset, transform, inverse = context["offset"], context["transform"], context["inverse"]
    d = int(np.sum(free_mask))
    compiled, args = context["compiled"], context["args"]

    def to_free(z):
        """Optimizer coordinates to free-parameter coordinates."""
        return offset + transform @ np.asarray(z, dtype=float)

    def to_optimizer(x):
        """Free-parameter coordinates to optimizer coordinates."""
        return inverse @ (np.asarray(x, dtype=float) - offset)

    def objective_jax(x):
        """Negative log joint at ``x``."""
        return compiled["value"](x, *args)

    def objective_value_and_grad_jax(x):
        """Negative log joint and its exact gradient at ``x``."""
        return compiled["value_and_grad"](x, *args)

    def objective_hessian_jax(x):
        """Observed Hessian of the negative log joint at ``x``."""
        return compiled["hessian"](x, *args)

    first_started = perf_counter()
    first_z = to_optimizer(_clip_to_bounds(free_mean, bounds))
    if "preflight_result" in context and np.array_equal(first_z, context["preflight_z"]):
        first_result = context["preflight_result"]
    else:
        first_result = jax.device_get(objective_value_and_grad_jax(jnp.asarray(first_z)))
    first_seconds = perf_counter() - first_started

    if d == 0:
        if not _finite_objective_result(first_result):
            error = model.covariance_error(mean, prepared)
            detail = f": {error}" if error is not None else ""
            raise FloatingPointError(f"all-fixed model has a non-finite objective, likelihood, prior or gradient{detail}")
        (_, (ll, lp)), _ = first_result
        ll = float(ll)
        lp = float(lp)
        diagnostics = OptimizationDiagnostics(
            search_path=np.zeros((1, 0)),
            search_log_joint=np.array([ll + lp]),
            lbfgsb_success=True,
            lbfgsb_status=0,
            lbfgsb_message="all static parameters fixed",
            abs_grad=0.0,
            at_hard_bounds=np.zeros(model.n_parameters, dtype=bool),
            hess_method=config.hessian_method,
            laplace_valid=True,
            laplace_fragile=False,
            map_converged=True,
            hess_positive_definite=True,
            hess_available=True,
            timings={
                "first_objective": first_seconds,
                "optimization": 0.0,
                "hessian": 0.0,
                "map_components": 0.0,
                "optimize_total": perf_counter() - total_started,
            },
            parameter_scaling=context["scaling"],
            objective_valid=True,
        )
        return OptimizationResult(mean.copy(), np.zeros(0), ll, lp, ll + lp, np.zeros((0, 0)), np.zeros((0, 0)), ll + lp, diagnostics, free_mask)

    invalid_count = int(not _finite_objective_result(first_result))
    # Reuse the warmed evaluation on SciPy's first request.
    last_x, last_result = first_z.copy(), first_result

    def evaluate(x):
        """Cache actual value/components/gradient for SciPy and endpoint checks."""
        nonlocal invalid_count, last_x, last_result
        if not np.array_equal(x, last_x):
            last_x = np.asarray(x, dtype=float).copy()
            last_result = jax.device_get(objective_value_and_grad_jax(jnp.asarray(x, dtype=jnp.float64)))
            if not _finite_objective_result(last_result):
                invalid_count += 1
        return last_result

    def scipy_fun(x):
        """Use finite penalties during search; endpoints are validated separately."""
        result = evaluate(x)
        if not _finite_objective_result(result):
            return (1e100, np.zeros_like(np.asarray(x, dtype=float)))
        (value, _), grad = result
        value_np = float(value)
        grad_np = np.asarray(grad, dtype=float)
        return value_np, grad_np

    init_list = [_clip_to_bounds(free_mean, bounds)]
    for _ in range(config.num_init - 1):
        init_list.append(_clip_to_bounds(rng.multivariate_normal(free_mean, free_covariance), bounds))

    starts = []
    best = None
    best_fval = np.inf
    best_path = None
    best_path_log_joint = None
    best_success = False
    best_result = None
    optimization_started = perf_counter()

    def log_joint_at(z):
        """Log joint at ``z``, reusing SciPy's latest evaluation when it is there."""
        if np.array_equal(z, last_x):
            return -float(last_result[0][0])
        return -float(objective_jax(jnp.asarray(z, dtype=jnp.float64)))

    for init in init_list:
        z_init = to_optimizer(init)
        path = [z_init.copy()]
        # The start's own value is filled in only if this start wins.
        path_log_joint = [np.nan]

        def callback(xk):
            """Record the search path and its log joint for this start."""
            # `path` is rebound each iteration and L-BFGS-B calls this
            # synchronously, so the closure always appends to the current start.
            path.append(np.asarray(xk, dtype=float).copy())
            path_log_joint.append(log_joint_at(xk))

        start_started = perf_counter()
        res = minimize(
            scipy_fun, z_init, method="L-BFGS-B", jac=True, bounds=context["optimizer_bounds"], callback=callback, options={"maxiter": config.maxiter}
        )
        endpoint_result = evaluate(res.x)
        (value, _), grad_j = endpoint_result
        fval = float(value)
        grad = np.asarray(grad_j, dtype=float)
        objective_valid = bool(np.all(np.isfinite(res.x)) and _finite_objective_result(endpoint_result))
        successful = bool(res.success and objective_valid)
        logjoint = -fval
        starts.append(
            StartRecord(
                initial_parameters=_reconstruct_host(init, mean, free_mask),
                final_parameters=_reconstruct_host(to_free(res.x), mean, free_mask),
                log_joint=logjoint,
                success=successful,
                status=int(res.status),
                message=str(res.message),
                n_iter=int(getattr(res, "nit", 0)),
                gradient_norm=float(np.linalg.norm(inverse.T @ grad)) if np.all(np.isfinite(grad)) else np.nan,
                n_evaluations=int(getattr(res, "nfev", 0)),
                elapsed_seconds=perf_counter() - start_started,
                optimizer_success=bool(res.success),
                objective_valid=objective_valid,
            )
        )
        if objective_valid and (best is None or (successful and not best_success) or (successful == best_success and fval < best_fval)):
            best = res
            best_success = successful
            best_fval = float(fval)
            best_path = np.vstack(path)
            best_path_log_joint = np.asarray(path_log_joint, dtype=float)
            best_result = endpoint_result

    if best is None or not np.isfinite(best_fval):
        error = model.covariance_error(_reconstruct_host(to_free(last_x), mean, free_mask), prepared)
        detail = f": {error}" if error is not None else ""
        raise RuntimeError(f"MAP optimization did not find an endpoint with finite objective components and gradient{detail}")

    best_path_log_joint[0] = log_joint_at(best_path[0])
    optimization_seconds = perf_counter() - optimization_started
    zhat = np.asarray(best.x, dtype=float)
    xhat = to_free(zhat)
    full_hat = _reconstruct_host(xhat, mean, free_mask)
    components_started = perf_counter()
    # Value-and-gradient already returns the density components as auxiliary outputs.
    final_result = best_result
    (_, (final_ll_j, final_lp_j)), _ = final_result
    final_ll, final_lp = float(final_ll_j), float(final_lp_j)
    components_seconds = perf_counter() - components_started
    logjoint = final_ll + final_lp
    lower, upper = _active_bound_sides(full_hat, resolved_hard_bounds, np.sqrt(np.diag(model.parameter_layout.covariance)))
    at_bounds_full = lower | upper
    at_any_bound = bool(np.any(at_bounds_full))
    best_gradient = inverse.T @ np.asarray(final_result[1], dtype=float)
    standardized_gradient = best_gradient * np.sqrt(np.diag(free_covariance))
    boundary_constrained = bool(np.any(lower[free_mask] & (standardized_gradient > 1e-6)) or np.any(upper[free_mask] & (standardized_gradient < -1e-6)))

    hessian_started = perf_counter()
    hessian_error = None
    try:
        if config.hessian_method == "autodiff":
            H_z = np.asarray(objective_hessian_jax(jnp.asarray(zhat, dtype=jnp.float64)), dtype=float)
            H = inverse.T @ H_z @ inverse
        else:
            H = central_hessian(lambda x: float(objective_jax(jnp.asarray(to_optimizer(x), dtype=jnp.float64))), xhat, config.hessian_relative_step)
        H = 0.5 * (H + H.T)
        if not np.all(np.isfinite(H)):
            raise FloatingPointError("observed Hessian contains non-finite values")
        eig = np.linalg.eigvalsh(H)
        min_eig, max_eig = float(np.min(eig)), float(np.max(eig))
        positive_definite = bool(np.all(eig > 0.0))
    except (ArithmeticError, ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
        # The objective and first derivative were validated independently.
        # Curvature failure must not discard that usable optimizer result.
        H = None
        min_eig = max_eig = np.nan
        positive_definite = False
        hessian_error = f"Hessian unavailable: {type(exc).__name__}: {exc}"
    hessian_seconds = perf_counter() - hessian_started
    condition_number = float(max_eig / min_eig) if positive_definite and min_eig > 0 else np.inf
    ill = bool(positive_definite and (not np.isfinite(condition_number) or condition_number >= config.condition_number_warn))
    map_converged = best_success
    laplace_valid = bool(positive_definite and map_converged and not boundary_constrained)
    laplace_fragile = bool(laplace_valid and (ill or at_any_bound))
    if not map_converged:
        laplace_failure_reason = "MAP optimization did not converge"
    elif hessian_error is not None:
        laplace_failure_reason = hessian_error
    elif boundary_constrained:
        laplace_failure_reason = "boundary mode is not stationary for the unconstrained objective"
    elif not positive_definite:
        laplace_failure_reason = "observed Hessian is not positive definite"
    else:
        laplace_failure_reason = None

    if ill and config.verbose:
        warnings.warn("observed Hessian is ill-conditioned; Laplace uncertainty/evidence may be unreliable", RuntimeWarning, stacklevel=2)
    if at_any_bound and config.verbose:
        warnings.warn("MAP estimate lies on a hard bound; the Gaussian Laplace approximation may be unreliable", RuntimeWarning, stacklevel=2)
    if not map_converged and config.verbose:
        warnings.warn("MAP optimization did not converge; covariance and log evidence are unavailable", RuntimeWarning, stacklevel=2)
    if hessian_error is not None and config.verbose:
        warnings.warn(hessian_error, RuntimeWarning, stacklevel=2)

    if laplace_valid:
        covariance = np.linalg.inv(H)
        sign, logdet_hessian = np.linalg.slogdet(H)
        log_evidence = float(logjoint + 0.5 * d * np.log(2.0 * np.pi) - 0.5 * logdet_hessian) if sign > 0 else np.nan
    else:
        covariance = None
        log_evidence = np.nan

    diagnostics = OptimizationDiagnostics(
        starts=starts,
        search_path=np.asarray([_reconstruct_host(to_free(x), mean, free_mask) for x in best_path]),
        search_log_joint=best_path_log_joint,
        lbfgsb_success=bool(best.success),
        lbfgsb_status=int(best.status),
        lbfgsb_message=str(best.message),
        abs_grad=float(np.linalg.norm(best_gradient)) if np.all(np.isfinite(best_gradient)) else np.nan,
        n_invalid_evaluations=invalid_count,
        at_hard_bounds=at_bounds_full,
        hess_method=config.hessian_method,
        hess_raw_min_eig=min_eig,
        hess_raw_max_eig=max_eig,
        hess_condition_number=condition_number,
        hess_ill_conditioned=ill,
        laplace_valid=laplace_valid,
        laplace_fragile=laplace_fragile,
        map_converged=map_converged,
        hess_positive_definite=positive_definite,
        hess_available=H is not None,
        timings={
            "first_objective": first_seconds,
            "optimization": optimization_seconds,
            "map_components": components_seconds,
            "hessian": hessian_seconds,
            "optimize_total": perf_counter() - total_started,
        },
        n_evaluations=sum(s.n_evaluations for s in starts),
        parameter_scaling=context["scaling"],
        objective_valid=True,
        boundary_constrained=boundary_constrained,
        laplace_failure_reason=laplace_failure_reason,
    )
    return OptimizationResult(full_hat, xhat, final_ll, final_lp, logjoint, H, covariance, log_evidence, diagnostics, free_mask)
