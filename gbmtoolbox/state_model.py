"""Generative state-model definition and JAX likelihood helpers."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .families import get_family
from .linalg import covariance_valid
from .optimization import Config
from .parameters import ParameterLayout, _validate_noise_priors, build_parameter_layout
from .priors import GammaPrecisionPrior, GaussianPrior, Priors, covariance_matrix

_EVALUATOR_CACHE = {}


def _static_key(value):
    """Hash fixed numeric settings; callables are identified by identity."""
    if value is None or isinstance(value, str):
        return value
    if callable(value):
        return ("callable", id(value))
    arr = np.asarray(value)
    return (arr.shape, arr.dtype.str, arr.tobytes())


def filter_settings(config=None):
    """Filter settings as a hashable tuple; ``None`` means the ``Config`` defaults.

    Standalone evaluation and fitting therefore run the same filter unless a
    different ``Config`` is passed explicitly.
    """
    if config is None:
        config = _DEFAULT_CONFIG
    return (int(config.filter_max_iter), float(config.filter_tol), float(config.filter_damping), float(config.filter_jitter))


_DEFAULT_CONFIG = Config(verbose=False)
_DEFAULT_FILTER_SETTINGS = filter_settings()


def compiled_evaluator(model, config=None):
    """Reuse the full evaluator across subjects and changes of prior values."""
    settings = filter_settings(config)
    key = (model.execution_key, settings)
    if key not in _EVALUATOR_CACHE:

        def evaluate(parameters, prepared_data):
            """Full model evaluation with the filter settings fixed at compile time."""
            return model.evaluate_jax(
                parameters, prepared_data, filter_max_iter=settings[0], filter_tol=settings[1], filter_damping=settings[2], filter_jitter=settings[3]
            )

        _EVALUATOR_CACHE[key] = jax.jit(evaluate)
    return _EVALUATOR_CACHE[key]


def _checked_input(value, T: int, label: str) -> np.ndarray:
    """Check one input array is numeric and, unless scalar, has ``T`` trials."""
    arr = np.asarray(value)
    if arr.dtype.kind not in "biufc":
        raise TypeError(f"{label} must be numeric/bool for the JAX backend")
    if arr.ndim and arr.shape[0] != T:
        raise ValueError(f"{label} has first dimension {arr.shape[0]}, expected {T}")
    return arr


def _map_inputs(u: Any, T: int, fn):
    """Apply ``fn`` to every checked input array, preserving a dict structure."""
    if u is None:
        return None
    if isinstance(u, dict):
        return {key: fn(_checked_input(value, T, f"input field {key!r}")) for key, value in u.items()}
    return fn(_checked_input(u, T, "trial input"))


def trial_input(u: Any, t: int, T: int):
    """Host-side extraction of modeller-defined inputs for trial ``t``."""
    return _map_inputs(u, T, lambda arr: arr if arr.ndim == 0 else arr[t])


def _prepare_u(u: Any, T: int):
    """Convert trial inputs to fixed-shape JAX arrays, checking lengths."""
    return _map_inputs(u, T, lambda arr: jnp.asarray(np.broadcast_to(arr, (T,)) if arr.ndim == 0 else arr))


def prepare_subject_data(subject_data: dict):
    """Convert one validated subject to a fixed-shape JAX pytree."""
    y = np.asarray(subject_data["y"])
    if y.ndim == 0 or y.shape[0] == 0:
        raise ValueError("y must contain at least one trial")
    T = int(y.shape[0])
    return {"y": jnp.asarray(y), "u": _prepare_u(subject_data.get("u", None), T)}


def _expand_covariance_jax(value, dim: int):
    """Expand scalar or diagonal covariance notation to a matrix."""
    arr = jnp.asarray(value, dtype=jnp.float64)
    if arr.ndim == 0:
        return jnp.eye(dim, dtype=arr.dtype) * arr
    if arr.ndim == 1:
        return jnp.diag(arr)
    return arr


def _mode(value):
    """Classify how a covariance was supplied."""
    if value is None:
        return "none"
    if isinstance(value, str):
        v = value.lower()
        if v not in {"none", "diagonal"}:
            raise ValueError("covariance string mode must be 'none' or 'diagonal'")
        return v
    return "custom" if callable(value) else "fixed"


def _identity_evolution(x, theta, u_t, y_t):
    """Default evolution for observation-only models: the state never changes."""
    return x


@dataclass(frozen=True)
class StateModel:
    """Generative model used by all GBM Toolbox inference routines.

    Trial order is ``x_t -> predictor eta_t -> likelihood(y_t) -> evolution -> x_{t+1}``.

    For Gaussian outcomes ``observation`` returns the mean.  For Bernoulli and
    categorical outcomes it returns logits (not probabilities).
    """

    evolution: Callable | None = None
    observation: Callable | None = None
    family: str = "gaussian"
    priors: Priors | None = None
    #: Latent state on the first trial.  Observation-only models can leave this
    #: at its default: with no evolution the state never changes, and an
    #: observation function that ignores ``x`` gives the same fit whatever it
    #: holds. Deterministic observation-only models broadcast this constant
    #: state for reporting and evaluate independent trials with vmap.
    initial_state: Sequence[float] = (0.0,)
    initial_state_covariance: object | None = None
    process_covariance: object | None = None
    observation_covariance: object | None = None
    process_noise_prior: GaussianPrior | None = None
    observation_noise_prior: GaussianPrior | GammaPrecisionPrior | None = None
    observation_dim: int | None = None
    state_names: Sequence[str] | None = None
    name: str | None = None
    _observation_only: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        """Validate the specification and normalise family, state and names."""
        if self.observation is None:
            raise ValueError("an observation function is required")
        if self.priors is None:
            raise ValueError("priors are required")
        if not isinstance(self.priors, Priors):
            raise TypeError("priors must be a Priors instance")
        if self.evolution is None:
            # Observation-only model: the latent state never changes, so the
            # evolution is the identity and there are no evolution parameters.
            if self.priors.evolution.dim:
                raise ValueError(
                    "evolution is None but the evolution prior declares "
                    f"{self.priors.evolution.dim} parameter(s); pass an evolution "
                    "function or drop the evolution prior"
                )
            object.__setattr__(self, "evolution", _identity_evolution)
        object.__setattr__(self, "_observation_only", self.evolution is _identity_evolution)
        family = str(self.family).lower()
        get_family(family)
        x0 = np.asarray(self.initial_state, dtype=float).reshape(-1)
        if x0.size == 0 or not np.all(np.isfinite(x0)):
            raise ValueError("initial_state must be a non-empty finite vector")
        if self.state_names is None:
            state_names = tuple(f"x[{i}]" for i in range(x0.size))
        else:
            state_names = tuple(str(x) for x in self.state_names)
            if len(state_names) != x0.size:
                raise ValueError("state_names must contain one name per latent-state dimension")
            if len(set(state_names)) != len(state_names):
                raise ValueError("state_names must be unique")

        qmode = _mode(self.process_covariance)
        rmode = _mode(self.observation_covariance)
        if family != "gaussian" and rmode != "none":
            raise ValueError("observation_covariance is only used for Gaussian outcomes")
        _validate_noise_priors(
            self.process_noise_prior,
            self.observation_noise_prior,
            process_estimated=qmode == "diagonal",
            observation_estimated=family == "gaussian" and rmode in {"none", "diagonal"},
        )
        if self.observation_dim is not None and int(self.observation_dim) < 1:
            raise ValueError("observation_dim must be >= 1")
        if rmode == "none" and family == "gaussian":
            warnings.warn(
                "Gaussian observation covariance was not specified. "
                "GBM will estimate a diagonal observation covariance R "
                "using its default observation-noise prior. "
                "To avoid automatic estimation, explicitly provide "
                "observation_covariance.",
                UserWarning,
                stacklevel=2,
            )

        object.__setattr__(self, "family", family)
        object.__setattr__(self, "initial_state", x0)
        object.__setattr__(self, "state_names", state_names)
        object.__setattr__(self, "observation_dim", None if self.observation_dim is None else int(self.observation_dim))
        object.__setattr__(self, "name", self.name or "StateModel")

    @property
    def n_state(self) -> int:
        """Number of latent-state dimensions, taken from ``initial_state``."""
        return int(self.initial_state.size)

    def __getstate__(self):
        """Serialize portable model state without process-local callable identities."""
        state = self.__dict__.copy()
        state.pop("execution_key", None)
        return state

    @property
    def n_theta(self) -> int:
        """Number of static evolution parameters; 0 for observation-only models."""
        return self.priors.evolution.dim

    @property
    def n_phi(self) -> int:
        """Number of static observation parameters."""
        return self.priors.observation.dim

    @property
    def process_covariance_mode(self) -> str:
        """How ``Q`` is supplied: ``none``, ``diagonal``, ``fixed`` or ``custom``."""
        return _mode(self.process_covariance)

    @property
    def observation_covariance_mode(self) -> str:
        """How ``R`` is supplied, resolving an omitted Gaussian ``R`` to ``diagonal``."""
        mode = _mode(self.observation_covariance)
        if mode == "none" and self.family == "gaussian":
            return "diagonal"
        return mode

    @property
    def n_observation_noise_params(self) -> int:
        """Number of estimated observation-noise SDs.

        Zero unless ``R`` is being estimated. Otherwise it is ``observation_dim``
        when the modeller gave one, else the dimension implied by a multivariate
        ``observation_noise_prior``, else a single shared SD.
        """
        if self.observation_covariance_mode != "diagonal":
            return 0
        if self.observation_dim is not None:
            return self.observation_dim
        if self.observation_noise_prior is not None and self.observation_noise_prior.dim > 1:
            return self.observation_noise_prior.dim
        return 1

    @cached_property
    def parameter_layout(self) -> ParameterLayout:
        """Resolved fitted vector ``[theta, phi, log_process_sd, log_observation_sd]``.

        Cached because it is derived purely from the priors and covariance
        modes, all of which are frozen at construction.
        """
        return build_parameter_layout(
            self.priors,
            process_noise_dim=self.n_state if self.process_covariance_mode == "diagonal" else 0,
            process_noise_prior=self.process_noise_prior,
            observation_noise_dim=self.n_observation_noise_params if self.observation_covariance_mode == "diagonal" else 0,
            observation_noise_prior=self.observation_noise_prior,
        )

    @property
    def n_parameters(self) -> int:
        """Length of the full fitted vector, including any noise parameters."""
        return self.parameter_layout.dim

    @cached_property
    def execution_key(self):
        """Execution structure, excluding names and numerical prior values.

        Cached functions retain their model, preventing callable id reuse.
        User callables and their captured settings must remain immutable.
        Subclasses conservatively keep an identity-specific cache entry.
        """
        if type(self) is not StateModel:
            return (type(self), id(self))
        return (
            type(self),
            id(self.evolution),
            id(self.observation),
            self.family,
            self._observation_only,
            _static_key(self.initial_state),
            _static_key(self.initial_state_covariance),
            _static_key(self.process_covariance),
            _static_key(self.observation_covariance),
            self.n_theta,
            self.n_phi,
            self.n_state,
            self.n_observation_noise_params,
        )

    def unpack_parameters(self, parameters):
        """Split a fitted vector into ``(theta, phi, log_process_sd, log_observation_sd)``."""
        return self.parameter_layout.unpack(parameters)

    def initial_covariance_matrix(self) -> np.ndarray:
        """Prior covariance of ``x_0`` as a matrix; zeros when the state is known."""
        if self.initial_state_covariance is None:
            return np.zeros((self.n_state, self.n_state), dtype=float)
        return covariance_matrix(self.initial_state_covariance, self.n_state, name="initial_state_covariance", allow_semidefinite=True)

    def initial_covariance_jax(self):
        """``initial_covariance_matrix`` as a JAX array for the filter."""
        return jnp.asarray(self.initial_covariance_matrix(), dtype=jnp.float64)

    def process_covariance_jax(self, theta, rho_q, u_t):
        """State-noise covariance ``Q_t`` for one trial.

        When ``Q`` is estimated it is rebuilt from the fitted log SDs, so it
        varies with the parameters; a callable ``process_covariance`` may also
        depend on ``theta`` and the trial input.
        """
        mode = self.process_covariance_mode
        if mode == "none":
            return jnp.zeros((self.n_state, self.n_state), dtype=jnp.float64)
        if mode == "diagonal":
            return jnp.diag(jnp.exp(2.0 * rho_q))
        value = self.process_covariance(theta, u_t) if mode == "custom" else self.process_covariance
        matrix = _expand_covariance_jax(value, self.n_state)
        if mode == "custom":
            matrix = jnp.where(covariance_valid(matrix, allow_semidefinite=True), matrix, jnp.nan)
        return matrix

    def observation_covariance_jax(self, phi, rho_r, u_t, dim: int):
        """Observation-noise covariance ``R_t`` for one trial (Gaussian only)."""
        mode = self.observation_covariance_mode
        if mode == "diagonal":
            return jnp.diag(jnp.exp(2.0 * rho_r))
        if mode == "none":
            raise ValueError("Gaussian observation covariance cannot be None")
        value = self.observation_covariance(phi, u_t) if mode == "custom" else self.observation_covariance
        matrix = _expand_covariance_jax(value, dim)
        if mode == "custom":
            matrix = jnp.where(covariance_valid(matrix, allow_semidefinite=False), matrix, jnp.nan)
        return matrix

    def covariance_error(self, parameters, subject_data):
        """Diagnose a failed covariance evaluation, only on the error path.

        Callables depend on static parameters and trial inputs, so locating the
        invalid matrix requires no second filter run. Trial indices are zero-based.
        """
        custom_q = self.process_covariance_mode == "custom"
        custom_r = self.family == "gaussian" and self.observation_covariance_mode == "custom"
        if not (custom_q or custom_r):
            return None
        theta, phi, _, _ = self.unpack_parameters(jnp.asarray(parameters))
        y = np.asarray(subject_data["y"])
        dim = y.shape[1] if y.ndim == 2 else 1
        for t in range(y.shape[0]):
            u_t = trial_input(subject_data.get("u"), t, y.shape[0])
            u_t = jax.tree_util.tree_map(jnp.asarray, u_t) if u_t is not None else None
            for name, enabled, function, params, size, psd in (
                ("process_covariance", custom_q, self.process_covariance, theta, self.n_state, True),
                ("observation_covariance", custom_r, self.observation_covariance, phi, dim, False),
            ):
                if enabled:
                    try:
                        covariance_matrix(function(params, u_t), size, name=name, allow_semidefinite=psd)
                    except (ValueError, TypeError) as exc:
                        return f"{name} at trial {t}: {exc}"
        return None

    def process_covariance_matrix(self, theta, u_t, rho_q=None) -> np.ndarray:
        """Host-side ``Q_t`` as a NumPy array, for reporting and diagnostics."""
        rho_q = jnp.zeros((0,)) if rho_q is None else jnp.asarray(rho_q)
        return np.asarray(self.process_covariance_jax(jnp.asarray(theta), rho_q, u_t), dtype=float)

    def observation_covariance_matrix(self, phi, u_t, dim: int, rho_r=None) -> np.ndarray:
        """Host-side ``R_t`` as a NumPy array, for reporting and diagnostics."""
        rho_r = jnp.zeros((0,)) if rho_r is None else jnp.asarray(rho_r)
        return np.asarray(self.observation_covariance_jax(jnp.asarray(phi), rho_r, u_t, dim), dtype=float)

    def has_state_uncertainty(self) -> bool:
        """Whether the latent state is stochastic and so needs filtering.
        -> Is there any uncertainty in the latent states that we need to account for when fitting the model?

        True when ``initial_state_covariance`` or ``process_covariance`` is
        non-zero. This decides whether the likelihood runs the filter or the
        cheaper deterministic recursion, independently of what
        ``Config.latent_uncertainty`` chooses to display.
        """
        if np.any(self.initial_covariance_matrix() != 0.0):
            return True
        mode = self.process_covariance_mode
        if mode == "none":
            return False
        if mode in {"diagonal", "custom"}:
            return True
        return bool(np.any(np.asarray(self.process_covariance, dtype=float) != 0.0))

    def deterministic_run_jax(self, parameters, prepared_data):
        """Run the model forward with a deterministic latent state.

        One ``jax.lax.scan`` over trials in the order
        ``x_t -> eta_t -> log p(y_t) -> evolution -> x_{t+1}``, returning the
        per-trial log-likelihood, states and predictions. Used whenever
        ``has_state_uncertainty()`` is false, which covers every model with no
        process or initial-state noise.
        """
        theta, phi, _, rho_r = self.unpack_parameters(parameters)
        family = get_family(self.family)
        y = prepared_data["y"]
        u = prepared_data["u"]

        def one_step(x, y_t, u_t):
            """Score one trial and advance the state."""
            eta = jnp.atleast_1d(self.observation(x, phi, u_t))
            R = None
            if self.family == "gaussian":
                R = self.observation_covariance_jax(phi, rho_r, u_t, eta.shape[0])
            ll = self.observation_log_prob_jax(y_t, eta, phi, rho_r, u_t, R)
            pred = family.mean(eta, R)
            x_next = jnp.asarray(self.evolution(x, theta, u_t, y_t), dtype=jnp.float64).reshape(x.shape)
            return x_next, (x, pred, ll)

        if u is None:

            def step(x, y_t):
                """scan body when the model takes no trial inputs."""
                return one_step(x, y_t, None)

            _, (states, predictions, loglik) = jax.lax.scan(step, jnp.asarray(self.initial_state), y)
        else:

            def step(x, inp):
                """scan body pairing each outcome with its trial input."""
                y_t, u_t = inp
                return one_step(x, y_t, u_t)

            _, (states, predictions, loglik) = jax.lax.scan(step, jnp.asarray(self.initial_state), (y, u))

        return {
            "loglik": loglik,
            "states": states,
            "state_covariance": jnp.zeros((y.shape[0], self.n_state, self.n_state), dtype=jnp.float64),
            "prediction": predictions,
        }

    def observation_log_prob_jax(self, y, eta, phi, rho_r, u_t, R=None):
        """Use elementwise Gaussian arithmetic when R is known to be diagonal."""
        family = get_family(self.family)

        if self.family == "gaussian":
            mode = self.observation_covariance_mode

            if mode == "diagonal":
                return family.diagonal_log_prob(y, eta, rho_r)

            if mode == "fixed":
                fixed = np.asarray(self.observation_covariance)

                if fixed.ndim <= 1:
                    variance = jnp.broadcast_to(jnp.asarray(fixed), eta.shape)
                elif np.all(fixed == np.diag(np.diag(fixed))):
                    variance = jnp.asarray(np.diag(fixed))
                else:
                    variance = None

                if variance is not None:
                    return family.diagonal_log_prob(y, eta, 0.5 * jnp.log(variance))

        return family.log_prob(y, eta, R)

    def observation_only_run_jax(self, parameters, prepared_data):
        """Independent trials with a known constant state: no sequential scan."""
        _, phi, _, rho_r = self.unpack_parameters(parameters)
        family = get_family(self.family)
        x = jnp.asarray(self.initial_state)
        y, u = prepared_data["y"], prepared_data["u"]

        def trial(y_t, u_t):
            """Score one independent trial and return its prediction."""
            eta = jnp.atleast_1d(self.observation(x, phi, u_t))
            R = self.observation_covariance_jax(phi, rho_r, u_t, eta.shape[0]) if self.family == "gaussian" else None
            return self.observation_log_prob_jax(y_t, eta, phi, rho_r, u_t, R), family.mean(eta, R)

        if u is None:
            loglik, predictions = jax.vmap(lambda y_t: trial(y_t, None))(y)
        else:
            loglik, predictions = jax.vmap(trial)(y, u)
        return {
            "loglik": loglik,
            "prediction": predictions,
            "states": jnp.broadcast_to(x, (y.shape[0], self.n_state)),
            "state_covariance": jnp.zeros((y.shape[0], self.n_state, self.n_state), dtype=jnp.float64),
        }

    def evaluate_jax(
        self,
        parameters,
        prepared_data,
        *,
        filter_max_iter: int | None = None,
        filter_tol: float | None = None,
        filter_damping: float | None = None,
        filter_jitter: float | None = None,
    ):
        """Evaluate the model in JAX, filtering only when the state is stochastic.

        This is the single entry point the likelihood, the optimiser and the
        Jacobian-based diagnostics all go through, which is why differentiating
        it propagates correctly through the latent trajectory. Filter settings
        left as ``None`` take the ``Config`` defaults.
        """
        default_iter, default_tol, default_damping, default_jitter = _DEFAULT_FILTER_SETTINGS
        filter_max_iter = default_iter if filter_max_iter is None else filter_max_iter
        filter_tol = default_tol if filter_tol is None else filter_tol
        filter_damping = default_damping if filter_damping is None else filter_damping
        filter_jitter = default_jitter if filter_jitter is None else filter_jitter
        if self.has_state_uncertainty():
            from .filtering import nonlinear_state_filter_jax

            return nonlinear_state_filter_jax(
                self, parameters, prepared_data, max_update_iter=filter_max_iter, update_tol=filter_tol, damping=filter_damping, jitter=filter_jitter
            )
        if self._observation_only:
            return self.observation_only_run_jax(parameters, prepared_data)
        return self.deterministic_run_jax(parameters, prepared_data)

    def evaluate(self, parameters, subject_data, *, config=None, prepared_data=None):
        """Host-side ``evaluate_jax``: NumPy arrays plus the filtering method used.

        Also squeezes the trailing axis off scalar Gaussian and Bernoulli
        predictions, so a single-output model reports ``(T,)`` rather than
        ``(T, 1)``.
        """
        prepared = prepare_subject_data(subject_data) if prepared_data is None else prepared_data
        out = compiled_evaluator(self, config)(jnp.asarray(parameters, dtype=jnp.float64), prepared)
        host = jax.tree_util.tree_map(lambda z: np.asarray(z), out)
        if not np.all(np.isfinite(host["loglik"])):
            error = self.covariance_error(parameters, prepared)
            if error is not None:
                raise ValueError(error)
        host["filtering_method"] = "generalized_gaussian_fisher" if self.has_state_uncertainty() else "deterministic"
        pred = host["prediction"]
        if self.family in {"gaussian", "bernoulli"} and pred.ndim == 2 and pred.shape[1] == 1:
            host["prediction"] = pred[:, 0]
        return host

    def __call__(self, parameters, subject_data):
        """Per-trial log-likelihood, so the model can be used as a plain function."""
        return self.evaluate(parameters, subject_data)["loglik"]
