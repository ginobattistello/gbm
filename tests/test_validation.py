import jax.numpy as jnp
import numpy as np
import pytest

from gbmtoolbox import Config, GaussianPrior, Priors, StateModel, individual_fit
from gbmtoolbox.validation import validate_fit_spec


def test_rejects_nan_y(binary_model, binary_data):
    bad = [{"y": binary_data[0]["y"].astype(float).copy(), "u": binary_data[0]["u"]}]
    bad[0]["y"][2] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_fit_spec(bad, binary_model, Config())


def test_rejects_binary_codes(binary_model, binary_data):
    bad = [{"y": binary_data[0]["y"].copy(), "u": binary_data[0]["u"]}]
    bad[0]["y"][0] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_fit_spec(bad, binary_model, Config())


def test_rejects_mismatched_input_length(binary_model, binary_data):
    bad = [{"y": binary_data[0]["y"], "u": {"reward": np.zeros(5)}}]
    with pytest.raises(ValueError, match="expected 30"):
        validate_fit_spec(bad, binary_model, Config())


def test_filtered_uncertainty_rejected_for_deterministic_model(binary_model, binary_data):
    with pytest.raises(ValueError, match="requires initial-state uncertainty"):
        validate_fit_spec(binary_data, binary_model, Config(latent_uncertainty="filtered"))


def test_filtered_rejected_for_deterministic_jax_model():
    """Regression: a deterministic model yields an identically zero state
    covariance, which would otherwise be reported as genuine filtered
    uncertainty (sd=0 at every trial, labelled uncertainty_type='filtered')."""

    def evolution(x, theta, u_t, y_t):
        alpha = 1.0 / (1.0 + jnp.exp(-theta[0]))
        choice = y_t.astype(jnp.int32)
        return x.at[choice].add(alpha * (u_t["reward"] - x[choice]))

    def observation(x, phi, u_t):
        return jnp.exp(phi[0]) * (x[1] - x[0])

    model = StateModel(
        evolution=evolution,
        observation=observation,
        family="bernoulli",
        priors=Priors(GaussianPrior([0.0], [1.0], names=["alpha_raw"]), GaussianPrior([1.0], [1.0], names=["log_beta"])),
        initial_state=[0.5, 0.5],
        state_names=["Q0", "Q1"],
    )
    assert not model.has_state_uncertainty()
    rng = np.random.default_rng(0)
    data = [{"y": rng.integers(0, 2, 20), "u": {"reward": rng.integers(0, 2, 20).astype(float)}}]
    with pytest.raises(ValueError, match="requires initial-state uncertainty"):
        validate_fit_spec(data, model, Config(latent_uncertainty="filtered"))


def test_rejects_nondeterministic_evolution():
    """A host-side RNG inside evolution is traced once and silently frozen into
    the compiled graph, so it must be rejected before tracing."""

    def evolution(x, theta, u_t, y_t):
        alpha = 1.0 / (1.0 + jnp.exp(-theta[0]))
        choice = y_t.astype(jnp.int32)
        return x.at[choice].add(alpha * (u_t["reward"] - x[choice]) + np.random.randn())

    def observation(x, phi, u_t):
        return jnp.exp(phi[0]) * (x[1] - x[0])

    model = StateModel(
        evolution=evolution,
        observation=observation,
        family="bernoulli",
        priors=Priors(GaussianPrior([0.0], [1.0], names=["alpha_raw"]), GaussianPrior([1.0], [1.0], names=["log_beta"])),
        initial_state=[0.5, 0.5],
        state_names=["Q0", "Q1"],
    )
    rng = np.random.default_rng(0)
    data = [{"y": rng.integers(0, 2, 20), "u": {"reward": rng.integers(0, 2, 20).astype(float)}}]
    with pytest.raises(ValueError, match="evolution must be deterministic"):
        validate_fit_spec(data, model, Config())


def test_latent_sampling_settings_discarded_when_not_propagated():
    cfg = Config(latent_uncertainty="none", latent_samples=55, latent_interval=0.8)
    assert cfg.latent_samples is None
    assert cfg.latent_interval is None


@pytest.mark.parametrize("dim", [1, 2])
def test_estimated_noise_dimension_uses_resolved_layout(dim):
    """Both scalar and multivariate default-noise fits pass preflight."""
    model = StateModel(observation=lambda x, phi, u: jnp.zeros(dim), priors=Priors(observation=GaussianPrior.empty()), observation_dim=dim)
    y = np.zeros((3, dim))
    spec = validate_fit_spec([{"y": y}], model, Config(verbose=False))
    assert spec.n_parameters == dim


def test_estimated_noise_dimension_mismatch_has_actionable_error():
    model = StateModel(observation=lambda x, phi, u: jnp.zeros(2), priors=Priors(observation=GaussianPrior.empty()))
    with pytest.raises(ValueError, match="set observation_dim=2"):
        validate_fit_spec([{"y": np.zeros((3, 2))}], model, Config(verbose=False))


def _constant_outcome_model(family, dimension=1):
    """Fixed predictions isolate outcome validation from model fitting."""
    return StateModel(
        observation=lambda x, phi, u: jnp.zeros(2 if family == "categorical" else dimension),
        family=family,
        priors=Priors(observation=GaussianPrior.empty()),
        observation_covariance=1.0 if family == "gaussian" else None,
    )


@pytest.mark.parametrize("family", ["bernoulli", "categorical"])
@pytest.mark.parametrize("shape", [(2, 2), (2, 1), (2, 1, 1)])
@pytest.mark.parametrize("wrapped", [False, True], ids=["array", "subject_dict"])
def test_discrete_outcome_shape_is_checked_in_every_input_form(family, shape, wrapped):
    model = _constant_outcome_model(family)
    y = np.zeros(shape, dtype=int)
    data = [{"y": y}] if wrapped else y
    with pytest.raises(ValueError, match="one entry per trial"):
        individual_fit(data, model, config=Config(verbose=False))


@pytest.mark.parametrize("wrapped", [False, True], ids=["array", "subject_dict"])
def test_gaussian_trailing_outcome_dimensions_are_rejected(wrapped):
    y = np.zeros((2, 1, 1))
    data = [{"y": y}] if wrapped else y
    with pytest.raises(ValueError, match="outcomes must be"):
        individual_fit(data, _constant_outcome_model("gaussian"), config=Config(verbose=False))


@pytest.mark.parametrize("wrapped", [False, True], ids=["array", "subject_dict"])
def test_gaussian_empty_outcome_dimension_is_rejected(wrapped):
    y = np.zeros((2, 0))
    data = [{"y": y}] if wrapped else y
    with pytest.raises(ValueError, match="at least one outcome per trial"):
        individual_fit(data, _constant_outcome_model("gaussian"), config=Config(verbose=False))


@pytest.mark.parametrize("family", ["bernoulli", "categorical", "gaussian"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["array", "subject_dict"])
def test_complex_outcomes_are_rejected_before_casting(family, wrapped):
    # Even a complex array with zero imaginary parts is outside the contract.
    y = np.array([0, 1], dtype=complex)
    data = [{"y": y}] if wrapped else y
    with pytest.raises(TypeError, match="y must be real-valued"):
        individual_fit(data, _constant_outcome_model(family), config=Config(verbose=False))


@pytest.mark.parametrize("family,shape", [("bernoulli", (2,)), ("categorical", (2,)), ("gaussian", (2,)), ("gaussian", (2, 1)), ("gaussian", (2, 2))])
@pytest.mark.parametrize("wrapped", [False, True], ids=["array", "subject_dict"])
def test_supported_outcome_shapes_still_fit(family, shape, wrapped):
    y = np.zeros(shape)
    data = [{"y": y}] if wrapped else y
    dimension = shape[1] if len(shape) == 2 else 1
    fit = individual_fit(data, _constant_outcome_model(family, dimension), config=Config(verbose=False))
    expected = -np.prod(shape) * 0.5 * np.log(2 * np.pi) if family == "gaussian" else -shape[0] * np.log(2)
    np.testing.assert_allclose(fit.math.log_likelihood, [expected], rtol=1e-12)
    np.testing.assert_array_equal(fit.data[0]["y"], y)


def test_outcome_shape_error_identifies_the_subject():
    data = [{"y": np.zeros(2)}, {"y": np.zeros((2, 2))}]
    with pytest.raises(ValueError, match="subject 1:.*one entry per trial"):
        validate_fit_spec(data, _constant_outcome_model("bernoulli"), Config(verbose=False))
