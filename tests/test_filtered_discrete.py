import jax.numpy as jnp
import numpy as np
import pytest

from gbmtoolbox import Config, GaussianPrior, Priors, StateModel, individual_fit


def test_filtered_bernoulli_supports_ad_hessian():
    def evolution(x, theta, u_t, y_t):
        return x

    def observation(x, phi, u_t):
        return x[0] + phi[0]

    model = StateModel(
        evolution=evolution,
        observation=observation,
        family="bernoulli",
        priors=Priors(GaussianPrior([0.0], [0.0], names=["dummy"]), GaussianPrior([0.0], [1.0], names=["bias"])),
        initial_state=[0.0],
        initial_state_covariance=[1.0],
        process_covariance=[0.1],
    )
    y = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 1] * 2)
    fit = individual_fit([{"y": y, "u": None}], model, config=Config(num_init=1, maxiter=100, verbose=False, filter_max_iter=5))
    assert fit.math.diagnostics[0].laplace_valid
    assert np.isfinite(fit.output.log_evidence[0])


def test_filtered_categorical_supports_ad_hessian():
    def evolution(x, theta, u_t, y_t):
        return x

    def observation(x, phi, u_t):
        return jnp.array([x[0] + phi[0], 0.0, -x[0]])

    model = StateModel(
        evolution=evolution,
        observation=observation,
        family="categorical",
        priors=Priors(GaussianPrior([0.0], [0.0], names=["dummy"]), GaussianPrior([0.0], [1.0], names=["bias"])),
        initial_state=[0.0],
        initial_state_covariance=[1.0],
        process_covariance=[0.1],
    )
    y = np.array([0, 1, 2, 0, 0, 1, 2, 0, 1, 0] * 2)
    fit = individual_fit([{"y": y, "u": None}], model, config=Config(num_init=1, maxiter=100, verbose=False, filter_max_iter=5))
    assert fit.math.diagnostics[0].laplace_valid
    assert np.isfinite(fit.output.log_evidence[0])


@pytest.mark.parametrize("dimension", [1, 2])
@pytest.mark.parametrize("jitter", [0.0, 0.1])
def test_uninformative_observation_does_not_change_covariance_or_mass(dimension, jitter):
    model = StateModel(
        observation=lambda x, phi, u: 0.0,
        family="bernoulli",
        priors=Priors(observation=GaussianPrior.empty()),
        initial_state=np.zeros(dimension),
        initial_state_covariance=np.eye(dimension),
    )
    run = model.evaluate([], {"y": np.array([0, 1])}, config=Config(filter_jitter=jitter, verbose=False))
    np.testing.assert_allclose(run["state_covariance"], np.broadcast_to(np.eye(dimension), (2, dimension, dimension)), rtol=1e-12)
    np.testing.assert_allclose(run["loglik"], -np.log(2), rtol=1e-12)


def test_added_invisible_state_dimension_does_not_change_filter_score():
    runs = []
    for dimension in (1, 2):
        model = StateModel(
            observation=lambda x, phi, u: x[0],
            family="bernoulli",
            priors=Priors(observation=GaussianPrior.empty()),
            initial_state=np.zeros(dimension),
            initial_state_covariance=np.eye(dimension),
        )
        runs.append(model.evaluate([], {"y": np.array([0, 1, 1])}, config=Config(filter_jitter=0.1, filter_max_iter=40, verbose=False)))
    np.testing.assert_allclose(runs[0]["loglik"], runs[1]["loglik"], rtol=1e-12)
    np.testing.assert_allclose(runs[0]["states"][:, 0], runs[1]["states"][:, 0], rtol=1e-12)
    np.testing.assert_allclose(runs[1]["state_covariance"][:, 1, 1], 1, rtol=1e-12)


@pytest.mark.parametrize("family", ["bernoulli", "categorical"])
def test_fit_retains_inner_filter_failures_without_another_MAP_evaluation(monkeypatch, family):
    model = StateModel(
        observation=lambda x, phi, u: x[0] if family == "bernoulli" else jnp.array([x[0], 0.0]),
        family=family,
        priors=Priors(observation=GaussianPrior.empty()),
        initial_state_covariance=1.0,
    )
    calls = []
    evaluate = StateModel.evaluate

    def counted(self, *args, **kwargs):
        calls.append(self)
        return evaluate(self, *args, **kwargs)

    monkeypatch.setattr(StateModel, "evaluate", counted)
    fit = individual_fit(np.array([1, 0]), model, config=Config(filter_max_iter=1, verbose=False))
    inner = fit.math.filter_diagnostics[0]
    assert len(calls) == 1
    assert not inner.converged
    assert inner.unconverged_trials == (0, 1)
    assert inner.n_unconverged == 2
    np.testing.assert_array_equal(inner.update_converged, [False, False])
    np.testing.assert_array_equal(inner.update_iterations, [1, 1])
    assert fit.math.diagnostics[0].map_converged
    assert "WARNING: inner filter" in fit.summary()
