import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from gbmtoolbox import (
    Config,
    GaussianPrior,
    Priors,
    StateModel,
    individual_fit,
    optimization,
    posterior_hessian_diagnostics,
    posterior_predictive,
    prior_preconditioned_information,
)


def test_deterministic_bernoulli_fit_uses_ad_hessian():
    def evolution(x, theta, u_t, y_t):
        return x

    def observation(x, phi, u_t):
        return phi[0]

    y = np.array([0, 1, 1, 1, 0, 1, 1, 0, 1, 1], dtype=int)
    model = StateModel(
        evolution=evolution,
        observation=observation,
        family="bernoulli",
        priors=Priors(GaussianPrior([0.0], [0.0], names=["dummy"]), GaussianPrior([0.0], [4.0], names=["logit"])),
        initial_state=[0.0],
    )
    fit = individual_fit([{"y": y, "u": None}], model, config=Config(num_init=1, verbose=False, hessian_method="autodiff"))
    assert fit.math.diagnostics[0].hess_method == "autodiff"
    assert fit.math.diagnostics[0].laplace_valid
    assert np.isfinite(fit.output.log_evidence[0])


@pytest.mark.parametrize("gradient_only", [False, True], ids=["nonfinite_value", "nonfinite_gradient"])
@pytest.mark.parametrize("valid_success", [False, True], ids=["finite_unconverged", "finite_converged"])
def test_invalid_penalty_endpoint_cannot_win_a_restart(monkeypatch, gradient_only, valid_success):
    def observation(x, phi, u):
        return jnp.sqrt(jnp.abs(phi[0])) if gradient_only else jnp.log1p(phi[0])

    model = StateModel(observation=observation, priors=Priors(observation=GaussianPrior([1.0], [1.0])), observation_covariance=1.0)
    endpoints = iter([(0.0 if gradient_only else -2.0, True), (1.0, valid_success)])

    def fake_minimize(fun, x0, *, callback, **kwargs):
        endpoint, success = next(endpoints)
        x = np.array([endpoint])
        value, gradient = fun(x)
        callback(x)
        return OptimizeResult(x=x, fun=value, jac=gradient, success=success, status=0 if success else 1, message="test endpoint", nit=1, nfev=1)

    monkeypatch.setattr(optimization, "minimize", fake_minimize)
    fit = individual_fit(np.ones(1), model, config=Config(num_init=2, verbose=False))
    diag = fit.math.diagnostics[0]
    invalid, valid = diag.starts
    np.testing.assert_array_equal(fit.output.parameters, [[1.0]])
    assert not invalid.success and not invalid.objective_valid
    assert invalid.optimizer_success
    assert np.isnan(invalid.gradient_norm)
    assert valid.success == valid_success
    assert valid.objective_valid
    assert diag.map_converged == valid_success
    assert diag.laplace_valid == valid_success
    assert diag.n_invalid_evaluations >= 1
    assert np.isfinite(fit.math.log_joint[0])
    if not valid_success:
        assert fit.math.covariance[0] is None
        assert np.isnan(fit.output.log_evidence[0])


def test_all_invalid_restart_endpoints_raise_a_clear_error(monkeypatch):
    model = StateModel(
        observation=lambda x, phi, u: jnp.sqrt(jnp.abs(phi[0])), priors=Priors(observation=GaussianPrior([1.0], [1.0])), observation_covariance=1.0
    )

    def fake_minimize(fun, x0, **kwargs):
        x = np.zeros(1)
        value, gradient = fun(x)
        return OptimizeResult(x=x, fun=value, jac=gradient, success=True, status=0, message="test penalty", nit=0, nfev=1)

    monkeypatch.setattr(optimization, "minimize", fake_minimize)
    with pytest.raises(RuntimeError, match="finite objective components and gradient"):
        individual_fit(np.ones(1), model, config=Config(num_init=2, verbose=False))


def test_restart_ranking_and_gradient_use_actual_objective(monkeypatch):
    model = StateModel(observation=lambda x, phi, u: phi[0], priors=Priors(observation=GaussianPrior([0.0], [1.0])), observation_covariance=1.0)
    endpoints = iter([(0.0, -1e10), (0.5, 1e10)])

    def fake_minimize(fun, x0, **kwargs):
        endpoint, reported_value = next(endpoints)
        # Deliberately stale SciPy summaries; GBM must evaluate the endpoint.
        return OptimizeResult(x=np.array([endpoint]), fun=reported_value, jac=np.zeros(1), success=True, status=0, message="test stale result", nit=0, nfev=0)

    monkeypatch.setattr(optimization, "minimize", fake_minimize)
    fit = individual_fit(np.ones(1), model, config=Config(num_init=2, verbose=False))
    np.testing.assert_array_equal(fit.output.parameters, [[0.5]])
    starts = fit.math.diagnostics[0].starts
    assert starts[0].log_joint < starts[1].log_joint
    assert starts[0].gradient_norm == pytest.approx(1.0)
    assert starts[1].gradient_norm == pytest.approx(0.0, abs=1e-12)


def test_nonfinite_hessian_retains_valid_map_and_predictions():
    model = StateModel(observation=lambda x, phi, u: jnp.abs(phi[0]) ** 1.5, priors=Priors(observation=GaussianPrior([0.0], [1.0])), observation_covariance=1.0)
    fit = individual_fit(np.array([-1.0]), model, config=Config(num_init=1, verbose=False))
    np.testing.assert_array_equal(fit.output.parameters, [[0.0]])
    np.testing.assert_array_equal(fit.output.prediction[0], [0.0])
    assert fit.math.diagnostics[0].map_converged
    assert not fit.math.diagnostics[0].hess_available
    assert "non-finite" in fit.math.diagnostics[0].laplace_failure_reason
    assert fit.math.hessian[0] is fit.math.covariance[0] is None
    assert np.isnan(fit.output.log_evidence[0])
    curvature = posterior_hessian_diagnostics(fit)
    assert not curvature.hessian_available and not curvature.laplace_valid
    assert curvature.eigenvalues is curvature.eigenvectors is None
    with pytest.raises(ValueError, match="valid Laplace"):
        posterior_predictive(fit, n_samples=1)
    with pytest.raises(ValueError, match="available.*Hessian"):
        prior_preconditioned_information(fit)
    assert "non-finite" in fit.summary()


def test_hessian_evaluation_exception_retains_optimizer_result(monkeypatch):
    original = optimization._compiled_objective_functions

    def compiled_with_unavailable_curvature(*args):
        compiled = dict(original(*args))

        def unavailable(*args):
            raise RuntimeError("test curvature unavailable")

        compiled["hessian"] = unavailable
        return compiled

    monkeypatch.setattr(optimization, "_compiled_objective_functions", compiled_with_unavailable_curvature)
    model = StateModel(observation=lambda x, phi, u: phi[0], priors=Priors(observation=GaussianPrior([0.0], [1.0])), observation_covariance=1.0)
    fit = individual_fit(np.ones(1), model, config=Config(num_init=1, verbose=False))
    np.testing.assert_allclose(fit.output.parameters, [[0.5]], atol=1e-12)
    assert fit.math.diagnostics[0].map_converged
    assert "test curvature unavailable" in fit.math.diagnostics[0].laplace_failure_reason
    assert fit.math.hessian[0] is fit.math.covariance[0] is None
    assert np.isnan(fit.output.log_evidence[0])
