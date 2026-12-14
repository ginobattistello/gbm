"""Hierarchical refitting: stopping rule, prior alignment and empty blocks."""

from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from gbmtoolbox import Config, GaussianPrior, HierarchicalFitConfig, Priors, StateModel, hierarchical_fit, individual_fit


def binary_model():
    return StateModel(observation=lambda x, p, u: p[0], family="bernoulli", priors=Priors(observation=GaussianPrior([0], [4])))


def test_hbi_covariance_changes_prevent_false_convergence_and_priors_align():
    data = [{"y": np.tile([0, 1], 5), "u": None} for _ in range(3)]
    model = binary_model()
    out = hierarchical_fit(data, [model], fit_config=Config(num_init=1, verbose=False), hbi_config=HierarchicalFitConfig(maxiter=3, tol=1e-6, verbose=False))
    assert out.n_iter == 3 and not out.converged
    assert out.convergence_history[0]["covariance_change"] > 3
    assert out.convergence_history[0]["mean_change"] < 1e-8
    np.testing.assert_array_equal(out.fits[0].input.prior_covariance, out.group_priors[0].covariance)
    np.testing.assert_array_equal(out.fits[0].input.prior_mean, out.group_priors[0].mean)


def test_hbi_empty_scientific_parameter_blocks_are_supported():
    model = StateModel(observation=lambda x, p, u: 0.0, priors=Priors(observation=GaussianPrior.empty()))
    out = hierarchical_fit(
        [{"y": np.array([0.1, -0.2, 0.4]), "u": None}],
        [model],
        fit_config=Config(num_init=1, verbose=False),
        hbi_config=HierarchicalFitConfig(maxiter=2, verbose=False),
    )
    assert out.converged
    assert out.group_priors[0].dim == 0


@pytest.mark.parametrize("data", [np.array([0, 1, 0]), [], {"y": np.array([0, 1])}, [np.array([0, 1])]])
def test_hierarchical_fit_requires_a_nonempty_subject_sequence(data):
    with pytest.raises(ValueError, match="subject.*dict|dictionaries"):
        hierarchical_fit(data, [binary_model()], hbi_config=HierarchicalFitConfig(maxiter=1, verbose=False))


@pytest.mark.parametrize("bad_field", ["evidence", "parameters", "diagnostics", "covariance", "nonfinite_evidence"])
def test_hierarchical_fit_rejects_malformed_subject_results(monkeypatch, bad_field):
    data = [{"y": np.array([0, 1])}, {"y": np.array([1, 0])}]
    model = binary_model()
    fit = individual_fit(data, model, config=Config(num_init=1, verbose=False))
    if bad_field == "evidence":
        fit.output.log_evidence = fit.output.log_evidence[:1]
    elif bad_field == "parameters":
        fit.output.parameters = fit.output.parameters[:1]
    elif bad_field == "nonfinite_evidence":
        fit.output.log_evidence = np.full(2, np.nan)
    else:
        fit.math = replace(fit.math, **{bad_field: getattr(fit.math, bad_field)[:1]})
    monkeypatch.setattr(import_module("gbmtoolbox.hierarchical_fit"), "individual_fit", lambda *args, **kwargs: fit)
    with pytest.raises(RuntimeError, match="subject count|finite evidence"):
        hierarchical_fit(data, [model], hbi_config=HierarchicalFitConfig(maxiter=1, verbose=False))
