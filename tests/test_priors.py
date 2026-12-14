import numpy as np
import pytest

from gbmtoolbox import Config, GaussianPrior, Priors, StateModel, individual_fit
from gbmtoolbox.priors import covariance_matrix


def test_scalar_vector_matrix_covariance():
    p1 = GaussianPrior([0, 0], 2.0)
    np.testing.assert_allclose(p1.covariance, 2 * np.eye(2))
    p2 = GaussianPrior([0, 0], [1, 2])
    np.testing.assert_allclose(p2.covariance, np.diag([1, 2]))
    p3 = GaussianPrior([0, 0], [[1, 0.2], [0.2, 2]])
    assert p3.covariance.shape == (2, 2)


def test_zero_variance_fixes_parameter():
    p = GaussianPrior([1, 2], [0, 3])
    assert p.fixed_mask.tolist() == [True, False]


def test_fixed_parameter_cannot_have_cross_covariance():
    with pytest.raises(ValueError, match="zero cross-covariance"):
        GaussianPrior([0, 0], [[0, 0.1], [0.1, 1]])


def test_names_must_match_and_be_unique():
    with pytest.raises(ValueError):
        GaussianPrior([0, 0], [1, 1], names=["a"])
    with pytest.raises(ValueError):
        GaussianPrior([0, 0], [1, 1], names=["a", "a"])


def test_priors_concatenate_blocks():
    p = Priors(GaussianPrior([1], [2], names=["theta"]), GaussianPrior([3, 4], [5, 6], names=["phi1", "phi2"]))
    np.testing.assert_allclose(p.mean, [1, 3, 4])
    assert p.names == ("theta", "phi1", "phi2")


def test_only_exact_zero_variance_declares_fixed_parameters():
    prior = GaussianPrior([0, 0], [0, 1e-15])
    assert prior.fixed_mask.tolist() == [True, False]
    model = StateModel(observation=lambda x, phi, u: phi[0] + phi[1], priors=Priors(observation=prior), observation_covariance=1.0)
    assert model.parameter_layout.fixed_mask.tolist() == [True, False]


def test_fixed_cross_covariance_must_be_exactly_zero():
    with pytest.raises(ValueError, match="zero cross-covariance"):
        GaussianPrior([0, 0], [[0, 1e-25], [1e-25, 1]])


@pytest.mark.parametrize("variance", [-1e-15, -1.0])
def test_negative_marginal_variance_is_rejected(variance):
    with pytest.raises(ValueError, match="non-negative"):
        GaussianPrior([0, 0], [1, variance])


@pytest.mark.parametrize("scale", [1e-24, 1.0, 1e24])
def test_covariance_checks_are_relative_to_scale(scale):
    pd = scale * np.array([[2.0, 0.2], [0.2, 1.0]])
    np.testing.assert_array_equal(covariance_matrix(pd, 2, name="R", allow_semidefinite=False), pd)
    singular = scale * np.ones((2, 2))
    np.testing.assert_array_equal(covariance_matrix(singular, 2, name="Q"), singular)
    with pytest.raises(ValueError, match="positive definite"):
        covariance_matrix(singular, 2, name="R", allow_semidefinite=False)
    with pytest.raises(ValueError, match="positive semidefinite"):
        covariance_matrix(scale * np.array([[1.0, 2.0], [2.0, 1.0]]), 2, name="Q")
    with pytest.raises(ValueError, match="symmetric"):
        covariance_matrix(scale * np.array([[1.0, 0.0], [0.1, 1.0]]), 2, name="Q")


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_rescaled_gaussian_fits_match_analytic_reference(scale):
    outcomes = np.array([0.2, -0.1, 0.4])
    model = StateModel(observation=lambda x, phi, u: phi[0], priors=Priors(observation=GaussianPrior([0], [scale**2])), observation_covariance=0.25 * scale**2)
    fit = individual_fit(scale * outcomes, model, config=Config(num_init=1, parameter_scaling=True, verbose=False))
    np.testing.assert_allclose(fit.output.parameters / scale, [[outcomes.sum() / 3.25]], rtol=1e-10)
    np.testing.assert_allclose(fit.math.covariance[0] / scale**2, [[1 / 13]], rtol=1e-10)
    marginal_cov = 0.25 * np.eye(3) + np.ones((3, 3))
    reference = -0.5 * (3 * np.log(2 * np.pi) + np.linalg.slogdet(marginal_cov)[1] + outcomes @ np.linalg.solve(marginal_cov, outcomes))
    np.testing.assert_allclose(fit.output.log_evidence + 3 * np.log(scale), [reference], rtol=1e-10)
