import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gbmtoolbox.families import get_family


def test_bernoulli_score_and_fisher():
    fam = get_family("bernoulli")
    eta = jnp.array([0.3])
    p = 1 / (1 + np.exp(-0.3))
    np.testing.assert_allclose(fam.mean(eta), [p])
    np.testing.assert_allclose(fam.score(1, eta), [1 - p])
    np.testing.assert_allclose(fam.fisher(eta), [[p * (1 - p)]])


def test_categorical_score_sums_to_zero():
    fam = get_family("categorical")
    eta = jnp.array([0.2, -0.1, 0.4])
    score = np.asarray(fam.score(1, eta))
    assert abs(score.sum()) < 1e-12


@pytest.mark.parametrize("mean", [0, 0.0])
def test_gaussian_preserves_fractional_outcome_with_integer_or_float_mean(mean):
    fam = get_family("gaussian")
    y = 0.9
    covariance = jnp.eye(1)
    expected_log_prob = -0.5 * (np.log(2 * np.pi) + y**2)

    np.testing.assert_allclose(fam.log_prob(y, mean, covariance), expected_log_prob, rtol=1e-12)
    np.testing.assert_allclose(fam.diagonal_log_prob(y, mean, jnp.zeros(1)), expected_log_prob, rtol=1e-12)
    np.testing.assert_allclose(fam.score(y, mean, covariance), [y], rtol=1e-12)


@pytest.mark.parametrize("mean_dtype", [jnp.int32, jnp.float32, jnp.float64])
def test_gaussian_mixed_dtypes_match_multivariate_reference(mean_dtype):
    fam = get_family("gaussian")
    mean = jnp.array([0, 1], dtype=mean_dtype)
    y = jnp.array([0.9000000001, 1.1000000001], dtype=jnp.float64)
    covariance = jnp.array([[1.0, 0.2], [0.2, 2.0]])
    residual = np.asarray(y) - np.asarray(mean, dtype=float)
    expected_score = np.linalg.solve(covariance, residual)
    expected_log_prob = -0.5 * (2 * np.log(2 * np.pi) + np.linalg.slogdet(covariance)[1] + residual @ expected_score)
    log_sd = 0.5 * jnp.log(jnp.diag(covariance))
    expected_diagonal = -0.5 * np.sum(np.log(2 * np.pi * np.diag(covariance)) + residual**2 / np.diag(covariance))

    np.testing.assert_allclose(jax.jit(fam.log_prob)(y, mean, covariance), expected_log_prob, rtol=1e-12)
    np.testing.assert_allclose(jax.jit(fam.diagonal_log_prob)(y, mean, log_sd), expected_diagonal, rtol=1e-12)
    np.testing.assert_allclose(jax.jit(fam.score)(y, mean, covariance), expected_score, rtol=1e-12)
    gradient = jax.grad(lambda eta: fam.log_prob(y, eta, covariance))(mean.astype(jnp.float64))
    np.testing.assert_allclose(gradient, expected_score, rtol=1e-12)
