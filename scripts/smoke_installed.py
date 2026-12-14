"""Import and fit from an installed wheel, outside the source checkout."""

from pathlib import Path

import jax
import numpy as np
import scipy

import gbmtoolbox
from gbmtoolbox import Config, GaussianPrior, Priors, StateModel, bms, individual_fit

checkout = Path(__file__).resolve().parents[1]
installed = Path(gbmtoolbox.__file__).resolve()
assert not installed.is_relative_to(checkout / "gbmtoolbox"), f"source checkout imported instead of installed wheel: {installed}"

model = StateModel(observation=lambda x, phi, u: phi[0], priors=Priors(observation=GaussianPrior([0.0], [1.0])), observation_covariance=1.0)
fit = individual_fit(np.array([1.0]), model, config=Config(num_init=1, verbose=False))
np.testing.assert_allclose(fit.output.parameters, [[0.5]], atol=1e-8)
np.testing.assert_allclose(fit.math.covariance[0], [[0.5]], atol=1e-10)
np.testing.assert_allclose(fit.output.log_evidence, [-0.5 * (np.log(4 * np.pi) + 0.5)], atol=1e-8)
assert fit.math.diagnostics[0].laplace_valid
comparison = bms(np.zeros((2, 2)), n_samples=1)
np.testing.assert_allclose(comparison.model_frequency, [0.5, 0.5], atol=1e-12)
np.testing.assert_allclose(comparison.frequency_variance, [0.125, 0.125], atol=1e-12)
print(f"PASS installed wheel: {installed}")
print(f"GBM {gbmtoolbox.__version__}; JAX {jax.__version__}; NumPy {np.__version__}; SciPy {scipy.__version__}; backend {jax.default_backend()}")
