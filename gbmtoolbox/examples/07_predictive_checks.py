"""Tutorial 07 — prior and posterior predictive replay with fixed rewards.

Rewards were generated conditional on the participant's actual choices. These
replications reuse that reward sequence, so choice-rate comparisons describe
replay under fixed inputs. They do not simulate a freely interacting learner
whose rewards would depend on its replicated choices.
"""

import numpy as np

from gbmtoolbox import Config, individual_fit, posterior_predictive, prior_predictive
from gbmtoolbox.examples.tutorial_models import binary_learning_model, simulate_binary_subject

rng = np.random.default_rng(42)
data = [simulate_binary_subject(rng, n_trials=60)]
model = binary_learning_model()
prior = prior_predictive(model, data[0], n_samples=100, random_state=42)
fit = individual_fit(data, model, config=Config(num_init=4, random_state=42, verbose=False))
posterior = posterior_predictive(fit, subject=0, n_samples=100, random_state=42)
obs_rate = np.mean(data[0]["y"])
print("Predictive replay: the observed reward sequence is held fixed.")
print(f"observed choice-1 proportion: {obs_rate:.3f}")
print(f"prior predictive replay mean: {np.mean([np.mean(d['y']) for d in prior.replicated_data]):.3f}")
print(f"posterior predictive replay mean: {np.mean([np.mean(d['y']) for d in posterior.replicated_data]):.3f}")
