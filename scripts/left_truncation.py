"""Left-truncation weights and the late landmark in simulated cohorts.

Summary
-------
The script writes results/14_left_truncation.csv, with the mean and standard deviation
over 100 cohorts. Some simulated people are already sick at baseline and die early,
so the true concordance is known for everyone and for those not already sick.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from horizonleakage.data import save
from horizonleakage.models import logistic
from horizonleakage.survival import concordance, late_entry_concordance

EFFECTS = np.random.default_rng(11).normal(size=7)


def standardize(z):
    return (z - z.mean()) / z.std()


def simulate(rng, n, sick_level):
    """Return markers, follow-up time, event and the already-sick flag."""
    illness, prognostic = rng.normal(size=(n, 3)), rng.normal(size=(n, 4))
    death = rng.exponential(1 / (0.040 * np.exp(standardize(prognostic @ EFFECTS[:4]))))
    chance = sick_level / (1 + np.exp(-2.5 * standardize(illness @ EFFECTS[4:])))
    sick = rng.uniform(size=n) < chance
    death = np.where(sick, np.minimum(death, rng.exponential(0.5, size=n)), death)
    return np.hstack([illness, prognostic]), np.minimum(death, 12), death <= 12, sick


def one_cohort(seed, sick_level):
    """Train on one cohort, then compare the estimators in another with late entry."""
    rng = np.random.default_rng(9000 + seed)
    X, T, event, _ = simulate(rng, 20000, sick_level)
    model = logistic().fit(X, event & (T <= 2))
    X, T, event, sick = simulate(rng, 6000, sick_level)
    score = model.decision_function(X)
    entry = rng.uniform(0, 6, len(T))
    entry[rng.uniform(size=len(T)) < 0.3] = 0
    seen, late = entry < T, T >= 4
    return {
        "sick share of early deaths": sick[event & (T <= 2)].mean(),
        "truth, everyone": concordance(score, T, event),
        "truth, not already sick": concordance(score[~sick], T[~sick], event[~sick]),
        "uncorrected": concordance(score[seen], T[seen], event[seen]),
        "left-truncation weights": late_entry_concordance(
            score[seen], T[seen], event[seen], entry[seen]),
        "late landmark": concordance(score[late], T[late], event[late]),
    }


rows = []
for sick_level in (0.0, 0.3, 0.7):
    runs = pd.DataFrame(Parallel(5)(delayed(one_cohort)(seed, sick_level) for seed in range(100)))
    rows += [{"sick_level": sick_level, "quantity": name, "mean": round(runs[name].mean(), 4),
              "sd": round(runs[name].std(), 4)} for name in runs]
save("14_left_truncation", rows)
