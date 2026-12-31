"""Two other explanations for the drop: proportional hazards and marker ageing.

Summary
-------
The script writes three files in results/. 08_proportional_hazards.csv has the index
expected in 400 simulated cohorts with proportional hazards. 09_ageing.csv has the
reliability that the baseline value would need if ageing alone explained the drop.
10_interval_hazards.csv has hazard ratios by follow-up interval.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter
from scipy.stats import norm

from horizonleakage.auc import bootstrap_counts, hli, landmark_auc, summarize
from horizonleakage.data import CYCLES, load_nhanes, save
from horizonleakage.models import all_scores

df = load_nhanes()
T, event, cycle, n = df["T"].to_numpy(), df.event.to_numpy(), df.cycle.to_numpy(), len(df)
scores, counts = all_scores(df), bootstrap_counts(n)


def rank_normal(s):
    """Replace values by normal quantiles of their ranks."""
    return norm.ppf(pd.Series(s).rank().to_numpy() / (n + 1))


def fit_cox(X, T, event):
    """Fit with small steps, because full steps overshoot on raw CRP."""
    return CoxPHFitter().fit(X.assign(T=T, event=event), "T", "event",
                             fit_options={"step_size": 0.3})


def proportional(name, form, adjusted):
    """Index expected if the hazard ratio of the score never changed."""
    s = scores[name]
    X = pd.DataFrame({"z": (s - s.mean()) / s.std() if form == "linear" else rank_normal(s)})
    if adjusted:
        X[["age", "male"]] = df[["age", "male"]].astype(float)
    cox = fit_cox(X, T, event)
    risk = cox.predict_partial_hazard(X).to_numpy()
    hazard = cox.baseline_cumulative_hazard_["baseline cumulative hazard"]
    drops = []
    for seed in range(50000, 50400):
        rng = np.random.default_rng(seed)
        index = np.searchsorted(hazard, rng.exponential(size=n) / risk)
        death, censor = np.r_[hazard.index, np.inf][index], np.empty(n)
        for c in CYCLES:
            m = cycle == c
            censor[m] = rng.choice(T[m & (event == 0)], m.sum())
        drops.append(hli(s, np.minimum(death, censor), death <= censor, counts[:1])[0])
    observed = hli(s, T, event, counts[:1])[0]
    low, high = np.percentile(drops, [2.5, 97.5])
    p = (1 + np.sum(np.array(drops) >= observed)) / 401
    return {"score": name, "form": form, "adjusted": adjusted, "observed": round(observed, 4),
            "mean": round(np.mean(drops), 4), "lo": round(low, 4), "hi": round(high, 4),
            "p_one_sided": round(p, 4)}


save("08_proportional_hazards", Parallel(5)(
    delayed(proportional)(name, form, adjusted)
    for name in ("acute", "albumin", "crp", "rdw", "wbc")
    for form in ("linear", "rank-normal") for adjusted in (False, True)))

ageing, hazards = [], []
for name in ("acute", "albumin", "crp", "rdw"):
    s = scores[name]
    separation = {t: norm.ppf(landmark_auc(s, T, event, t, counts)) for t in range(0, 11, 2)}
    for year in range(2, 11, 2):
        reliability = separation[year] / separation[0]
        ageing.append({"score": name, "year": year, **summarize(reliability)})
    X = df[["age", "male"]].assign(z=rank_normal(s))
    for start, end in ((0, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 12)):
        m = T > start
        deaths = event[m] * (T[m] <= end)
        cox = fit_cox(X[m], np.minimum(T[m], end) - start, deaths)
        low, high = np.exp(cox.confidence_intervals_.loc["z"])
        hazards.append({"score": name, "from": start, "to": end, "deaths": deaths.sum(),
                        "hr": round(cox.hazard_ratios_["z"], 3), "lo": round(low, 3),
                        "hi": round(high, 3)})
save("09_ageing", ageing)
save("10_interval_hazards", hazards)
