"""Help for choosing the late landmark.

Summary
-------
The script writes results/11_landmark_choice.csv, with 95% bands that hold for all
late landmarks from 1 to 8 years at once, and 12_precision.csv, with the standard
error for smaller cohorts.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from horizonleakage.auc import bootstrap_counts, hli, summarize, window_groups
from horizonleakage.data import load_nhanes, save
from horizonleakage.models import all_scores

df = load_nhanes()
T, event, n = df["T"].to_numpy(), df.event.to_numpy(), len(df)
scores, counts = all_scores(df), bootstrap_counts(n)

rows = []
for name, s in scores.items():
    values = np.array([hli(s, T, event, counts, late) for late in range(1, 9)])
    estimate, resampled = values[:, 0], values[:, 1:]
    error = resampled.std(axis=1, ddof=1)
    largest = np.abs((resampled.T - estimate) / error).max(axis=1)
    half = np.percentile(largest, 95) * error
    for i in range(8):
        rows.append({"score": name, "measure": "simultaneous band", "late": i + 1,
                     "est": round(estimate[i], 4), "lo": round(estimate[i] - half[i], 4),
                     "hi": round(estimate[i] + half[i], 4)})
    rows.append({"score": name, "measure": "fall from 6 to 8 years",
                 **summarize(values[7] - values[5])})
save("11_landmark_choice", rows)


def smaller_cohort(share, repeat):
    """Standard error of the acute-marker index in a random part of the cohort."""
    keep = np.random.default_rng(9000 + repeat).choice(n, int(share * n), replace=False)
    values = hli(scores["acute"][keep], T[keep], event[keep],
                 bootstrap_counts(len(keep), 300, 77 + repeat))
    early, late = (window_groups(T[keep], event[keep], t)[0].sum() for t in (0, 8))
    return {"share": share, "early_deaths": early, "late_deaths": late,
            "se": values[1:].std(ddof=1)}


runs = Parallel(5)(delayed(smaller_cohort)(share, repeat)
                   for share in (0.1, 0.2, 0.35, 0.5, 0.75, 1) for repeat in range(20))
table = pd.DataFrame(runs).groupby("share", as_index=False).mean()
save("12_precision", table.assign(detectable_80_power=2.8 * table.se).round(4))
