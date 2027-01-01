"""Horizon Leakage Index of each score, with sensitivity analyses.

Summary
-------
The script writes results/01_main.csv. Late landmarks are in years.
"""
import numpy as np

from horizonleakage.auc import bootstrap_counts, hli, landmark_auc, summarize
from horizonleakage.data import ACUTE, CYCLES, load_nhanes, save
from horizonleakage.models import all_scores, split_half, train_and_score


def survey_counts(strata, units, draws=1000):
    """Rao-Wu bootstrap: draw all but one sampling unit per stratum and rescale."""
    rng = np.random.default_rng(2026)
    counts = np.ones((draws + 1, len(strata)), np.float32)
    for stratum in np.unique(strata):
        names = np.unique(units[strata == stratum])
        n = len(names)
        drawn = rng.integers(0, n, (draws, n - 1))
        for j, name in enumerate(names):
            members = (strata == stratum) & (units == name)
            counts[1:, members] = ((drawn == j).sum(axis=1) * n / (n - 1))[:, None]
    return counts


df = load_nhanes()
T, event, cycle, weight = (df[c].to_numpy() for c in ("T", "event", "cycle", "weight"))
print(f"{len(df):,} people, {event.sum():,} deaths")
counts, survey = bootstrap_counts(len(df)), survey_counts(df.stratum.to_numpy(), df.psu.to_numpy())
early = cycle != "2009_2010"
rows = []


def add(analysis, score, late, values):
    rows.append({"analysis": analysis, "score": score, "late": late, **summarize(values)})


for name, s in all_scores(df).items():
    # The full model and the 10-year landmark use the first 1,000 resamples.
    draws = 1001 if name == "full" else 2001
    for start in (0, 6, 8):
        add("landmark AUC", name, start, landmark_auc(s, T, event, start, counts))
    add("full sample", name, 6, hli(s, T, event, counts[:draws], 6))
    add("full sample", name, 8, hli(s, T, event, counts[:draws]))
    add("full sample", name, 10, hli(s, T, event, counts[:1001], 10))
    add("without 2009-2010", name, 8,
        hli(s[early], T[early], event[early], bootstrap_counts(early.sum(), 1000)))
    add("survey design", name, 8, hli(s, T, event, survey, weights=weight))
    if name in ("acute", "albumin", "crp", "rdw"):
        for c in CYCLES:
            m = cycle == c
            add(c, name, 6, hli(s[m], T[m], event[m], bootstrap_counts(m.sum(), 1000), 6))

train, test = split_half(len(df))
s = train_and_score(df[ACUTE].to_numpy(), T, event, train, test)
m = early[test]
add("conference split without 2009-2010", "acute", 8,
    hli(s[m], T[test][m], event[test][m], bootstrap_counts(m.sum(), 1000)))
save("01_main", rows)
