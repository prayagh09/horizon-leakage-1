"""Censoring-weighted AUC and index for several windows and landmarks.

Summary
-------
The script writes results/02_censoring_grid.csv. A survey cycle is used only if
at least 10% of it is still uncensored at the end of the late window, and both
landmarks then use the same cycles.
"""
import numpy as np
from joblib import Parallel, delayed

from horizonleakage.auc import bootstrap_counts, landmark_auc, summarize, window_groups
from horizonleakage.data import CYCLES, load_nhanes, save
from horizonleakage.models import all_scores
from horizonleakage.survival import censoring_weights, kaplan_meier

df = load_nhanes()
T, event, cycle = (df[c].to_numpy() for c in ("T", "event", "cycle"))
scores, counts = all_scores(df), bootstrap_counts(len(df), 1000)
uncensored = {c: kaplan_meier(T[cycle == c], event[cycle == c] == 0) for c in CYCLES}


def cell(width, start):
    """Results for one window and one landmark."""
    used = [c for c in CYCLES if uncensored[c](start + width) >= 0.10]
    if not used:
        return []
    included = np.isin(cycle, used)

    def auc(s, t):
        weights = included * censoring_weights(T, event, cycle, t + width)
        return landmark_auc(s, T, event, t, counts, width, weights)

    cases = window_groups(T, event, start, width)[0] & included
    size = {"window": width, "landmark": start, "cycles": len(used), "cases": cases.sum()}
    rows = []
    for name, s in scores.items():
        late = auc(s, start)
        if width == 2:
            rows.append({**size, "score": name, "measure": "AUC", **summarize(late)})
        if start and name in ("acute", "stable", "albumin", "crp", "rdw"):
            rows.append({**size, "score": name, "measure": "HLI", **summarize(auc(s, 0) - late)})
    return rows


cells = Parallel(5)(delayed(cell)(width, start) for width in (1, 2, 3, 5) for start in range(11))
save("02_censoring_grid", sum(cells, []))
