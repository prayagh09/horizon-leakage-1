"""Kaplan-Meier curves, censoring weights and concordance.

Summary
-------
Censoring weights are computed within each survey cycle. The concordance for
late entry uses the inverse-probability weights of Hartman et al. (2023).
"""
import numpy as np


def kaplan_meier(T, event, entry=None):
    """Return a survival function. Side "left" gives the value just before a time."""
    times, index = np.unique(T, return_inverse=True)
    entered = len(T) if entry is None else np.searchsorted(np.sort(entry), times, "right")
    at_risk = entered - np.searchsorted(np.sort(T), times)
    hazard = np.minimum(np.bincount(index, weights=event) / at_risk, 0.999999)
    share = np.r_[1.0, np.cumprod(1 - hazard)]
    return lambda t, side="right": share[np.searchsorted(times, t, side)]


def censoring_weights(T, event, cycle, end):
    """Weights for classifying each person as dead or alive at the end time."""
    weights = np.empty(len(T))
    for c in np.unique(cycle):
        m = cycle == c
        uncensored = kaplan_meier(T[m], event[m] == 0)
        died = (event[m] == 1) & (T[m] <= end)
        weights[m] = np.where(died, uncensored(T[m], "left"), uncensored(end))
    return 1 / np.maximum(weights, 1e-3)


def concordance(score, T, event, weights=None, entry=None, start=0, stop=12):
    """Share of usable pairs in which the person who died first had the higher score."""
    agree = pairs = 0
    for i in np.flatnonzero((event == 1) & (T > start) & (T < stop)):
        later = T > T[i]
        if entry is not None:
            later &= entry <= T[i]
        weight = 1 if weights is None else weights[i]
        wins = (score[i] > score[later]).sum() + (score[i] == score[later]).sum() / 2
        agree += weight * wins
        pairs += weight * later.sum()
    return agree / pairs


def late_entry_concordance(score, T, event, entry):
    """Concordance corrected for people who died before they could enter."""
    entry_share = 1 / np.maximum(kaplan_meier(T, event, entry)(entry), 1e-6)
    entry_share /= entry_share.sum()
    uncensored = kaplan_meier(T - entry, event == 0)
    observed = np.array([
        (entry_share * uncensored(np.maximum(t - entry, 0), "left"))[entry <= t].sum() for t in T])
    weights = np.where(observed > 1e-3, 1 / np.maximum(observed, 1e-3) ** 2, 0)
    return concordance(score, T, event, weights, entry, np.percentile(entry, 5), 11.76)
