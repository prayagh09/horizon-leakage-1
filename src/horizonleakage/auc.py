"""Landmark AUC, the Horizon Leakage Index and bootstrap intervals.

Summary
-------
A landmark AUC compares people who die in a window after the landmark with
people followed beyond it. The index is the AUC at time 0 minus the AUC at a
late landmark.

Bootstrap counts have one row per resample and one column per person. The first
row is the sample itself, so every result is an array that starts with the
estimate and continues with its resampled values.
"""
import numpy as np


def bootstrap_counts(n, draws=2000, seed=2026):
    """How often each person appears in the sample and in each resample."""
    rng = np.random.default_rng(seed)
    resamples = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]
    return np.array([np.ones(n), *resamples], dtype=np.float32)


def window_groups(T, event, start, width=2):
    """Return the cases and controls for deaths in (start, start + width]."""
    return (event == 1) & (T > start) & (T <= start + width), T > start + width


def landmark_auc(score, T, event, start, counts, width=2, weights=1):
    """AUC of a baseline score among people alive at the landmark. Ties count one half."""
    cases, controls = window_groups(T, event, start, width)
    order = np.argsort(score, kind="stable")
    ties = np.flatnonzero(np.r_[True, np.diff(score[order]) != 0])
    w = (counts.astype(float) * weights)[:, order]
    case = np.add.reduceat(w * cases[order], ties, axis=1)
    control = np.add.reduceat(w * controls[order], ties, axis=1)
    below = np.cumsum(control, axis=1) - control / 2
    return (case * below).sum(axis=1) / (case.sum(axis=1) * control.sum(axis=1))


def hli(score, T, event, counts, late=8, **options):
    """Horizon Leakage Index: AUC at time 0 minus AUC at the late landmark."""
    return (landmark_auc(score, T, event, 0, counts, **options)
            - landmark_auc(score, T, event, late, counts, **options))


def summarize(values, digits=4):
    """Estimate, 95% percentile interval and two-sided bootstrap p-value."""
    estimate, resampled = values[0], values[1:]
    low, high = np.percentile(resampled, [2.5, 97.5])
    tail = min((resampled <= 0).mean(), (resampled >= 0).mean())
    p = min(1, max(2 * tail, 1 / len(values)))
    return {"est": round(estimate, digits), "lo": round(low, digits), "hi": round(high, digits),
            "p": round(p, 5)}
