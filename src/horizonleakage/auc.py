"""Landmark AUC, the Horizon Leakage Index and bootstrap intervals.

Summary
-------
A landmark AUC compares people who die in a window after the landmark with
people followed beyond it. The index is the AUC at time 0 minus the AUC at a
late landmark. Bootstrap resamples are rows of counts, one count per person.
"""
import numpy as np

SEED = 2026


def window_groups(T, event, start, width=2.0):
    """Return the cases and controls for deaths in (start, start + width]."""
    return (event == 1) & (T > start) & (T <= start + width), T > start + width


def weighted_auc(score, cases, controls, counts=None, weights=None):
    """AUC with ties counted as one half, for the sample or for each row of counts."""
    order = np.flatnonzero(cases | controls)
    order = order[np.argsort(score[order], kind="stable")]
    ties = np.flatnonzero(np.r_[True, np.diff(score[order]) != 0])
    w = np.ones((1, len(order))) if counts is None else counts[:, order].astype(float)
    if weights is not None:
        w = w * weights[order]
    case = np.add.reduceat(w * cases[order], ties, axis=1)
    control = np.add.reduceat(w * controls[order], ties, axis=1)
    below = np.cumsum(control, axis=1) - control / 2
    auc = (case * below).sum(axis=1) / (case.sum(axis=1) * control.sum(axis=1))
    return auc[0] if counts is None else auc


def landmark_auc(score, T, event, start, width=2.0, counts=None, weights=None):
    """AUC of a baseline score among people still alive at the landmark."""
    return weighted_auc(score, *window_groups(T, event, start, width), counts, weights)


def hli(score, T, event, late=8, width=2.0, counts=None, weights=None):
    """Horizon Leakage Index: AUC at time 0 minus AUC at the late landmark."""
    return (landmark_auc(score, T, event, 0, width, counts, weights)
            - landmark_auc(score, T, event, late, width, counts, weights))


def bootstrap_counts(n, draws=2000, seed=SEED):
    """How often each person appears in each bootstrap resample."""
    rng = np.random.default_rng(seed)
    rows = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]
    return np.array(rows, dtype=np.float32)


def summarize(estimate, resampled):
    """Estimate with a 95% percentile interval and a two-sided bootstrap p-value."""
    low, high = np.percentile(resampled, [2.5, 97.5])
    tail = min((resampled <= 0).mean(), (resampled >= 0).mean())
    p = min(1, max(2 * tail, 1 / (len(resampled) + 1)))
    return {"est": round(float(estimate), 4), "lo": round(low, 4), "hi": round(high, 4),
            "p": round(p, 5)}


def hli_interval(score, T, event, counts, late=8):
    """The index with its bootstrap interval."""
    return summarize(hli(score, T, event, late), hli(score, T, event, late, counts=counts))
            
