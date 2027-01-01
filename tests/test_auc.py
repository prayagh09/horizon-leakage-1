"""Tests for the landmark AUC, the index and the bootstrap."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from horizonleakage.auc import bootstrap_counts, hli, landmark_auc, summarize, window_groups


@pytest.fixture
def cohort():
    rng = np.random.default_rng(0)
    score = rng.normal(size=2000).round(1)
    T = rng.exponential(8 * np.exp(-0.7 * score))
    return score, np.minimum(T, 12), (T <= 12).astype(int)


def test_window_groups():
    T, event = np.array([1, 2, 2, 3, 5]), np.array([1, 1, 0, 1, 0])
    cases, controls = window_groups(T, event, 1)
    assert cases.tolist() == [False, True, False, True, False]
    assert controls.tolist() == [False, False, False, False, True]


def test_auc_matches_scikit_learn(cohort):
    score, T, event = cohort
    cases, controls = window_groups(T, event, 3)
    known, weights = cases | controls, np.random.default_rng(1).uniform(size=len(T))
    auc = landmark_auc(score, T, event, 3, np.ones((1, len(T))), weights=weights)
    assert np.isclose(auc[0], roc_auc_score(cases[known], score[known],
                                            sample_weight=weights[known]))


def test_counts_equal_a_real_resample(cohort):
    score, T, event = cohort
    counts = bootstrap_counts(len(T), 3)
    for row, auc in zip(counts.astype(int), landmark_auc(score, T, event, 2, counts)):
        i = np.repeat(np.arange(len(T)), row)
        assert np.isclose(auc, landmark_auc(score[i], T[i], event[i], 2, np.ones((1, len(i))))[0])


def test_index_finds_an_expiring_score():
    rng = np.random.default_rng(2)
    noise, once = rng.normal(size=20000), np.ones((1, 20000))
    sick = rng.uniform(size=20000) < 0.05
    T = np.where(sick, rng.exponential(0.5, 20000), rng.exponential(20, 20000))
    assert hli(2 * sick + noise, T, once[0], once)[0] > 0.1
    assert abs(hli(noise, T, once[0], once)[0]) < 0.05


def test_summary_p_value():
    assert summarize(np.r_[1, 1:101])["p"] == round(1 / 101, 5)
    assert summarize(np.r_[0, -50:51])["p"] == 1
