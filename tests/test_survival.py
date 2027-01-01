"""Tests for Kaplan-Meier curves, censoring weights and concordance."""
import numpy as np

from horizonleakage.survival import (
    censoring_weights, concordance, kaplan_meier, late_entry_concordance,
)

T = np.array([1.0, 2.0, 3.0, 4.0])


def test_kaplan_meier():
    survival = kaplan_meier(T, np.array([1, 1, 0, 1]))
    assert np.allclose(survival([0.5, 1, 2.5]), [1, 0.75, 0.5])
    assert np.isclose(survival(2, "left"), 0.75)


def test_late_entry_changes_who_is_at_risk():
    survival = kaplan_meier(T, np.array([1, 1, 0, 1]), entry=np.array([0, 0, 2.5, 2.5]))
    assert np.isclose(survival(1), 0.5)


def test_censoring_weights():
    weights = censoring_weights(T, np.array([1, 0, 1, 0]), np.zeros(4), 3.5)
    assert np.allclose(weights, [1, 1.5, 1.5, 1.5])


def test_concordance_of_perfect_reversed_and_constant_scores():
    event = np.ones(4)
    assert concordance(-T, T, event) == 1
    assert concordance(T, T, event) == 0
    assert concordance(np.zeros(4), T, event) == 0.5


def test_correction_does_nothing_without_late_entry():
    rng = np.random.default_rng(4)
    score = rng.normal(size=1000)
    time = rng.exponential(20 * np.exp(-score))
    T, event = np.minimum(time, 12), time <= 12
    corrected = late_entry_concordance(score, T, event, np.zeros(1000))
    assert np.isclose(corrected, concordance(score, T, event, stop=11.76))
