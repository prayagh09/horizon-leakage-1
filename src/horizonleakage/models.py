"""Risk scores: logistic models and single blood markers.

Summary
-------
Each model predicts death within two years. Everyone was followed for longer
than that. Markers are used as measured, with the sign turned so that a higher
score means a higher risk.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ACUTE, STABLE

FEATURES = {"acute": ACUTE, "stable": STABLE, "full": STABLE + ACUTE}
MARKERS = {"albumin": -1, "crp": 1, "rdw": 1, "wbc": 1}


def logistic():
    """A logistic model with standardized predictors."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def split_half(n, seed=3):
    """Random training and test halves. Seed 3 is the conference paper's split."""
    order = np.random.default_rng(seed).permutation(n)
    return order[:n // 2], order[n // 2:]


def train_and_score(X, T, event, train, test):
    """Train on two-year death and score the test rows."""
    died = (event == 1) & (T <= 2)
    return logistic().fit(X[train], died[train]).decision_function(X[test])


def cross_fit(df, features):
    """Score every person with a model trained on the other nine folds."""
    fold = np.random.default_rng(3).permutation(len(df)) % 10
    died = (df.event == 1) & (df["T"] <= 2)
    return cross_val_predict(logistic(), df[features].to_numpy(float), died,
                             cv=PredefinedSplit(fold), method="decision_function")


def marker_scores(df):
    """The four blood markers, oriented toward higher risk."""
    return {name: sign * df[name].to_numpy() for name, sign in MARKERS.items()}


def all_scores(df):
    """Cross-fitted models and unfitted markers for the whole cohort."""
    return {**{name: cross_fit(df, f) for name, f in FEATURES.items()}, **marker_scores(df)}
