"""Risk scores: logistic models and single blood markers.

Summary
-------
Each model predicts death within two years. Markers are used as measured,
with the sign turned so that a higher score means a higher risk.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import ACUTE, STABLE

MODELS = {"acute": ACUTE, "stable": STABLE, "full": STABLE + ACUTE, "age": ["age"]}
MARKERS = {"albumin": -1, "crp": 1, "rdw": 1, "wbc": 1}


def split_half(n, seed=3):
    """Random training and test halves. Seed 3 is the conference paper's split."""
    order = np.random.default_rng(seed).permutation(n)
    return order[:n // 2], order[n // 2:]


def fit_score(X_train, died, X_test, weights=None):
    """Fit a standardized logistic model and return its linear predictor."""
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(max_iter=2000)
    model.fit(scaler.transform(X_train), died, sample_weight=weights)
    return model.decision_function(scaler.transform(X_test))


def train_and_score(df, train, test, features, width=2.0):
    """Train on death within the window and score the test rows."""
    X = df[features].to_numpy(float)
    T, event = df["T"].to_numpy()[train], df["event"].to_numpy()[train]
    died = (event == 1) & (T <= width)
    known = died | (T > width)
    return fit_score(X[train][known], died[known].astype(int), X[test])


def cross_fit(df, features, folds=10, seed=3):
    """Score every person with a model trained on the other folds."""
    fold = np.random.default_rng(seed).permutation(len(df)) % folds
    score = np.empty(len(df))
    for k in range(folds):
        test = fold == k
        score[test] = train_and_score(df, ~test, test, features)
    return score


def marker_scores(df):
    """The four blood markers, oriented toward higher risk."""
    return {name: sign * df[name].to_numpy() for name, sign in MARKERS.items()}


def full_sample_scores(df):
    """Cross-fitted models and unfitted markers for the whole cohort."""
    models = {name: cross_fit(df, MODELS[name]) for name in ("acute", "stable", "full")}
    return {**models, **marker_scores(df)}
