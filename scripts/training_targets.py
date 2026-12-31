"""Training target and model type on the conference paper's split.

Summary
-------
The script writes results/05_training_targets.csv. Logistic models are trained on
death within 2, 5 or 10 years with censoring weights, and compared with a Cox
model.
"""
import pandas as pd
from lifelines import CoxPHFitter

from horizonleakage.auc import bootstrap_counts, hli, summarize
from horizonleakage.data import load_nhanes, save
from horizonleakage.models import FEATURES, logistic, split_half
from horizonleakage.survival import censoring_weights

df = load_nhanes()
train, test = split_half(len(df))
T, event, cycle = (df[c].to_numpy()[train] for c in ("T", "event", "cycle"))
outcome = df["T"].to_numpy()[test], df.event.to_numpy()[test], bootstrap_counts(len(test))


def logistic_score(X, years):
    died = (event == 1) & (T <= years)
    known = died | (T > years)
    weights = censoring_weights(T, event, cycle, years)[known]
    model = logistic().fit(X[train][known], died[known], logisticregression__sample_weight=weights)
    return model.decision_function(X[test])


def cox_score(X):
    z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
    table = pd.DataFrame(z[train]).assign(T=T, event=event)
    return z[test] @ CoxPHFitter().fit(table, "T", "event").params_.to_numpy()


rows = []
for name, features in FEATURES.items():
    X = df[features].to_numpy(float)
    scores = {f"logistic, {years}-year target": logistic_score(X, years) for years in (2, 5, 10)}
    scores["Cox"] = cox_score(X)
    index = {model: hli(s, *outcome) for model, s in scores.items()}
    base = index["logistic, 2-year target"]
    for model, values in index.items():
        rows.append({"score": name, "model": model, "measure": "HLI", **summarize(values)})
        if values is not base:
            rows.append({"score": name, "model": model, "measure": "change from 2-year logistic",
                         **summarize(values - base)})
    rows.append({"score": name, "model": "logistic, 2-year target", "measure": "HLI at 6 years",
                 **summarize(hli(scores["logistic, 2-year target"], *outcome, late=6))})
save("05_training_targets", rows)
