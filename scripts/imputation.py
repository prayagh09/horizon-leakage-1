"""Multiple imputation compared with complete cases.

Summary
-------
The script writes results/03_imputation.csv. Ten imputed data sets are combined
with Rubin's rules. The complete-case rows use the same random split, so that
the split and the imputation are not confused.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as t_distribution
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from horizonleakage.auc import bootstrap_counts, hli, summarize
from horizonleakage.data import ACUTE, STABLE, load_nhanes, save
from horizonleakage.models import FEATURES, marker_scores, split_half, train_and_score

MODELS = {**FEATURES, "age": ["age"]}
df = load_nhanes(complete=False)
T, event, n = df["T"].to_numpy(), df.event.to_numpy(), len(df)
complete = df[STABLE + ACUTE].notna().all(axis=1).to_numpy()
died = (event == 1) & (T <= 2)
print(f"{n:,} people, {(~complete).sum():,} with a missing predictor; two-year mortality "
      f"{died[~complete].mean():.1%} in them and {died[complete].mean():.1%} in the others")


def impute(seed, use_outcome):
    """Fill in missing predictors once. CRP is imputed on the log scale."""
    X = df[STABLE + ACUTE].assign(crp=np.log(df.crp.clip(lower=0.01)))
    columns = [X, pd.get_dummies(df.cycle).to_numpy(float)[:, 1:]]
    if use_outcome:
        order, hazard = np.argsort(T), np.empty(n)
        hazard[order] = np.cumsum(event[order] / np.arange(n, 0, -1))
        columns += [event, hazard]
    imputer = IterativeImputer(sample_posterior=True, random_state=1000 + seed)
    filled = imputer.fit_transform(np.column_stack(columns))[:, :X.shape[1]]
    filled = pd.DataFrame(filled, columns=X.columns)
    return filled.assign(crp=np.exp(filled.crp))


def split_hli(X, features, train, test, counts):
    """Index on the test half."""
    s = train_and_score(X[features].to_numpy(float), T, event, train, test)
    return hli(s, T[test], event[test], counts)


def rubin(estimates, variances, size):
    """Combine imputations with the Barnard-Rubin degrees of freedom."""
    m, mean = len(estimates), np.mean(estimates)
    between = (1 + 1 / m) * np.var(estimates, ddof=1)
    total = np.mean(variances) + between
    share = between / total
    observed = (size + 1) / (size + 3) * size * (1 - share)
    dof = 1 / (share ** 2 / (m - 1) + 1 / observed)
    half = t_distribution.ppf(0.975, dof) * np.sqrt(total)
    p = 2 * t_distribution.sf(abs(mean) / np.sqrt(total), dof)
    return {"est": round(mean, 4), "lo": round(mean - half, 4), "hi": round(mean + half, 4),
            "p": round(p, 5)}


train, test = split_half(n)
half_counts, all_counts = bootstrap_counts(len(test), 1000), bootstrap_counts(n, 1000)
rows = []
for label, use_outcome in (("outcome in imputation model", True), ("outcome left out", False)):
    filled = Parallel(5)(delayed(impute)(seed, use_outcome) for seed in range(10))
    for name, features in MODELS.items():
        values = np.array([split_hli(X, features, train, test, half_counts) for X in filled])
        rows.append({"analysis": label, "score": name,
                     **rubin(values[:, 0], values[:, 1:].var(axis=1, ddof=1), len(test))})
    markers = [marker_scores(X) for X in filled]
    for name in markers[0]:
        values = np.array([hli(m[name], T, event, all_counts) for m in markers])
        rows.append({"analysis": label, "score": name,
                     **rubin(values[:, 0], values[:, 1:].var(axis=1, ddof=1), n)})
    if use_outcome:
        first_three = filled[:3]

a, b = train[complete[train]], test[complete[test]]
for name, features in MODELS.items():
    rows.append({"analysis": "complete cases, same split", "score": name,
                 **summarize(split_hli(df, features, a, b, bootstrap_counts(len(b), 1000)))})

pairs = []
for seed in range(20):
    train, test = split_half(n, seed)
    a, b = train[complete[train]], test[complete[test]]
    imputed = [split_hli(X, ACUTE, train, test, np.ones((1, len(test))))[0] for X in first_three]
    pairs.append((np.mean(imputed), split_hli(df, ACUTE, a, b, np.ones((1, len(b))))[0]))
imputed, observed = np.array(pairs).T
for label, v in {"imputed": imputed, "complete cases": observed,
                 "difference": imputed - observed}.items():
    rows.append({"analysis": f"20 splits, mean and range: {label}", "score": "acute",
                 "est": round(v.mean(), 4), "lo": round(v.min(), 4), "hi": round(v.max(), 4)})
save("03_imputation", rows)
