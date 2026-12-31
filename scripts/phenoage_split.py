"""Where the index of the published PhenoAge score comes from.

Summary
-------
The script writes results/13_phenoage.csv. PhenoAge is a sum of ten terms with fixed
coefficients. Its AUC is shared between terms by the Shapley method, which averages
over every order in which the terms could be added.
"""
from itertools import combinations
from math import comb

import numpy as np

from horizonleakage.auc import bootstrap_counts, landmark_auc, summarize
from horizonleakage.data import load_nhanes, save

COEFFICIENTS = {
    "age": 0.0804, "albumin": -0.0336, "crp": 0.0954, "rdw": 0.3306, "wbc": 0.0554,
    "creatinine": 0.0095, "glucose": 0.1953, "lymphocytes": -0.0120, "mcv": 0.0268, "alp": 0.00188,
}
GROUPS = {"age": ["age"], "acute markers": ["albumin", "crp", "rdw", "wbc"],
          "other markers": ["creatinine", "glucose", "lymphocytes", "mcv", "alp"]}

df = load_nhanes(complete=False).dropna(subset=[*COEFFICIENTS.keys() - {"glucose"}, "glucose_mgdl"])
T, event, counts = df["T"].to_numpy(), df.event.to_numpy(), bootstrap_counts(len(df))
print(f"{len(df):,} people, {event.sum():,} deaths")
units = df.assign(albumin=df.albumin * 10, creatinine=df.creatinine * 88.4017,
                  crp=np.log(df.crp.clip(lower=0.01)),
                  glucose=df.glucose.fillna(df.glucose_mgdl / 18.0182))
terms = {name: (c * units[name]).to_numpy() for name, c in COEFFICIENTS.items()}
groups = {name: sum(terms[term] for term in members) for name, members in GROUPS.items()}


def aucs(parts, draws=2000):
    """AUC at 0 and 8 years for a sum of terms. No terms means an AUC of one half."""
    if not parts:
        return np.full((2, draws + 1), 0.5)
    score = np.round(sum(parts), 9)
    return np.array([landmark_auc(score, T, event, t, counts[:draws + 1]) for t in (0, 8)])


def shapley(parts, draws=2000):
    """Share of the index for each part."""
    names, m = list(parts), len(parts)
    subsets = [s for size in range(m + 1) for s in combinations(names, size)]
    auc = {s: aucs([parts[name] for name in s], draws) for s in subsets}
    index = {s: start - late for s, (start, late) in auc.items()}
    return {name: sum((index[s] - index[tuple(x for x in s if x != name)])
                      / (m * comb(m - 1, len(s) - 1)) for s in subsets if name in s)
            for name in names}


whole, age = aucs(groups.values()), aucs([groups["age"]])
rest = aucs([groups["age"], groups["other markers"]])
edge = whole - age
results = {
    "HLI, whole score": whole[0] - whole[1],
    **{f"HLI share, {name}": values for name, values in shapley(groups).items()},
    "HLI, score without acute markers": rest[0] - rest[1],
    "AUC advantage over age at 0": edge[0],
    "AUC advantage over age at 8": edge[1],
    "change in advantage": edge[0] - edge[1],
    "share of advantage lost": 1 - edge[1] / edge[0],
    **{f"HLI term, {name}": values for name, values in shapley(terms, 200).items()},
}
save("13_phenoage", [{"quantity": name, **summarize(values)} for name, values in results.items()])
