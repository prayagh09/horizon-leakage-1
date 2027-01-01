"""Index over 100 random training and test splits.

Summary
-------
The script writes results/04_splits.csv, with the median and range for each score,
and 04_acute_by_split.csv, with every split for the acute-marker model.
"""
import pandas as pd
from joblib import Parallel, delayed

from horizonleakage.auc import bootstrap_counts, hli, landmark_auc, summarize
from horizonleakage.data import load_nhanes, save
from horizonleakage.models import FEATURES, MARKERS, split_half, train_and_score

df = load_nhanes()
T, event = df["T"].to_numpy(), df.event.to_numpy()


def one_split(seed):
    train, test = split_half(len(df), seed)
    counts = bootstrap_counts(len(test), 400, seed)
    rows = []
    for name, features in {**FEATURES, **{marker: [marker] for marker in MARKERS}}.items():
        s = train_and_score(df[features].to_numpy(float), T, event, train, test)
        auc0, auc8 = (landmark_auc(s, T[test], event[test], t, counts[:1])[0] for t in (0, 8))
        rows.append({"split": seed, "score": name, "auc0": auc0, "auc8": auc8,
                     **summarize(hli(s, T[test], event[test], counts), digits=10)})
    return rows


table = pd.DataFrame(sum(Parallel(5)(delayed(one_split)(seed) for seed in range(100)), []))
summary = table.groupby("score", sort=False).agg(
    median=("est", "median"), min=("est", "min"), max=("est", "max"),
    intervals_above_0=("lo", lambda low: (low > 0).sum()))
save("04_splits", summary.round(4).reset_index())
save("04_acute_by_split", table[table.score == "acute"][["split", "est", "lo", "hi"]].round(4))

auc = table.pivot(index="split", columns="score", values=["auc0", "auc8"])
print("full model above stable at 0 years:", (auc.auc0.full > auc.auc0.stable).sum())
print("stable model above full at 8 years:", (auc.auc8.stable > auc.auc8.full).sum())
