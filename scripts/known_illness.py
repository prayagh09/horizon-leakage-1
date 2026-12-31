"""Index in people with and without known illness at baseline.

Summary
-------
The script writes results/07_known_illness.csv. Known illness means a diagnosis, a
hospital stay in the past year, or fair or poor health.
"""
from horizonleakage.auc import bootstrap_counts, hli, summarize, window_groups
from horizonleakage.data import known_illness, load_nhanes, save
from horizonleakage.models import all_scores

df = load_nhanes()
T, event, ill = df["T"].to_numpy(), df.event.to_numpy(), known_illness(df)
for start in (0, 8):
    cases, controls = window_groups(T, event, start)
    print(f"known illness: {ill[cases].mean():.0%} of deaths at {start} to {start + 2} years, "
          f"{ill[controls].mean():.0%} of survivors")

scores, rows = all_scores(df), []
for name in ("acute", "albumin", "crp", "rdw"):
    pair = []
    for seed, (group, m) in enumerate({"known": ill, "none known": ~ill}.items(), start=1):
        person = scores[name][m], T[m], event[m]
        early_deaths = window_groups(T[m], event[m], 0)[0].sum()
        rows.append({"score": name, "group": group, "n": m.sum(), "early_deaths": early_deaths,
                     **summarize(hli(*person, bootstrap_counts(m.sum())))})
        pair.append(hli(*person, bootstrap_counts(m.sum(), seed=seed)))
    rows.append({"score": name, "group": "difference", **summarize(pair[0] - pair[1])})
save("07_known_illness", rows)
