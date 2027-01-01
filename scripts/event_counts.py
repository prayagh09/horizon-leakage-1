"""Deaths and survivors behind the NHANES III and diagnosis results.

Summary
-------
The script writes results/15_event_counts.csv. Each row gives the index at a late
landmark, with the deaths and survivors compared at time 0 and at that landmark.
"""
from horizonleakage.auc import bootstrap_counts, hli, summarize, window_groups
from horizonleakage.data import ACUTE, DIAGNOSES, load_nhanes, load_nhanes3, save
from horizonleakage.models import MARKERS, cross_fit

rows = []


def add(group, name, score, df, late):
    T, event = df["T"].to_numpy(), df.event.to_numpy()
    early, later = (window_groups(T, event, t) for t in (0, late))
    rows.append({"group": group, "score": name, "late": late, "n": len(df),
                 "deaths_0": early[0].sum(), "survivors_0": early[1].sum(),
                 "deaths_late": later[0].sum(), "survivors_late": later[1].sum(),
                 **summarize(hli(score, T, event, bootstrap_counts(len(df)), late))})


nhanes3 = load_nhanes3()
for marker, sign in MARKERS.items():
    d = nhanes3.dropna(subset=[marker])
    for late in (6, 8):
        add("NHANES III", marker, sign * d[marker].to_numpy(), d, late)
crp = nhanes3.crp.dropna()
print(f"CRP at its lowest value, {crp.min()} mg/dL: {(crp == crp.min()).mean():.0%}")

df = load_nhanes()
acute, diagnosed = cross_fit(df, ACUTE), (df[DIAGNOSES] == 1).any(axis=1).to_numpy()
for group, m in {"diagnosis": diagnosed, "no diagnosis": ~diagnosed}.items():
    add(group, "acute", acute[m], df[m], 8)
save("15_event_counts", rows)
