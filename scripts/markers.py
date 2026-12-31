"""Each blood marker in NHANES 2005-2010 and NHANES III.

Summary
-------
The script writes results/06_markers.csv. Markers are used as measured, with no
model. The share is the part of the above-chance AUC lost by 8 years.
"""
from horizonleakage.auc import bootstrap_counts, landmark_auc, summarize
from horizonleakage.data import load_nhanes, load_nhanes3, save
from horizonleakage.models import MARKERS

rows = []
for survey, df in {"NHANES 2005-2010": load_nhanes(), "NHANES III": load_nhanes3()}.items():
    for marker, sign in MARKERS.items():
        d = df.dropna(subset=[marker])
        counts = bootstrap_counts(len(d))
        start, late = (landmark_auc(sign * d[marker].to_numpy(), d["T"].to_numpy(),
                                    d.event.to_numpy(), t, counts) for t in (0, 8))
        results = {"AUC at 0": start, "AUC at 8": late, "HLI": start - late,
                   "share lost": (start - late) / (start - 0.5)}
        for measure, values in results.items():
            row = {"survey": survey, "marker": marker, "n": len(d), "measure": measure,
                   **summarize(values)}
            if measure == "HLI":
                row["p_bonferroni"] = round(min(1, 4 * row["p"]), 5)
            rows.append(row)
save("06_markers", rows)
