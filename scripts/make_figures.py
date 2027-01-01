"""Draw the five figures of the article.

Summary
-------
The script reads results/ and writes PDF files to figures/. Filled markers in
figures 2 and 5 have intervals that exclude zero.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from horizonleakage.data import ROOT, load

COLOR = {"acute": "#D55E00", "stable": "#0072B2", "full": "#000000", "albumin": "#CC79A7",
         "crp": "#009E73", "rdw": "#E69F00"}
SHAPE = {"acute": "o", "stable": "s", "full": "^", "albumin": "D", "crp": "v", "rdw": "P"}
NAME = {"acute": "Acute markers", "stable": "Stable factors", "full": "All predictors",
        "albumin": "Albumin", "crp": "C-reactive protein", "rdw": "RDW"}
# Repeat measurements about 4 to 5 years apart in UK Biobank: Allen 2021 and Rutter 2023.
REPEATED = {"albumin": 0.48, "crp": 0.29, "rdw": 0.52}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7, "pdf.fonttype": 42,
})


def pick(table, **values):
    """Rows of a table with the given values."""
    for column, value in values.items():
        table = table[table[column] == value]
    return table


def points(ax, x, rows, score="full", across=False, **style):
    """Plot estimates with 95% intervals."""
    style = {"color": COLOR[score], "marker": SHAPE[score], "ms": 4, "elinewidth": 0.9, **style}
    bars = [rows.est - rows.lo, rows.hi - rows.est]
    x = np.broadcast_to(x, len(rows))
    if across:
        ax.errorbar(rows.est, x, xerr=bars, **style)
    else:
        ax.errorbar(x, rows.est, yerr=bars, **style)


def finish(fig, name, axes=()):
    """Add panel letters and save."""
    for ax, letter in zip(axes, "abc"):
        ax.text(-0.18, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", name + ".pdf"), bbox_inches="tight")


full, grid, imputed, splits, targets, markers, illness, null, ageing, phenoage, truncation = map(
    load, ("01_main", "02_censoring_grid", "03_imputation", "04_acute_by_split",
           "05_training_targets", "06_markers", "07_known_illness", "08_proportional_hazards",
           "09_ageing", "13_phenoage", "14_left_truncation"))

# Figure 1. Landmark AUC by horizon, and the index by window and late landmark.
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw={"wspace": 0.42})
for ax, scores in zip(axes, (("full", "stable", "acute"), ("rdw", "albumin", "crp"))):
    for i, s in enumerate(scores):
        rows = pick(grid, measure="AUC", score=s)
        points(ax, rows.landmark + (i - 1) * 0.13, rows, s, ms=3.2, label=NAME[s])
    ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
    ax.set(xlabel="Landmark (years)", ylabel="Landmark AUC (2-year window)", ylim=(0.45, 1))
lines = {1: (":", "o", "0.6"), 2: ("-", "s", COLOR["acute"]), 3: ("--", "^", "0.3"),
         5: ("-.", "D", "0.45")}
for i, (window, (line, shape, color)) in enumerate(lines.items()):
    rows = pick(grid, measure="HLI", score="acute", window=window).query("landmark >= 2")
    points(axes[2], rows.landmark + (i - 1.5) * 0.13, rows, color=color, marker=shape, ls=line,
           ms=3, label=f"{window}-year window")
axes[2].axhline(0, color="0.6", lw=0.7, ls=":")
axes[2].set(xlabel="Late landmark (years)", ylabel="HLI, acute markers", ylim=(-0.05, 0.45))
for ax in axes:
    ax.set_xticks(range(0, 11, 2))
    ax.legend(loc="upper right")
finish(fig, "fig1_curves", axes)

# Figure 2. The index at 8 years under every sensitivity analysis.
original = pick(targets, measure="HLI")
analyses = {
    "Full sample (models cross-fitted)": pick(full, analysis="full sample", late=8),
    "Late landmark 6 y (no censoring)": pick(full, analysis="full sample", late=6),
    "Censoring-weighted, by cycle": pick(grid, measure="HLI", window=2, landmark=8),
    "2009-2010 cycle removed": pick(full, analysis="without 2009-2010"),
    "Survey weights and PSU bootstrap": pick(full, analysis="survey design"),
    "Multiple imputation (n = 10,812)": pick(imputed, analysis="outcome in imputation model"),
    "Original split, logistic": pick(original, model="logistic, 2-year target"),
    "Original split, Cox": pick(original, model="Cox"),
    "Original split, 5-year target": pick(original, model="logistic, 5-year target"),
    "Original split, 10-year target": pick(original, model="logistic, 10-year target"),
    "NHANES III (1988-1994)": pick(markers, survey="NHANES III", measure="HLI").rename(
        columns={"marker": "score"}),
}
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, s in zip(axes, ("acute", "albumin", "crp")):
    for y, table in enumerate(analyses.values()):
        rows = pick(table, score=s)
        points(ax, y, rows, s, across=True, mfc=COLOR[s] if (rows.lo > 0).all() else "white")
    ax.axvline(0, color="0.5", lw=0.7, ls=":")
    ax.set(xlim=(-0.05, 0.25), xlabel="HLI (AUC units)")
    ax.set_title(NAME[s], fontsize=8)
jitter = np.random.default_rng(1).uniform(-0.28, 0.28, len(splits))
axes[0].plot(splits.est, len(analyses) + jitter, ".", color=COLOR["acute"], ms=2.2, alpha=0.55)
axes[0].plot(splits.est.median(), len(analyses), "|", color=COLOR["acute"], ms=9, mew=1.6)
axes[0].set_yticks(range(len(analyses) + 1), [*analyses, "100 random splits"])
axes[0].invert_yaxis()
finish(fig, "fig2_robustness")

# Figure 3. Proportional hazards, marker ageing and known illness.
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw={"wspace": 0.42})
for i, s in enumerate(("acute", "albumin", "crp", "rdw")):
    limits = pick(null, score=s)
    axes[0].bar(i, limits.hi.max() - limits.lo.min(), 0.5, limits.lo.min(), color="0.85",
                label=None if i else "95% range if hazards\nwere proportional")
    points(axes[0], i, pick(full, analysis="full sample", late=8, score=s), s,
           label=None if i else "Observed (95% CI)")
    points(axes[2], i - 0.14, pick(illness, score=s, group="known"), s)
    points(axes[2], i + 0.14, pick(illness, score=s, group="none known"), s, mfc="white")
    if s in REPEATED:
        rows, shift = pick(ageing, score=s), (i - 2) * 0.22
        points(axes[1], rows.year + shift, rows, s, ms=3.4, label=NAME[s])
        axes[1].plot(4.5 + shift, REPEATED[s], "*", ms=9, color=COLOR[s], mec="k", mew=0.6,
                     zorder=5)
axes[1].plot([], [], "*", ms=8, color="w", mec="k", label="Measured, UK Biobank")
axes[2].plot([], [], "o", ms=4, color="k", label="Known illness at baseline")
axes[2].plot([], [], "o", ms=4, color="k", mfc="w", label="No known illness")
axes[1].set(xlabel="Years since blood draw", ylabel="Reliability needed", ylim=(-0.15, 1.9),
            xticks=(2, 4, 6, 8, 10), yticks=(0, 0.5, 1))
for ax, top in ((axes[0], 0.29), (axes[2], 0.33)):
    ax.axhline(0, color="0.5", lw=0.7, ls=":")
    ax.set(ylabel="HLI (AUC units)", ylim=(-0.15, top))
    ax.set_xticks(range(4), ["Acute", "Alb.", "CRP", "RDW"])
for ax in axes:
    ax.legend(loc="upper right")
finish(fig, "fig3_explanations", axes)

# Figure 4. Left-truncation weights and the late landmark, with known truth.
table = truncation.set_index(["quantity", "sick_level"])
levels = np.arange(3)
fig, ax = plt.subplots(figsize=(3.5, 2.3))
for truth, line in (("everyone", "solid"), ("not already sick", "dashed")):
    ax.hlines(table.loc[f"truth, {truth}", "mean"], levels - 0.36, levels + 0.36, "k", line,
              lw=1.2, label=f"True concordance, {truth}")
for shift, name, shape, color in ((-0.2, "uncorrected", "s", "0.55"),
                                  (0, "left-truncation weights", "D", "#0072B2"),
                                  (0.2, "late landmark", "o", "#D55E00")):
    rows = table.loc[name]
    ax.errorbar(levels + shift, rows["mean"], 1.96 * rows.sd, color=color, marker=shape, ms=4,
                ls="", label=name.capitalize())
shares = table.loc["sick share of early deaths", "mean"]
ax.set_xticks(levels, [f"{level}\n({share:.0%})"
                       for level, share in zip(("None", "Moderate", "High"), shares)])
ax.set(xlabel="Already-sick subgroup (share of early deaths)", ylabel="Concordance",
       ylim=(0.53, 0.93), yticks=[0.55, 0.65, 0.75])
ax.legend(loc="upper left")
finish(fig, "fig4_left_truncation")

# Figure 5. Shapley split of the PhenoAge index.
parts = {"Whole score": ("HLI, whole score", "full"),
         "Acute markers": ("HLI share, acute markers", "acute"),
         "Other markers": ("HLI share, other markers", "albumin"),
         "Age": ("HLI share, age", "stable"),
         "Score without acute markers": ("HLI, score without acute markers", "full")}
fig, ax = plt.subplots(figsize=(3.5, 1.75))
for y, (quantity, s) in enumerate(parts.values()):
    rows = pick(phenoage, quantity=quantity)
    points(ax, y, rows, s, across=True, mfc=COLOR[s] if (rows.lo * rows.hi > 0).all() else "white")
ax.axvline(0, color="0.5", lw=0.7, ls=":")
ax.set_yticks(range(len(parts)), parts)
ax.invert_yaxis()
ax.set_xlabel("Contribution to HLI (AUC units)")
finish(fig, "fig5_phenoage")
