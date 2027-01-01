# Horizon Leakage

Code for the Horizon Leakage Index (HLI), which measures how much of a mortality score's discrimination is lost when early deaths are left out. It extends the IEEE BHI 2026 paper *Prognostic Horizon Leakage: Baseline Discrimination Overstates the Forward-Predictive Value of Clinical Mortality Models*. See [CITATION.cff](CITATION.cff).

`HLI = AUC at time 0 - AUC at a late landmark`

A landmark AUC uses the baseline score to separate people who die in the next two years from those who survive, among people still alive at the landmark. The index shows how much discrimination a score loses over time. It does not show why.

## Tests

Use Python 3.11 or newer. From the repository root, install the package and run the tests. They need no data.

```sh
python -m pip install -e .
python -m pytest
```

## Computations

This downloads about 100 MB of public data, then writes `results/` and `figures/`. It takes about ten minutes.

```sh
python run_all.py
```

Each script can also be run alone.

| Script | Question | Results |
| --- | --- | --- |
| `main_results.py` | How large is the index, and does it hold in each survey cycle? | `01` |
| `censoring_grid.py` | Does it depend on the window, the landmark or censoring? | `02` |
| `imputation.py` | Do missing values matter? | `03` |
| `splits.py` | Does the random split matter? | `04` |
| `training_targets.py` | Does the training target or model type matter? | `05` |
| `markers.py` | Which blood markers lose discrimination, and does NHANES III agree? | `06` |
| `known_illness.py` | Is the drop larger in people already known to be ill? | `07` |
| `explanations.py` | Could proportional hazards or marker ageing explain it? | `08` to `10` |
| `landmark_choice.py` | How should the late landmark be chosen? | `11`, `12` |
| `phenoage_split.py` | Where does the index of PhenoAge come from? | `13` |
| `left_truncation.py` | How does it differ from a left-truncation correction? | `14` |
| `event_counts.py` | How many deaths support the NHANES III and diagnosis results? | `15` |
| `make_figures.py` | | `figures/` |

Random seeds are fixed. The saved results were made with Python 3.14 and the versions in `pyproject.toml`.
