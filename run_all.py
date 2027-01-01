"""Run every analysis of the article, then draw the figures."""
import subprocess
import sys

SCRIPTS = ["main_results", "censoring_grid", "imputation", "splits", "training_targets", "markers",
           "known_illness", "explanations", "landmark_choice", "phenoage_split", "left_truncation",
           "event_counts", "make_figures"]

for script in SCRIPTS:
    print(f"\n{script}", flush=True)
    subprocess.run([sys.executable, f"scripts/{script}.py"], check=True)
