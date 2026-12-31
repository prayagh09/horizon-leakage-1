"""Read and write the result tables.

Summary
-------
Results are CSV files in results/. Figures and LaTeX tables go to output/.
"""
import os

import pandas as pd

from .data import ROOT

RESULTS = os.path.join(ROOT, "results")
OUTPUT = os.path.join(ROOT, "output")


def save(name, rows):
    """Write a list of dictionaries as a CSV file in results/."""
    os.makedirs(RESULTS, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, name + ".csv"), index=False)
    print(f"{table.to_string(index=False)}\nwrote results/{name}.csv")


def load(name):
    """Read a CSV file from results/."""
    return pd.read_csv(os.path.join(RESULTS, name + ".csv"))


def pick(table, **values):
    """Return the one row of a table with the given column values."""
    for column, value in values.items():
        table = table[table[column] == value]
    assert len(table) == 1, values
    return table.iloc[0]
