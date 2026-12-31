"""Load the survey data, and save or load results.

Summary
-------
NHANES 2005-2010 and NHANES III are linked to deaths up to 2019. Files are
downloaded from the CDC on first use. Follow-up time T is in years from the
examination, and event is 1 for a death.
"""
import os
import subprocess
from functools import reduce

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NHANES = "https://wwwn.cdc.gov/nchs/data"
MORTALITY = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality"
CYCLES = {"2005_2006": "D", "2007_2008": "E", "2009_2010": "F"}

STABLE = ["age", "male", "bmi", "sbp", "cholesterol", "hba1c", "smoker"]
ACUTE = ["albumin", "rdw", "wbc", "crp"]

FIELDS = {
    "DEMO": {"RIDAGEYR": "age", "RIAGENDR": "sex", "WTMEC2YR": "weight",
             "SDMVPSU": "psu", "SDMVSTRA": "stratum"},
    "BMX": {"BMXBMI": "bmi"},
    "BPX": {"BPXSY1": "sbp"},
    "TCHOL": {"LBXTC": "cholesterol"},
    "GHB": {"LBXGH": "hba1c"},
    "CBC": {"LBXRDW": "rdw", "LBXWBCSI": "wbc", "LBXLYPCT": "lymphocytes", "LBXMCVSI": "mcv"},
    "BIOPRO": {"LBXSAL": "albumin", "LBXSCR": "creatinine", "LBXSGL": "glucose_mgdl",
               "LBDSGLSI": "glucose", "LBXSAPSI": "alp"},
    "CRP": {"LBXCRP": "crp"},
    "SMQ": {"SMQ020": "ever_smoked"},
    "MCQ": {"MCQ160B": "heart_failure", "MCQ160C": "coronary_disease", "MCQ160D": "angina",
            "MCQ160E": "heart_attack", "MCQ160F": "stroke", "MCQ160G": "emphysema",
            "MCQ160K": "bronchitis", "MCQ160L": "liver_disease", "MCQ220": "cancer"},
    "HUQ": {"HUQ010": "general_health", "HUQ070": "hospital_stay", "HUQ071": "hospital_stay"},
    "KIQ_U": {"KIQ022": "kidney_disease"},
}
DIAGNOSES = [*FIELDS["MCQ"].values(), "kidney_disease"]

# Column positions and plausible ranges in the NHANES III laboratory file.
NHANES3_FIELDS = {
    "SEQN": (0, 5, 0, np.inf), "age": (15, 17, 18, 95), "wbc": (1272, 1277, 1, 100),
    "rdw": (1359, 1364, 8, 30), "crp": (1666, 1671, 0, 60), "albumin": (1845, 1848, 1, 6),
}


def fetch(url, name):
    """Download a file unless it is already in data/."""
    path = os.path.join(ROOT, "data", name)
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSfL", "-o", path + ".part", url], check=True)
        os.replace(path + ".part", path)
    return path


def load_table(table, cycle):
    """Read one NHANES table with readable column names."""
    name = f"{table}_{CYCLES[cycle]}.xpt"
    url = f"{NHANES}/nhanes/public/{cycle[:4]}/datafiles/{name}"
    df = pd.read_sas(fetch(url, name), format="xport")
    names = {old: new for old, new in FIELDS[table].items() if old in df}
    return df[["SEQN", *names]].rename(columns=names)


def load_mortality(survey):
    """Read a public-use linked mortality file."""
    name = f"NHANES_{survey}_MORT_2019_PUBLIC.dat"
    columns = {"SEQN": (0, 14), "eligible": (14, 15), "event": (15, 16), "months": (45, 48)}
    df = pd.read_fwf(fetch(f"{MORTALITY}/{name}", name), colspecs=list(columns.values()),
                     names=list(columns), dtype=str)
    return df.apply(pd.to_numeric, errors="coerce")


def eligible_adults(df):
    """Keep people aged 40 or older with mortality follow-up."""
    df = df[(df.eligible == 1) & (df.age >= 40)].dropna(subset=["event", "months"])
    return df.assign(T=df.months / 12, event=df.event.astype(int)).reset_index(drop=True)


def load_nhanes(complete=True):
    """Pool the survey cycles, by default keeping only people with every predictor measured."""
    cycles = []
    for cycle in CYCLES:
        tables = [load_table(table, cycle) for table in FIELDS]
        df = reduce(lambda a, b: a.merge(b, on="SEQN", how="left"), tables)
        cycles.append(df.merge(load_mortality(cycle), on="SEQN").assign(cycle=cycle))
    df = eligible_adults(pd.concat(cycles, ignore_index=True))
    df["male"] = (df.sex == 1).astype(int)
    df["smoker"] = df.ever_smoked.map({1: 1.0, 2: 0.0})
    return df.dropna(subset=STABLE + ACUTE).reset_index(drop=True) if complete else df


def known_illness(df):
    """Flag a diagnosis, a hospital stay in the past year, or fair or poor health."""
    diagnosis = (df[DIAGNOSES] == 1).any(axis=1)
    return (diagnosis | (df.hospital_stay == 1) | df.general_health.isin([4, 5])).to_numpy()


def load_nhanes3():
    """Load the four blood markers in NHANES III (1988-1994)."""
    path = fetch(f"{NHANES}/nhanes3/1a/lab.dat", "nhanes3_lab.dat")
    df = pd.read_fwf(path, colspecs=[f[:2] for f in NHANES3_FIELDS.values()],
                     names=list(NHANES3_FIELDS), dtype=str)
    df = df.apply(pd.to_numeric, errors="coerce")
    for name, (_, _, low, high) in NHANES3_FIELDS.items():
        df[name] = df[name].where(df[name].between(low, high))
    return eligible_adults(df.merge(load_mortality("III"), on="SEQN"))


def save(name, rows):
    """Write a list of dictionaries as a CSV file in results/."""
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(ROOT, "results", name + ".csv"), index=False)
    print(table.to_string(index=False))


def load(name):
    """Read a CSV file from results/."""
    return pd.read_csv(os.path.join(ROOT, "results", name + ".csv"))
