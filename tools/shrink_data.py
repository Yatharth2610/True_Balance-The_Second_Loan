#!/usr/bin/env python3
"""Extract and compress the required Kaggle columns for offline PS-03 training and auditing.

Keeps only the columns and aggregates our plan needs, and writes compressed
Parquet files to ./ps03_small/ (typically 30-150 MB in total).

Usage (run in the folder that holds the downloaded files, zipped or unzipped):
    pip install pandas pyarrow
    python shrink_data.py

Files it looks for (any that are missing are skipped):
  Home Credit:  application_train.csv, previous_application.csv, installments_payments.csv
  Lending Club: accepted_2007_to_2018Q4.csv(.gz), rejected_2007_to_2018Q4.csv(.gz)
"""
import glob
import os
import zipfile

import numpy as np
import pandas as pd

OUT = "ps03_small"
os.makedirs(OUT, exist_ok=True)


def find(name):
    """Return a readable path for name, extracting it from a zip if needed."""
    for cand in (name, name + ".gz", name + ".zip"):
        if os.path.exists(cand) and not cand.endswith(".zip"):
            return cand
    for z in glob.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                if os.path.basename(member) in (name, name + ".gz"):
                    print(f"  extracting {member} from {z}")
                    return zf.extract(member, ".")
    return None


def save(df, name):
    path = os.path.join(OUT, name + ".parquet")
    df.to_parquet(path, compression="zstd", index=False)
    print(f"  wrote {path}: {len(df):,} rows, {os.path.getsize(path) / 1e6:.1f} MB")


# ---------------------------------------------------------------- Home Credit
p = find("application_train.csv")
if p:
    print("application_train")
    cols = ["SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH", "AMT_INCOME_TOTAL",
            "REGION_RATING_CLIENT", "NAME_INCOME_TYPE", "OCCUPATION_TYPE"]
    save(pd.read_csv(p, usecols=cols), "hc_application")

p = find("previous_application.csv")
if p:
    print("previous_application")
    cols = ["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS",
            "AMT_APPLICATION", "AMT_CREDIT", "AMT_ANNUITY", "CNT_PAYMENT",
            "DAYS_DECISION", "DAYS_FIRST_DUE", "DAYS_LAST_DUE", "DAYS_TERMINATION",
            "NAME_YIELD_GROUP"]
    save(pd.read_csv(p, usecols=cols), "hc_previous")

p = find("installments_payments.csv")
if p:
    print("installments_payments (aggregating per loan, takes a few minutes)")
    parts = []
    for chunk in pd.read_csv(p, chunksize=2_000_000):
        chunk["late"] = (chunk["DAYS_ENTRY_PAYMENT"] - chunk["DAYS_INSTALMENT"]).clip(lower=0)
        g = chunk.groupby(["SK_ID_PREV", "NUM_INSTALMENT_NUMBER"]).agg(
            due=("AMT_INSTALMENT", "max"), paid=("AMT_PAYMENT", "sum"),
            late=("late", "max"), day_due=("DAYS_INSTALMENT", "min"),
            day_paid=("DAYS_ENTRY_PAYMENT", "max"))
        parts.append(g)
    inst = pd.concat(parts).groupby(level=[0, 1]).agg(
        {"due": "max", "paid": "sum", "late": "max", "day_due": "min", "day_paid": "max"})
    inst = inst.reset_index()
    per_loan = inst.groupby("SK_ID_PREV").agg(
        n_instalments=("NUM_INSTALMENT_NUMBER", "nunique"),
        max_days_late=("late", "max"),
        mean_days_late=("late", "mean"),
        n_late_over_30=("late", lambda s: int((s > 30).sum())),
        total_due=("due", "sum"),
        total_paid=("paid", "sum"),
        first_due_day=("day_due", "min"),
        last_due_day=("day_due", "max"),
        last_paid_day=("day_paid", "max"),
    ).reset_index()
    per_loan["paid_ratio"] = per_loan["total_paid"] / per_loan["total_due"].replace(0, np.nan)
    save(per_loan, "hc_installments_per_loan")

# ---------------------------------------------------------------- Lending Club
p = find("accepted_2007_to_2018Q4.csv")
if p:
    print("Lending Club accepted")
    cols = ["loan_amnt", "term", "int_rate", "grade", "emp_length", "annual_inc",
            "dti", "issue_d", "loan_status", "addr_state", "zip_code",
            "delinq_2yrs", "inq_last_6mths", "open_acc", "revol_util", "fico_range_low"]
    df = pd.read_csv(p, usecols=lambda c: c in cols, low_memory=False)
    save(df.dropna(subset=["loan_amnt"]), "lc_accepted")

p = find("rejected_2007_to_2018Q4.csv")
if p:
    print("Lending Club rejected (keeping a 2,000,000-row random sample)")
    parts = []
    for chunk in pd.read_csv(p, chunksize=2_000_000, low_memory=False):
        parts.append(chunk.sample(frac=0.08, random_state=0))
    df = pd.concat(parts)
    save(df, "lc_rejected_sample")

print("\nDone. Copy the files in ./ps03_small/ to data/kaggle_small/.")
