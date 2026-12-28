#!/usr/bin/env python3
"""Build Home Credit next-loan sequences (offline). Input: the extracts written by tools/shrink_data.py.

    python tools/shrink_data.py                       # run where the Kaggle files are; writes ps03_small/
    python tools/build_hc_sequences.py [extract_dir]  # default data/kaggle_small; writes data/hc/seq.parquet

Each row: an approved loan whose instalments were all due before the application date, with at least one
earlier loan fully closed before its decision; features from earlier loans only; bad = paid >30 days late
or less than 90% paid.
"""
import os
import sys

import numpy as np  # noqa: F401
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'data', 'kaggle_small')
OUT = os.path.join(ROOT, 'data', 'hc', 'seq.parquet')
prev = pd.read_parquet(os.path.join(SRC, "hc_previous.parquet"))
inst = pd.read_parquet(os.path.join(SRC, "hc_installments_per_loan.parquet"))

ap = prev[prev.NAME_CONTRACT_STATUS == "Approved"].merge(inst, on="SK_ID_PREV", how="inner")
ap = ap[ap.n_instalments > 0].copy()
# a loan is finished when every scheduled instalment is due before the application date
ap["finished"] = ap.last_due_day < 0
ap["bad"] = (ap.max_days_late > 30) | (ap.finished & (ap.paid_ratio < 0.9))
ap = ap.sort_values(["SK_ID_CURR", "DAYS_DECISION"]).reset_index(drop=True)

rows = []
for cid, g in ap.groupby("SK_ID_CURR", sort=False):
    if len(g) < 2:
        continue
    g = g.to_dict("records")
    for k in range(1, len(g)):
        cur = g[k]
        if not cur["finished"]:          # outcome not fully observed yet
            continue
        t = cur["DAYS_DECISION"]
        before = g[:k]
        closed = [l for l in before if l["last_paid_day"] < t and l["last_due_day"] < t]
        if not closed:
            continue
        active = [l for l in before if l["last_due_day"] >= t]
        rows.append(dict(
            SK_ID_CURR=cid, decision_day=t, contract=cur["NAME_CONTRACT_TYPE"],
            amount=cur["AMT_CREDIT"], requested=cur["AMT_APPLICATION"], tenure=cur["CNT_PAYMENT"],
            bad=cur["bad"],
            n_closed=len(closed),
            prior_max_late=max(l["max_days_late"] for l in closed),
            last_closed_late=max(closed, key=lambda l: l["DAYS_DECISION"])["max_days_late"],
            prior_min_paid=min(l["paid_ratio"] for l in closed),
            largest_repaid=max(l["AMT_CREDIT"] for l in closed),
            last_amount=max(closed, key=lambda l: l["DAYS_DECISION"])["AMT_CREDIT"],
            n_active=len(active),
            # leakage guard: the extract keeps per-loan aggregates only, so a running loan's max lateness may
            # include instalments paid after t. A loan with nothing due before t cannot have been late at t.
            active_late=max([l["max_days_late"] for l in active if l["first_due_day"] < t], default=0),
            active_late_all=max([l["max_days_late"] for l in active], default=0),
            active_due_before=int(sum(l["first_due_day"] < t for l in active)),
        ))

seq = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
seq.to_parquet(OUT, index=False)
print("sequences:", len(seq), "clients:", seq.SK_ID_CURR.nunique(), "bad rate:", round(seq.bad.mean(), 4))
print(seq.contract.value_counts())
