#!/usr/bin/env python3
"""PS-03 The Second Loan: layered offer policy.

    python run.py --input borrowers.jsonl --output offers.csv

Reads only the input file and, when Layer 3 is switched on, files inside models/. Decides each
borrower from its own fields, deterministically.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy.core import DEFAULT, decide  # noqa: E402
from policy.explain import reasons  # noqa: E402

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


def risk_multipliers(cases, P):
    """Layer 3: per-case multiplier from the Home Credit risk model. Each case's value depends only on
    its own fields; the batch call is just for speed."""
    if P['ml_beta'] <= 0:
        return [None] * len(cases)
    import json
    from policy.risk import RiskModel
    with open(os.path.join(MODELS, 'risk_calibration.json'), encoding='utf-8') as f:
        med = json.load(f)['median_pd_calib']
    pds = RiskModel(MODELS).predict(cases)
    return [min(1.0, max(P['ml_floor'], (p / med) ** (-P['ml_beta']))) for p in pds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    P = dict(DEFAULT)
    cases = []
    with open(a.input, encoding='utf-8-sig') as f:      # -sig: tolerate a byte-order mark
        for line in f:
            if not line.strip():
                continue
            try:
                b = json.loads(line)
            except ValueError:
                continue                      # unreadable line: no case id to answer for
            if isinstance(b, dict) and 'case_id' in b:
                cases.append(b)
    mults = risk_multipliers(cases, P)
    folder = os.path.dirname(os.path.abspath(a.output))
    os.makedirs(folder, exist_ok=True)
    with open(a.output, 'w', newline='', encoding='utf-8') as out:
        w = csv.writer(out)
        w.writerow(['case_id', 'offer_amount', 'offer_tenure_months', 'reason_en', 'reason_hi'])
        for b, m in zip(cases, mults):
            try:
                offer, tenure, code, feats = decide(b, P, m)
                en, hi = reasons(code, offer, tenure, feats)
            except Exception:                 # last-resort safety net: one odd case never sinks the file
                offer, tenure = 0, 1
                en, hi = reasons('DECLINE_REVIEW', 0, 1, {})
            w.writerow([str(b['case_id']).strip(), offer, tenure, en, hi])


if __name__ == '__main__':
    main()
