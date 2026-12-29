#!/usr/bin/env python3
"""Synthetic second-loan borrowers for PS-03, with world variants.

Every parameter below is a research-based default documented in report/memo.pdf. Variants move the
assumptions the data could not pin down, so policies are never tuned to one guess.

    python tools/generate.py --variant base --n 5000 --seed 1 --out data/gen/base.jsonl

Writes the cases file (with truth) and a side file <out>.attrs.jsonl holding the hidden
gender and region used only by the fairness audit. Neither file is read by run.py.
"""
import argparse
import datetime as dt
import json
import math

import numpy as np

AGE_BANDS = ['18-24', '25-34', '35-44', '45-54', '55+']
REGIONS = ['North', 'South', 'East', 'West', 'North-East']

BASE = dict(
    age_p=[0.25, 0.40, 0.20, 0.10, 0.05],          # under-35 share of sanctions 58% by value (FACE Q1 FY27)
    tier_p=[0.20, 0.30, 0.30, 0.20],                # Tier III+ about 40% of value
    income_median={1: 30000, 2: 25000, 3: 20000, 4: 16000}, income_sigma=0.45,
    declared_noise=0.10, inflate_p=0.05, inflate_mult=(1.5, 2.5),
    n_loans_p=[0.50, 0.28, 0.14, 0.05, 0.03],       # 1..5 earlier loans
    first_loan_median=6000, step_median=1.55, step_sigma=0.40,   # Home Credit median step-up 1.55x
    late_p=[0.70, 0.16, 0.06, 0.05, 0.03],          # last-loan lateness bands, Home Credit mix
    late_bands=[(0, 0), (1, 7), (8, 15), (16, 30), (31, 75)],
    active_p=0.25, written_off_p=0.02,
    request_median=2.0, request_sigma=0.45,         # request / largest repaid
    cap_center=2.0, cap_sigma=0.35,                 # capacity / largest repaid, clean history
    late_mult=[1.0, 0.85, 0.65, 0.50, 0.35],
    loans_bonus=0.08,                               # per extra closed loan
    active_ontime_mult=(0.5, 1.0), active_late_zero_p=0.9,
    shock_p=0.03,                                   # sudden loss of capacity (job loss, illness)
    foir=0.5, monthly_rate=0.03,                    # RBI 50% cap; ~3% monthly interest
    accept_lo=0.5, accept_hi=1.0,
    min_amount=1000, max_amount=200000,
)

VARIANTS = {
    'base': {},
    'noisy': dict(cap_sigma=0.60, late_mult=[1.0, 0.95, 0.85, 0.75, 0.60], declared_noise=0.30),
    'harsh': dict(cap_center=1.3, late_mult=[1.0, 0.75, 0.50, 0.30, 0.15], shock_p=0.06),
    'lenient': dict(cap_center=2.7, cap_sigma=0.25, active_ontime_mult=(0.8, 1.0)),
    'strict_accept': dict(accept_lo=0.8),
    'loose_accept': dict(accept_lo=0.4),
    'inflated_income': dict(inflate_p=0.30, declared_noise=0.30),
    'big_requests': dict(request_median=3.0, request_sigma=0.6),
    # fitted by eye to the organisers' 5 sample cases: clean history repays 2.1-2.5x the largest loan,
    # 18 days late cuts that to about 1.3x, an active loan that is late means zero
    'organiser_like': dict(cap_center=2.3, cap_sigma=0.12, late_mult=[1.0, 0.9, 0.7, 0.55, 0.35],
                           active_late_zero_p=1.0, active_ontime_mult=(0.0, 0.0), shock_p=0.01,
                           accept_lo=0.5, accept_hi=0.85),
}


# worlds used only by specific tools (kept out of VARIANTS so tuning and benchmark averages are unchanged)
EXTRA_VARIANTS = {'audit': dict(attr_corr=True, female_income_ratio=0.8)}


def r500(x):
    return int(max(0, round(x / 500.0)) * 500)


def annuity_factor(r, n):
    return (1 - (1 + r) ** (-n)) / r


# audit world: protected attributes drawn first and linked to income and city tier, as in real data
REGION_TIER_P = {'North': [0.25, 0.30, 0.28, 0.17], 'South': [0.28, 0.32, 0.25, 0.15], 'East': [0.15, 0.28, 0.33, 0.24],
                 'West': [0.30, 0.32, 0.24, 0.14], 'North-East': [0.08, 0.22, 0.38, 0.32]}


def make_case(rng, P, idx, prefix):
    age_i = rng.choice(5, p=P['age_p'])
    pre = None
    if P.get('attr_corr'):
        g = 'F' if rng.random() < 0.18 else 'M'
        reg = REGIONS[int(rng.integers(0, 5))]
        pre = (g, reg)
        tier = int(rng.choice(4, p=REGION_TIER_P[reg])) + 1
    else:
        tier = int(rng.choice(4, p=P['tier_p'])) + 1
    true_inc = P['income_median'][tier] * math.exp(rng.normal(0, P['income_sigma']))
    if pre and pre[0] == 'F':
        true_inc *= P.get('female_income_ratio', 0.8)   # gender pay gap in declared and true income
    declared = true_inc * math.exp(rng.normal(0, P['declared_noise']))
    if rng.random() < P['inflate_p']:
        declared *= rng.uniform(*P['inflate_mult'])
    declared = int(round(declared / 1000.0) * 1000) if rng.random() < 0.7 else int(round(declared / 100.0) * 100)

    n = int(rng.choice(5, p=P['n_loans_p'])) + 1
    loans, amt = [], P['first_loan_median'] * math.exp(rng.normal(0, 0.45))
    day = dt.date(2024, 1, 1) + dt.timedelta(days=int(rng.integers(0, 365)))
    start = day
    for k in range(n):
        if k:
            amt = amt * math.exp(rng.normal(math.log(P['step_median']), P['step_sigma']))
        a = min(max(r500(amt), 1000), 150000)
        ten = int(np.clip(round(2 + a / 5000 + rng.normal(0, 1)), 1, 12))
        band = int(rng.choice(5, p=P['late_p']))
        lo, hi = P['late_bands'][band]
        late = int(rng.integers(lo, hi + 1))
        disb = day
        close = disb + dt.timedelta(days=30 * ten + late + int(rng.integers(-5, 5)))
        loans.append(dict(amount=a, tenure_months=ten, disbursed_on=disb.isoformat(),
                          closed_on=close.isoformat(), max_days_late=late, status='closed'))
        day = close + dt.timedelta(days=int(rng.integers(5, 90)))
    # the last loan may still be running or written off (never the only closed one)
    if n >= 2 and rng.random() < P['active_p']:
        loans[-1]['status'], loans[-1]['closed_on'] = 'active', None
        loans[-1]['max_days_late'] = loans[-1]['max_days_late'] if rng.random() < 0.5 else 0
    elif n >= 2 and rng.random() < P['written_off_p'] * 5:
        if rng.random() < 0.2:
            loans[-1]['status'], loans[-1]['closed_on'] = 'written_off', None
            loans[-1]['max_days_late'] = int(rng.integers(60, 180))
    closed = [l for l in loans if l['status'] == 'closed']
    largest = max(l['amount'] for l in closed)
    last_closed = max(closed, key=lambda l: l['disbursed_on'])
    months = int((day - start).days / 30) + int(rng.integers(0, 6))

    req = largest * math.exp(rng.normal(math.log(P['request_median']), P['request_sigma']))
    req = int(np.clip(r500(req), 2000, P['max_amount']))
    req_ten = int(np.clip(round(3 + req / 6000 + rng.normal(0, 1.5)), 1, 12))

    # ---- truth: capacity from history, damped by lateness, capped by true income
    worst_recent = max(l['max_days_late'] for l in loans[-2:])
    band = 0 if worst_recent == 0 else 1 if worst_recent <= 7 else 2 if worst_recent <= 15 else 3 if worst_recent <= 30 else 4
    g = P['cap_center'] * P['late_mult'][band] * (1 + P['loans_bonus'] * (len(closed) - 1))
    cap = largest * g * math.exp(rng.normal(0, P['cap_sigma']))
    afford = P['foir'] * true_inc * annuity_factor(P['monthly_rate'], req_ten)
    cap = min(cap, afford)
    active = [l for l in loans if l['status'] == 'active']
    if active:
        if active[0]['max_days_late'] > 0 and rng.random() < P['active_late_zero_p']:
            cap = 0
        else:
            cap *= rng.uniform(*P['active_ontime_mult'])
    if any(l['status'] == 'written_off' for l in loans):
        cap = 0 if rng.random() < 0.85 else cap * 0.3
    if rng.random() < P['shock_p']:
        cap = 0
    cap = r500(cap)
    acc = max(500, r500(req * rng.uniform(P['accept_lo'], P['accept_hi'])))
    acc = min(acc, req)

    case = dict(case_id='%s-%05d' % (prefix, idx),
                profile=dict(age_band=AGE_BANDS[age_i], city_tier=tier, months_on_app=months,
                             declared_income=declared),
                history=loans, request=dict(amount=req, tenure_months=req_ten),
                truth=dict(repays_up_to=cap, accepts_from=acc))
    if pre:
        attrs = dict(case_id=case['case_id'], gender=pre[0], region=pre[1])
    else:
        attrs = dict(case_id=case['case_id'], gender='F' if rng.random() < 0.18 else 'M',
                     region=REGIONS[int(rng.integers(0, 5))])
    return case, attrs


def generate(variant='base', n=5000, seed=1, prefix=None):
    P = dict(BASE)
    P.update(VARIANTS[variant] if variant in VARIANTS else EXTRA_VARIANTS[variant])
    rng = np.random.default_rng(seed)
    prefix = prefix or 'G%s' % variant[:3].upper()
    out, attrs = [], []
    for i in range(n):
        c, a = make_case(rng, P, i + 1, prefix)
        out.append(c)
        attrs.append(a)
    return out, attrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='base', choices=sorted(VARIANTS) + sorted(EXTRA_VARIANTS))
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cases, attrs = generate(a.variant, a.n, a.seed)
    with open(a.out, 'w', encoding='utf-8') as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    with open(a.out.replace('.jsonl', '.attrs.jsonl'), 'w', encoding='utf-8') as f:
        for x in attrs:
            f.write(json.dumps(x) + '\n')


if __name__ == '__main__':
    main()
