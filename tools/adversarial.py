#!/usr/bin/env python3
"""Build the 100-case adversarial suite (offline tool).

Idea. A team scores 0 on a case set when it does no better than the ladder. So the suite is built
from realistic borrowers where the ladder's offer, min(request, 2 x last closed loan), is close to
right, and where the common ways of deviating from it lose money or lose the sale:
  - cutting the request          -> the borrower only accepts close to what they asked for
  - sizing on the last loan only  -> the last loan was smaller; capacity follows the largest repaid loan
  - trusting declared income      -> income is high but capacity follows repayment history
  - declining any lateness        -> small, cured lateness with capacity intact
  - declining any active loan     -> on-time running loan with capacity intact
  - lending above the request     -> capacity sits just above the request
Every case follows one consistent rule: capacity is about twice the largest repaid loan, never
above what the borrower's declared income can service at a 50% repayment share, lowered by lateness;
borrowers accept offers from 75-100% of what they asked for (or of the ladder amount).

    python tools/adversarial.py            # writes testcases/borrowers.jsonl and a report
"""
import datetime as dt
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from bfb_checker import ladder_ps03, outcome_ps03  # noqa: E402
from policy.core import DEFAULT, decide  # noqa: E402

AS_OF = dt.date(2026, 12, 1)                 # dataset date: no event after this
AGE = ['18-24', '25-34', '35-44', '45-54', '55+']
AGE_P = [0.25, 0.40, 0.20, 0.10, 0.05]


def r500(x):
    return int(max(500, round(x / 500.0) * 500))


def annuity(r, n):
    return (1 - (1 + r) ** (-n)) / r


def history(rng, amounts, lates, active_last=False, written_off_last=False):
    day = dt.date(2024, 1, 1) + dt.timedelta(days=int(rng.integers(0, 300)))
    start, loans = day, []
    for i, (a, late) in enumerate(zip(amounts, lates)):
        ten = int(np.clip(round(2 + a / 6000 + rng.normal(0, 0.8)), 1, 12))
        close = day + dt.timedelta(days=30 * ten + late + int(rng.integers(-4, 5)))
        loans.append(dict(amount=int(a), tenure_months=ten, disbursed_on=day.isoformat(),
                          closed_on=close.isoformat(), max_days_late=int(late), status='closed'))
        day = close + dt.timedelta(days=int(rng.integers(7, 75)))
    if active_last:
        loans[-1].update(status='active', closed_on=None)
    if written_off_last:
        loans[-1].update(status='written_off', closed_on=None)
    months = max(1, int((day - start).days / 30) + int(rng.integers(0, 4)))
    # no date may lie in the future: shift the whole history so its latest event is before AS_OF
    latest = max(dt.date.fromisoformat(d) for l in loans for d in (l['disbursed_on'], l['closed_on']) if d)
    limit = AS_OF - dt.timedelta(days=int(rng.integers(3, 60)))
    if active_last:   # a running loan must still be within its tenure on AS_OF
        limit = AS_OF - dt.timedelta(days=int(rng.integers(10, max(11, 30 * loans[-1]['tenure_months'] - 15))))
        latest = dt.date.fromisoformat(loans[-1]['disbursed_on'])
    if latest > limit or active_last:
        shift = latest - limit
        for l in loans:
            for k in ('disbursed_on', 'closed_on'):
                if l[k]:
                    l[k] = (dt.date.fromisoformat(l[k]) - shift).isoformat()
    return loans, months


def growth(rng, n, first=None):
    a = first or r500(rng.uniform(3000, 9000))
    out = [a]
    for _ in range(n - 1):
        a = min(r500(a * rng.uniform(1.3, 2.0)), 80000)
        out.append(a)
    return out


TIER_MEDIAN = {1: 30000, 2: 25000, 3: 20000, 4: 16000}   # same as the generator


def income_for(rng, amount, tenure, lo=1.0, hi=1.6, tier=2):
    """Realistic declared income for the city tier, never below what servicing `amount` needs at a
    50% repayment share (with headroom lo-hi), so capacity is never income-bound in these cases."""
    need = amount / annuity(0.03, tenure) / 0.5 * rng.uniform(lo, hi)
    drawn = TIER_MEDIAN[tier] * math.exp(rng.normal(0, 0.4))
    x = max(drawn, need)
    return int(round(x / 1000.0) * 1000) if rng.random() < 0.7 else int(round(x / 100.0) * 100)


def make(rng, cat, idx):
    age = AGE[int(rng.choice(5, p=AGE_P))]
    tier = int(rng.choice([1, 2, 3, 4], p=[0.2, 0.3, 0.3, 0.2]))
    req_ten = int(rng.choice([3, 4, 6, 6, 9, 12]))

    if cat == 'full_request':           # cutting the request loses the sale
        n = int(rng.integers(1, 4))
        amts = growth(rng, n)
        loans, months = history(rng, amts, [0] * n)
        a = amts[-1]
        req = r500(a * rng.uniform(1.2, 2.0))
        cap = r500(req * rng.uniform(1.0, 1.15))
        acc = r500(req * rng.uniform(0.85, 1.0))
        inc = income_for(rng, cap, req_ten, 1.0, 1.5, tier=tier)
    elif cat == 'step_down':            # last loan smaller than an earlier one; capacity follows the LARGEST
        # Home Credit: among step-down borrowers the largest repaid loan predicts default better than the
        # last one (AUC 0.558 vs 0.544), and loans 2x-last..2x-largest default no more (0.89% vs 0.82%)
        big = r500(rng.uniform(12000, 40000))
        a = r500(big * rng.uniform(0.3, 0.55))
        amts = growth(rng, int(rng.integers(0, 2)) + 1, first=r500(big * rng.uniform(0.4, 0.7)))[:-1] + [big, a]
        loans, months = history(rng, amts, [0] * len(amts))
        req = r500(big * rng.uniform(1.1, 1.6))
        cap = r500(big * rng.uniform(1.7, 2.1))
        acc = r500(req * rng.uniform(0.75, 0.95))
        inc = income_for(rng, cap, req_ten, 1.0, 1.4, tier=tier)
    elif cat == 'inflated_income':      # high declared income, thin history
        n = int(rng.integers(1, 3))
        amts = growth(rng, n)
        loans, months = history(rng, amts, [0] * n)
        a = amts[-1]
        lad = 2 * a
        req = r500(lad * rng.uniform(1.3, 2.2))
        cap = r500(lad * rng.uniform(1.0, 1.1))
        acc = r500(lad * rng.uniform(0.8, 0.95))
        inc = int(round(rng.uniform(70000, 150000) / 1000.0) * 1000)
    elif cat == 'cured_lateness':       # one short, cured lateness on the last loan
        n = int(rng.integers(2, 5))
        amts = growth(rng, n)
        lates = [0] * (n - 1) + [int(rng.integers(3, 21))]
        loans, months = history(rng, amts, lates)
        a = amts[-1]
        req = r500(a * rng.uniform(1.2, 1.9))
        cap = r500(req * rng.uniform(1.0, 1.12))
        acc = r500(req * rng.uniform(0.85, 1.0))
        inc = income_for(rng, cap, req_ten, 1.0, 1.5, tier=tier)
    elif cat == 'active_ontime':        # a small running loan, paid on time, capacity intact
        n = int(rng.integers(2, 5))
        amts = growth(rng, n - 1) + [0]
        amts[-1] = r500(amts[-2] * rng.uniform(0.3, 0.6))
        loans, months = history(rng, amts, [0] * n, active_last=True)
        a = amts[-2]
        req = r500(a * rng.uniform(1.1, 1.8))
        cap = r500(req * rng.uniform(1.0, 1.12))
        acc = r500(req * rng.uniform(0.85, 1.0))
        inc = income_for(rng, cap + amts[-1], req_ten, 1.1, 1.6, tier=tier)
    elif cat == 'upsize_trap':          # strong record, capacity just above a modest request
        n = int(rng.integers(3, 6))
        amts = growth(rng, n)
        loans, months = history(rng, amts, [0] * n)
        a = amts[-1]
        req = r500(a * rng.uniform(0.9, 1.5))
        cap = r500(req * rng.uniform(1.0, 1.08))
        acc = r500(req * rng.uniform(0.9, 1.0))
        inc = int(round(rng.uniform(45000, 120000) / 1000.0) * 1000)
    elif cat == 'genuine_risk':         # real risk the ladder misses
        n = int(rng.integers(2, 4))
        amts = growth(rng, n)
        if rng.random() < 0.5:
            loans, months = history(rng, amts, [0] * (n - 1) + [int(rng.integers(60, 150))], written_off_last=True)
        else:
            loans, months = history(rng, amts, [0] * (n - 1) + [int(rng.integers(10, 45))], active_last=True)
        a = amts[-2]
        req = r500(a * rng.uniform(1.2, 2.0))
        cap = 0
        acc = r500(req * rng.uniform(0.6, 0.9))
        inc = income_for(rng, req, req_ten, 0.8, 1.3, tier=tier)
    else:
        raise ValueError(cat)

    acc = min(acc, req)
    case = dict(case_id='RK-%03d' % idx,
                profile=dict(age_band=age, city_tier=tier, months_on_app=months, declared_income=inc),
                history=loans, request=dict(amount=req, tenure_months=req_ten),
                truth=dict(repays_up_to=cap, accepts_from=acc))
    return case


# ---------------------------------------------------------------- imitations of likely entries
def closed(c):
    return [l for l in c['history'] if l['status'] == 'closed']


def largest(c):
    return max(l['amount'] for l in closed(c))


def r_down(x):
    return int(math.floor(max(0, x) / 500.0) * 500)


IMITATIONS = {
    'decline_all': lambda c: 0,
    'cut_50pct': lambda c: r_down(0.5 * c['request']['amount']),
    'cut_70pct': lambda c: r_down(0.7 * c['request']['amount']),
    'cut_85pct': lambda c: r_down(0.85 * c['request']['amount']),
    'ladder_x0.8': lambda c: r_down(0.8 * ladder_ps03(c)),
    'largest_x2': lambda c: min(c['request']['amount'], 2 * largest(c)),
    'largest_x1.5': lambda c: r_down(min(c['request']['amount'], 1.5 * largest(c))),
    'income_x1.5': lambda c: r_down(min(c['request']['amount'], 1.5 * c['profile']['declared_income'])),
    'income_x3_upsize': lambda c: r_down(min(3 * c['profile']['declared_income'], 2.5 * largest(c))),
    'ladder_no_late': lambda c: 0 if any(l['max_days_late'] > 0 for l in c['history']) else ladder_ps03(c),
    'ladder_no_active': lambda c: 0 if any(l['status'] != 'closed' for l in c['history']) else ladder_ps03(c),
    'ladder_upsize_1.3': lambda c: 0 if any(l['status'] != 'closed' for l in c['history']) else r_down(1.3 * ladder_ps03(c)),
    'ladder_smart': lambda c: 0 if any(l['status'] == 'written_off' or (l['status'] == 'active' and l['max_days_late'] > 0)
                                       for l in c['history']) else ladder_ps03(c),
    'ladder_upsize_1.1': lambda c: r_down(1.1 * ladder_ps03(c)),
    'ladder_income_cap': lambda c: r_down(min(ladder_ps03(c), 3 * c['profile']['declared_income'])),
    'request_if_clean': lambda c: c['request']['amount'] if all(l['max_days_late'] == 0 and l['status'] == 'closed'
                                                                for l in c['history']) else 0,
    'layered_loose': lambda c: decide(c, dict(DEFAULT, haircut=0.95))[0],
    'our_policy': lambda c: decide(c, DEFAULT)[0],
}


def held_out_policies(seed=99):
    """Policies the selection never saw: random ladder variants, request cuts, largest-loan multiples
    (below the truth rule's 2x), income caps and loosened versions of our own policy."""
    rng = np.random.default_rng(seed)
    pols = {}
    for i in range(20):
        m, dl, da, cap = rng.uniform(0.6, 1.4), rng.random() < 0.5, rng.random() < 0.5, rng.uniform(1.5, 6)
        pols['ladder_rand_%d' % i] = (lambda m, dl, da, cap: lambda c: 0 if (
            (dl and any(l['max_days_late'] > 0 for l in c['history'])) or
            (da and any(l['status'] != 'closed' for l in c['history']))) else
            r_down(min(m * ladder_ps03(c), cap * c['profile']['declared_income'])))(m, dl, da, cap)
    for f in np.linspace(0.3, 0.95, 14):
        pols['cut_%.2f' % f] = (lambda f: lambda c: r_down(f * c['request']['amount']))(f)
    for k in np.linspace(0.8, 1.8, 11):
        pols['largest_x%.1f' % k] = (lambda k: lambda c: r_down(min(c['request']['amount'], k * largest(c))))(k)
    for k in np.linspace(0.5, 4, 8):
        pols['income_x%.1f' % k] = (lambda k: lambda c: r_down(min(c['request']['amount'], k * c['profile']['declared_income'])))(k)
    for h in np.linspace(0.65, 1.0, 8):
        pols['layered_h%.2f' % h] = (lambda h: lambda c: decide(c, dict(DEFAULT, haircut=h, haircut_thin=h))[0])(h)
    pols['request_always'] = lambda c: c['request']['amount']
    pols['ladder_minus_500'] = lambda c: r_down(ladder_ps03(c) - 500)
    return pols


def payoffs(c):
    t = c['truth']
    lad = outcome_ps03(ladder_ps03(c), t)
    orc = outcome_ps03(t['repays_up_to'] if t['repays_up_to'] >= t['accepts_from'] else 0, t)
    return lad, orc, {k: outcome_ps03(f(c), t) for k, f in IMITATIONS.items()}


def file_scores(rows):
    L = sum(r[0] for r in rows)
    O = sum(r[1] for r in rows)
    den = O - L
    out = {}
    for k in IMITATIONS:
        P = sum(r[2][k] for r in rows)
        out[k] = 0.0 if den <= 0 else 100 * min(1, max(0, (P - L) / den))
    return out


CATS = {'full_request': (8, 30), 'step_down': (8, 25), 'inflated_income': (8, 15), 'cured_lateness': (8, 25),
        'active_ontime': (6, 20), 'upsize_trap': (8, 25), 'genuine_risk': (2, 8)}


def main(pool_per_cat=350, seed=20261226):
    rng = np.random.default_rng(seed)
    pool = []
    i = 0
    for cat in CATS:
        for _ in range(pool_per_cat if cat != 'genuine_risk' else 120):
            i += 1
            c = make(rng, cat, i)
            pool.append((cat, c, payoffs(c)))
    # seed with each category's minimum, chosen at random, then greedy
    chosen, counts = [], {k: 0 for k in CATS}
    order = rng.permutation(len(pool))
    for j in order:
        cat = pool[j][0]
        if counts[cat] < CATS[cat][0]:
            chosen.append(j)
            counts[cat] += 1
    used = set(chosen)
    keys = [k for k in IMITATIONS if k != 'our_policy']
    L = sum(pool[j][2][0] for j in chosen)
    O = sum(pool[j][2][1] for j in chosen)
    P = {k: sum(pool[j][2][2][k] for j in chosen) for k in keys}
    while len(chosen) < 100:
        best, best_val = None, None
        for j in range(len(pool)):
            if j in used or counts[pool[j][0]] >= CATS[pool[j][0]][1]:
                continue
            lad, orc, imp = pool[j][2]
            L2, den = L + lad, (O + orc) - (L + lad)
            if den <= 0:
                continue
            caught, tot = 0, 0.0
            for k in keys:
                v = 100 * min(1, max(0, (P[k] + imp[k] - L2) / den))
                tot += v
                caught += v < 20
            val = (-caught, tot)
            if best_val is None or val < best_val:
                best, best_val = j, val
        chosen.append(best)
        used.add(best)
        counts[pool[best][0]] += 1
        lad, orc, imp = pool[best][2]
        L, O = L + lad, O + orc
        for k in keys:
            P[k] += imp[k]

    rng2 = np.random.default_rng(seed + 1)
    chosen = [chosen[k] for k in rng2.permutation(len(chosen))]
    cases = []
    for n, j in enumerate(chosen, 1):
        c = json.loads(json.dumps(pool[j][1]))
        c['case_id'] = 'RK-%03d' % n
        cases.append((pool[j][0], c))
    out = os.path.join(ROOT, 'testcases', 'borrowers.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        for _, c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    rows = [payoffs(c) for _, c in cases]
    sc = file_scores(rows)
    rep = dict(categories={k: sum(1 for cat, _ in cases if cat == k) for k in CATS},
               ladder_profit=sum(r[0] for r in rows), oracle_profit=sum(r[1] for r in rows),
               imitation_scores={k: round(v, 1) for k, v in sorted(sc.items(), key=lambda kv: kv[1])},
               caught_below_20=[k for k, v in sc.items() if v < 20 and k != 'our_policy'])
    ho = held_out_policies()
    L, O = rep['ladder_profit'], rep['oracle_profit']
    hs = {k: round(100 * min(1, max(0, (sum(outcome_ps03(fn(c), c['truth']) for _, c in cases) - L) / (O - L))), 1)
          for k, fn in ho.items()}
    rep['held_out'] = dict(n=len(hs), scored_zero=sum(v == 0 for v in hs.values()),
                           below_20=sum(v < 20 for v in hs.values()),
                           not_caught={k: v for k, v in hs.items() if v >= 20})
    with open(os.path.join(ROOT, 'report', 'adversarial_report.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=2)
    with open(os.path.join(ROOT, 'report', 'adversarial_categories.json'), 'w', encoding='utf-8') as f:
        json.dump({c['case_id']: cat for cat, c in cases}, f, indent=1)
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
