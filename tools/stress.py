#!/usr/bin/env python3
"""Stress test: how the policy holds up when the truth is NOT written by our own generator.

The benchmark worlds share the policy's structure (capacity = largest repaid x growth, damped by lateness),
so they partly grade the policy against its own assumptions. Here the borrowers are the same, but the
truth (repays_up_to, accepts_from) is re-drawn by rules other teams might plausibly use.

    python tools/stress.py            # writes report/stress/results.json and results.md
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from bfb_checker import ladder_ps03, outcome_ps03, score_ps03  # noqa: E402
from generate import VARIANTS, generate  # noqa: E402
from generate import BASE  # noqa: E402
from policy.core import DEFAULT, annuity_factor, decide  # noqa: E402


def r500(x):
    return int(max(0, round(x / 500.0)) * 500)


def _hist(c):
    h = c['history']
    closed = [l for l in h if l['status'] == 'closed']
    return h, closed, sorted(h, key=lambda l: l['disbursed_on'])


def alien_truth(c, rng, kind):
    """Re-draw the truth for one borrower under an alternative rule."""
    h, closed, by_date = _hist(c)
    last = max(closed, key=lambda l: l['disbursed_on'])['amount']
    largest = max(l['amount'] for l in closed)
    req = c['request']['amount']
    ten = c['request']['tenure_months']
    inc = c['profile']['declared_income'] * math.exp(rng.normal(-0.05, 0.15))
    any_late = max(l['max_days_late'] for l in h)
    recent_late = max(l['max_days_late'] for l in by_date[-2:])
    active = [l for l in h if l['status'] == 'active']
    bad = any(l['status'] == 'written_off' for l in h)
    acc = r500(req * rng.uniform(0.5, 1.0))
    if kind == 'last_loan_anchor':          # capacity tied to the LAST closed loan (the ladder's anchor)
        cap = 2.0 * last * math.exp(rng.normal(0, 0.30)) * (0.5 if recent_late > 15 else 0.8 if recent_late > 0 else 1.0)
    elif kind == 'income_only':             # capacity from income alone, history ignored
        cap = 0.40 * inc * annuity_factor(0.03, ten) * math.exp(rng.normal(0, 0.30))
    elif kind == 'generous':                # most borrowers can repay the request; losses rare
        cap = 3.0 * largest * math.exp(rng.normal(0, 0.30)) * (0.6 if recent_late > 15 else 1.0)
        acc = r500(req * rng.uniform(0.7, 1.0))
    elif kind == 'any_late_strict':         # ANY lateness ever cuts capacity hard
        cap = (2.5 * largest if any_late == 0 else 0.6 * largest) * math.exp(rng.normal(0, 0.25))
    elif kind == 'high_accept':             # borrowers take only near-full offers
        cap = 2.2 * largest * math.exp(rng.normal(0, 0.30)) * (0.6 if recent_late > 7 else 1.0)
        acc = r500(req * rng.uniform(0.85, 1.0))
    elif kind == 'months_on_app':           # tenure on the app drives trust
        cap = largest * (1.2 + min(24, c['profile']['months_on_app']) / 12.0) * math.exp(rng.normal(0, 0.30))
    else:
        raise ValueError(kind)
    if active:
        cap *= 0.0 if active[0]['max_days_late'] > 0 else rng.uniform(0.3, 1.0)
    if bad:
        cap = 0.0
    cap = min(cap, 0.5 * inc * annuity_factor(0.03, ten)) if kind != 'income_only' else cap
    acc = min(max(500, acc), req)
    out = dict(c)
    out['truth'] = dict(repays_up_to=r500(cap), accepts_from=acc)
    return out


def bayes_offer(c, P, rng, S=400):
    """Best offer for a policy that knows the world's exact rules but not this borrower's random draw."""
    h=c['history']; closed=[l for l in h if l['status']=='closed']
    largest=max(l['amount'] for l in closed)
    bd=sorted(h,key=lambda l:l['disbursed_on'])
    w=max(l['max_days_late'] for l in bd[-2:])
    band=0 if w==0 else 1 if w<=7 else 2 if w<=15 else 3 if w<=30 else 4
    g=P['cap_center']*P['late_mult'][band]*(1+P['loans_bonus']*(len(closed)-1))
    cap=largest*g*np.exp(rng.normal(0,P['cap_sigma'],S))
    dec=c['profile']['declared_income']
    # posterior on true income: mostly declared/noise; with inflate_p chance it was inflated
    true=dec*np.exp(rng.normal(0,P['declared_noise'],S))
    infl=rng.random(S)<P['inflate_p']; true[infl]/=rng.uniform(*P['inflate_mult'],infl.sum())
    cap=np.minimum(cap,P['foir']*true*annuity_factor(P['monthly_rate'],c['request']['tenure_months']))
    act=[l for l in h if l['status']=='active']
    if act:
        if act[0]['max_days_late']>0: cap=np.where(rng.random(S)<P['active_late_zero_p'],0,cap*rng.uniform(*P['active_ontime_mult'],S))
        else: cap=cap*rng.uniform(*P['active_ontime_mult'],S)
    if any(l['status']=='written_off' for l in h): cap=np.where(rng.random(S)<0.85,0,cap*0.3)
    cap=np.where(rng.random(S)<P['shock_p'],0,cap)
    req=c['request']['amount']
    acc=np.minimum(np.maximum(500,np.round(req*rng.uniform(P['accept_lo'],P['accept_hi'],S)/500)*500),req)
    best,bx=0,0
    for x in np.arange(1000,req+1,500):
        a=acc<=x; ev=np.mean(np.where(a,np.where(cap>=x,0.05*x,-0.5*x),0))
        if ev>best: best,bx=ev,x
    return int(bx)



ALIENS = ['last_loan_anchor', 'income_only', 'generous', 'any_late_strict', 'high_accept', 'months_on_app']


def score(cases, fn):
    out = [dict(case_id=c['case_id'], offer_amount=fn(c), reason_en='x', reason_hi='x') for c in cases]
    s, d = score_ps03(cases, out)
    return round(s, 1)


def policy(**kw):
    P = dict(DEFAULT, **kw)
    return lambda c: decide(c, P)[0]


def main():
    base_cases = generate('base', 5000, seed=777001)[0]
    worlds = {v: generate(v, 5000, seed=777100 + i)[0] for i, v in enumerate(VARIANTS)}
    for j, k in enumerate(ALIENS):
        rng = np.random.default_rng(778000 + j)
        worlds['alien:' + k] = [alien_truth(c, rng, k) for c in base_cases]

    cands = {
        'decline_all': lambda c: 0,
        'submitted (h 0.58/0.60)': policy(),
    }
    for h in (0.50, 0.65, 0.70, 0.75, 0.80, 0.90):
        cands['haircut %.2f' % h] = policy(haircut=h, haircut_thin=h)

    res = {name: {w: score(cs, fn) for w, cs in worlds.items()} for name, fn in cands.items()}
    own = [w for w in worlds if not w.startswith('alien') and w != 'organiser_like']
    al = [w for w in worlds if w.startswith('alien')]
    summary = {}
    for name, r in res.items():
        summary[name] = dict(organiser_like=r['organiser_like'],
                             own_mean=round(np.mean([r[w] for w in own]), 1),
                             alien_mean=round(np.mean([r[w] for w in al]), 1),
                             alien_worst=min(r[w] for w in al),
                             weighted_own=round((36 * r['organiser_like'] + 24 * np.mean([r[w] for w in own])) / 60, 1),
                             weighted_alien=round((36 * r['organiser_like'] + 24 * np.mean([r[w] for w in al])) / 60, 1))
    # ceiling: a policy that knows each world's exact rules (2,000 borrowers per world)
    ceil = {}
    brng = np.random.default_rng(5)
    for i, v in enumerate(VARIANTS):
        P = dict(BASE, **VARIANTS[v])
        cs = generate(v, 2000, seed=779000 + i)[0]
        ceil[v] = dict(decline_all=score(cs, lambda c: 0), submitted=score(cs, policy()),
                       ceiling=score(cs, lambda c: bayes_offer(c, P, brng)))
    os.makedirs(os.path.join(ROOT, 'report', 'stress'), exist_ok=True)
    md = ['# Stress test', '',
          'Same borrowers, truth re-drawn by six rules we did not use anywhere else (alien worlds), plus the eight own worlds',
          'and the organiser-like world. Kit score: 0 = ladder, 100 = perfect knowledge. 5,000 borrowers per world.', '',
          '| Policy | Organiser-like | Own worlds (mean) | Alien worlds (mean) | Worst alien | Weighted (own) | Weighted (alien) |',
          '| --- | --- | --- | --- | --- | --- | --- |']
    for name, x in summary.items():
        md.append('| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |' % (name, x['organiser_like'], x['own_mean'], x['alien_mean'],
                  x['alien_worst'], x['weighted_own'], x['weighted_alien']))
    md += ['', '## Ceiling: how much score is left', '',
           'A policy that knows each world\'s exact rules (but not the borrower\'s random draw) sets the ceiling.', '',
           '| World | Decline all | Submitted | Ceiling |', '| --- | --- | --- | --- |']
    for v, x in ceil.items():
        md.append('| %s | %.1f | %.1f | %.1f |' % (v, x['decline_all'], x['submitted'], x['ceiling']))
    open(os.path.join(ROOT, 'report', 'stress', 'results.md'), 'w').write('\n'.join(md) + '\n')
    json.dump(dict(per_world=res, summary={k: {a: float(b) for a, b in v.items()} for k, v in summary.items()}, ceiling=ceil), open(os.path.join(ROOT, 'report', 'stress', 'results.json'), 'w'), indent=1)
    cols = list(worlds)
    print('%-26s' % 'policy' + ''.join('%9s' % w.replace('alien:', 'A:')[:9] for w in cols))
    for name, r in res.items():
        print('%-26s' % name + ''.join('%9.1f' % r[w] for w in cols))
    print()
    for name, s in summary.items():
        print('%-26s %s' % (name, s))


if __name__ == '__main__':
    main()
