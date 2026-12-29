#!/usr/bin/env python3
"""Payoff dial: how the best safety haircut moves with the lender's margin-to-loss ratio.

    python tools/payoff_dial.py      # writes report/benchmark/payoff_dial.json and .md

The kit pays +5% of an offer that is accepted and repaid and -50% of one above capacity (ratio 0.10).
A real lender's ratio depends on its price, funding cost and recoveries. For each ratio we search the
haircut that maximises profit on the base and organiser-like worlds (5,000 held-out borrowers each),
holding every other layer fixed.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from generate import VARIANTS, generate  # noqa: E402
from policy.core import DEFAULT, decide  # noqa: E402

OUT = os.path.join(ROOT, 'report', 'benchmark')
HAIRCUTS = [round(x, 2) for x in np.arange(0.40, 1.01, 0.02)]
RATIOS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
LOSS = 0.5


def offers(cases, h):
    P = dict(DEFAULT, haircut=h, haircut_thin=min(1.0, h + 0.02))
    return [decide(c, P)[0] for c in cases]


def tally(cases, offs, margin, loss):
    profit = lent = bad = 0.0
    good = served = 0
    for c, o in zip(cases, offs):
        t = c['truth']
        cw = t['repays_up_to'] >= t['accepts_from']
        good += cw
        if o <= 0 or o < t['accepts_from']:
            continue
        lent += o
        if o <= t['repays_up_to']:
            profit += margin * o
            served += cw
        else:
            profit -= loss * o
            bad += loss * o
    return profit, bad / lent if lent else 0.0, served / good


def main():
    idx = {v: i for i, v in enumerate(VARIANTS)}
    worlds = {w: generate(w, 5000, seed=60606 + idx[w])[0] for w in ('base', 'organiser_like')}
    cache = {(w, h): offers(cs, h) for w, cs in worlds.items() for h in HAIRCUTS}
    rows = []
    for r in RATIOS:
        m = r * LOSS
        best = None
        for h in HAIRCUTS:
            vals = {w: tally(cs, cache[(w, h)], m, LOSS) for w, cs in worlds.items()}
            obj = 0.6 * vals['organiser_like'][0] + 0.4 * vals['base'][0]
            if best is None or obj > best[0]:
                best = (obj, h, vals)
        _, h, vals = best
        rows.append(dict(ratio=r, breakeven_conf=1 - r / (1 + r), best_haircut=h,
                         base_profit=vals['base'][0], base_loss=vals['base'][1], base_served=vals['base'][2],
                         org_served=vals['organiser_like'][2]))
        print(rows[-1], flush=True)
    with open(os.path.join(OUT, 'payoff_dial.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    md = ['# Payoff dial', '', 'Best haircut by margin-to-loss ratio (loss = 50% of the offer; margin = ratio x 50%). Other layers fixed. Base and organiser-like worlds, 5,000 borrowers each.', '',
          '| Margin : loss | Break-even confidence | Best haircut | Base loss, % lent | Creditworthy served (base) |', '| --- | --- | --- | --- | --- |']
    for x in rows:
        md.append('| %.2f | %.0f%% | %.2f | %.1f%% | %.0f%% |' % (x['ratio'], 100 * x['breakeven_conf'], x['best_haircut'], 100 * x['base_loss'], 100 * x['base_served']))
    with open(os.path.join(OUT, 'payoff_dial.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
