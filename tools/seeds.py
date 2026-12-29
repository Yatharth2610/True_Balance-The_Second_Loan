#!/usr/bin/env python3
"""Seed robustness: rerun the benchmark's weighted score on fresh worlds and fresh bandit training.

    python tools/seeds.py [n_seeds]     # writes report/benchmark/seeds.json and seeds.md

Each seed draws new 5,000-borrower worlds for all 9 generator variants and retrains both bandits,
so the spread covers sampling noise in the worlds and in the learner.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from benchmark import fill_pd, static_pd_tiers, static_tiers, train_bandits  # noqa: E402
from bfb_checker import ladder_ps03  # noqa: E402
from generate import VARIANTS, generate  # noqa: E402
from harness import evaluate  # noqa: E402
from policy.core import DEFAULT, decide  # noqa: E402

OUT = os.path.join(ROOT, 'report', 'benchmark')


def run(seed):
    bandits, _ = train_bandits(seed=seed + 10)
    pols = {'ladder': ladder_ps03, 'static_tiers': static_tiers, 'static_pd_tiers': static_pd_tiers,
            'bandit_thompson': bandits['thompson'].policy(), 'bandit_greedy': bandits['greedy'].policy(),
            'layered': lambda c: decide(c, DEFAULT)[0], 'decline_all': lambda c: 0}
    worlds = {v: generate(v, 5000, seed=900000 + 1000 * seed + i)[0] for i, v in enumerate(VARIANTS)}
    for cs in worlds.values():
        fill_pd(cs)
    gen = [v for v in VARIANTS if v != 'organiser_like']
    out = {}
    for name, fn in pols.items():
        r = {w: evaluate(cs, fn) for w, cs in worlds.items()}
        out[name] = dict(weighted=(36 * r['organiser_like']['score'] + 24 * np.mean([r[v]['score'] for v in gen])) / 60,
                         base_loss=r['base']['loss_rate'], base_profit=r['base']['profit_team'])
    return out


def main(n=8):
    runs = []
    for s in range(1, n + 1):
        runs.append(run(s))
        print('seed', s, {k: round(v['weighted'], 1) for k, v in runs[-1].items()}, flush=True)
    names = list(runs[0])
    summ = {k: dict(mean=float(np.mean([r[k]['weighted'] for r in runs])), sd=float(np.std([r[k]['weighted'] for r in runs], ddof=1)),
                    min=float(min(r[k]['weighted'] for r in runs)), max=float(max(r[k]['weighted'] for r in runs)),
                    base_loss=float(np.mean([r[k]['base_loss'] for r in runs]))) for k in names}
    others = [k for k in names if k != 'layered']
    gaps = [r['layered']['weighted'] - max(r[k]['weighted'] for k in others) for r in runs]
    wins = sum(g > 0 for g in gaps)
    gb = [r['layered']['weighted'] - r['bandit_greedy']['weighted'] for r in runs]
    gd = [r['layered']['weighted'] - r['decline_all']['weighted'] for r in runs]
    res = dict(n_seeds=n, summary=summ, gap_vs_best_other=gaps, wins=wins,
               gap_vs_greedy=dict(mean=float(np.mean(gb)), sd=float(np.std(gb, ddof=1))),
               gap_vs_decline=dict(mean=float(np.mean(gd)), sd=float(np.std(gd, ddof=1))), runs=runs)
    with open(os.path.join(OUT, 'seeds.json'), 'w') as f:
        json.dump(res, f, indent=1, default=float)
    md = ['# Seed robustness', '', '%d seeds; each draws new worlds (9 variants x 5,000) and retrains the bandits.' % n, '',
          '| Policy | Weighted, mean | SD | Range | Base-world loss |', '| --- | --- | --- | --- | --- |']
    for k in sorted(names, key=lambda k: -summ[k]['mean']):
        s = summ[k]
        md.append('| %s | %.1f | %.2f | %.1f to %.1f | %.1f%% |' % (k, s['mean'], s['sd'], s['min'], s['max'], 100 * s['base_loss']))
    md += ['', 'Layered beats every other policy in %d of %d seeds. Gap to the greedy bandit: %+.1f (SD %.2f); to declining everyone: %+.1f (SD %.2f).' % (
        wins, n, np.mean(gb), np.std(gb, ddof=1), np.mean(gd), np.std(gd, ddof=1))]
    with open(os.path.join(OUT, 'seeds.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
