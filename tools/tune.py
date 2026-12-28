#!/usr/bin/env python3
"""Grid-search the Layer 1-2-4 parameters across every generator variant (offline tool)."""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from generate import VARIANTS, generate  # noqa: E402
from harness import evaluate, load  # noqa: E402
from policy.core import DEFAULT, decide  # noqa: E402

N = int(os.environ.get('N', 1500))
worlds = {v: generate(v, N, seed=101)[0] for v in VARIANTS}
worlds['sample'] = load(os.path.join(HERE, 'fixtures', 'sample.jsonl'))


def late(s):
    return [1.0] + [max(0.05, 1 - s * k) for k in (0.15, 0.35, 0.5, 0.65)]


grid = dict(g0=[1.6, 2.0, 2.3], haircut=[0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0], late_s=[0.5, 1.0, 1.3],
            active_ontime_mult=[0.3, 0.6], income_weight=[1], foir=[0.5])
rows = []
for vals in itertools.product(*grid.values()):
    kv = dict(zip(grid, vals))
    P = dict(DEFAULT)
    P.update(g0=kv['g0'], haircut=kv['haircut'], late_mult=late(kv['late_s']), active_ontime_mult=kv['active_ontime_mult'],
             income_weight=kv['income_weight'], foir=kv['foir'])
    if kv['income_weight'] == 0 and kv['foir'] == 0.5:
        continue
    sc = {w: evaluate(cs, lambda c: decide(c, P)[0])['score'] for w, cs in worlds.items()}
    others = [sc[w] for w in VARIANTS if w != 'organiser_like']
    weighted = (36 * sc['organiser_like'] + 24 * sum(others) / len(others)) / 60
    rows.append((weighted, sum(others) / len(others), sc['organiser_like'], min(others), sc['sample'], kv, sc))
rows.sort(key=lambda r: -r[0])
for r in rows[:10]:
    print('weighted %.1f  others %.1f  organiser_like %.1f  worst %.1f  sample %.1f  %s' % r[:6])
print('\nbest per world:', {w: round(s, 1) for w, s in rows[0][6].items()})
