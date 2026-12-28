#!/usr/bin/env python3
"""Does the Layer 3 risk multiplier improve offers? Tune its strength on every generator world (offline)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from generate import VARIANTS, generate  # noqa: E402
from harness import evaluate, load  # noqa: E402
from policy.core import DEFAULT, decide  # noqa: E402
from policy.risk import RiskModel  # noqa: E402

rm = RiskModel(os.path.join(ROOT, 'models'))
import json  # noqa: E402
MED = json.load(open(os.path.join(ROOT, 'models', 'risk_calibration.json')))['median_pd_calib']

worlds = {v: generate(v, 3000, seed=777 + i)[0] for i, v in enumerate(VARIANTS)}
worlds['sample'] = load(os.path.join(ROOT, 'tools', 'fixtures', 'sample.jsonl'))
pd_of = {w: dict(zip([c['case_id'] for c in cs], rm.predict(cs))) for w, cs in worlds.items()}

for w, cs in list(worlds.items())[:3]:
    p = np.array(list(pd_of[w].values()))
    print('%-14s PD median %.4f  p10 %.4f  p90 %.4f  max %.4f' % (w, np.median(p), *np.percentile(p, [10, 90]), p.max()))


def mult(p, beta, lo, hi):
    return float(np.clip((p / MED) ** (-beta), lo, hi))


rows = []
for beta in [0.0, 0.1, 0.2, 0.3, 0.5]:
    for lo, hi in [(0.7, 1.0), (0.85, 1.0), (0.5, 1.0)]:
        if beta == 0 and (lo, hi) != (0.7, 1.0):
            continue
        sc = {}
        for w, cs in worlds.items():
            sc[w] = evaluate(cs, lambda c: decide(c, DEFAULT, mult(pd_of[w][c['case_id']], beta, lo, hi))[0])['score']
        oth = [sc[v] for v in VARIANTS if v != 'organiser_like']
        wt = (36 * sc['organiser_like'] + 24 * np.mean(oth)) / 60
        rows.append((wt, np.mean(oth), sc['organiser_like'], min(oth), sc['sample'], beta, lo, hi))
        print('beta %.1f clip %.1f-%.1f  weighted %.2f others %.2f organiser %.2f worst %.2f sample %.1f' % (beta, lo, hi, *rows[-1][:5]))
