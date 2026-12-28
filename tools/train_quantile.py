#!/usr/bin/env python3
"""Train a low-quantile capacity model on pooled generator variants and compare with the rule policy."""
import json
import os
import sys

import lightgbm as lgb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from generate import VARIANTS, generate  # noqa: E402
from harness import evaluate, load  # noqa: E402
from policy.core import DEFAULT, decide, features, round_down  # noqa: E402

FEATS = ['n_closed', 'largest_repaid', 'recent_late', 'last_closed_late', 'active', 'active_late',
         'active_instalment', 'income', 'request', 'req_tenure', 'written_off']


def X_of(cases):
    rows = []
    for c in cases:
        f = features(c)
        rows.append([float(f[k]) for k in FEATS])
    X = np.array(rows)
    # scale-free versions so the model transfers across ticket sizes
    lr = np.maximum(X[:, 1], 1)
    extra = np.column_stack([X[:, 8] / lr, X[:, 7] / lr, X[:, 6] / lr])
    return np.column_stack([X, extra])


def y_of(cases):
    lr = np.array([features(c)['largest_repaid'] for c in cases], float)
    return np.array([c['truth']['repays_up_to'] for c in cases], float) / lr


def train(alpha, n_per=6000, seed=7):
    tr = []
    for i, v in enumerate(VARIANTS):
        tr += generate(v, n_per, seed=seed + i)[0]
    X, y = X_of(tr), y_of(tr)
    m = lgb.LGBMRegressor(objective='quantile', alpha=alpha, n_estimators=300, learning_rate=0.05,
                          num_leaves=15, min_child_samples=100, deterministic=True, num_threads=1,
                          random_state=0, verbose=-1)
    m.fit(X, y)
    return m


def policy_q(m, k=1.0):
    def fn(c):
        P = DEFAULT
        off, ten, code, f = decide(c, P)
        if code.startswith('DECLINE_W') or code == 'DECLINE_ACTIVE_LATE':
            return 0
        q = m.predict(X_of([c]))[0] * f['largest_repaid'] * k
        o = round_down(min(f['request'], q))
        return o if o >= 1000 else 0
    return fn


if __name__ == '__main__':
    tests = {v: generate(v, 3000, seed=900 + i)[0] for i, v in enumerate(VARIANTS)}
    tests['sample'] = load(os.path.join(ROOT, 'tools', 'fixtures', 'sample.jsonl'))
    for alpha in [0.02, 0.05, 0.10]:
        m = train(alpha)
        for k in [0.9, 1.0]:
            sc = {w: evaluate(cs, policy_q(m, k))['score'] for w, cs in tests.items()}
            gen = [sc[v] for v in VARIANTS]
            print('alpha %.2f k %.1f  mean %.1f worst %.1f  %s' % (alpha, k, np.mean(gen), min(gen),
                  {w: round(s, 1) for w, s in sc.items()}))
