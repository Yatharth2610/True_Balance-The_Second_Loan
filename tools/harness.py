#!/usr/bin/env python3
"""Score policies on case files with the kit's own scoring function. Offline tool, not used by run.py."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from bfb_checker import ladder_ps03, outcome_ps03, score_ps03  # noqa: E402
from policy.core import DEFAULT, decide  # noqa: E402


def load(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def run_policy(cases, fn):
    out = []
    for c in cases:
        o = fn(c)
        out.append(dict(case_id=c['case_id'], offer_amount=o, reason_en='x', reason_hi='x'))
    return out


def evaluate(cases, fn):
    out = run_policy(cases, fn)
    s, d = score_ps03(cases, out)
    offers = {r['case_id']: r['offer_amount'] for r in out}
    lent = sum(offers.values())
    loss = sum(0.5 * offers[c['case_id']] for c in cases
               if offers[c['case_id']] >= c['truth']['accepts_from'] and offers[c['case_id']] > c['truth']['repays_up_to'])
    good = [c for c in cases if c['truth']['repays_up_to'] >= c['truth']['accepts_from']]
    served = sum(1 for c in good if c['truth']['accepts_from'] <= offers[c['case_id']] <= c['truth']['repays_up_to'])
    accepted_lent = sum(offers[c['case_id']] for c in cases if offers[c['case_id']] >= c['truth']['accepts_from'] > 0)
    d.update(score=round(s, 1), loss_rate=round(loss / accepted_lent, 4) if accepted_lent else 0.0,
             good_served=round(served / len(good), 3) if good else 0.0, n=len(cases))
    return d


POLICIES = {
    'ladder': ladder_ps03,
    'decline_all': lambda c: 0,
    'layered_v0': lambda c: decide(c, DEFAULT)[0],
}

if __name__ == '__main__':
    for path in sys.argv[1:]:
        cases = load(path)
        print('==', os.path.basename(path), len(cases))
        for name, fn in POLICIES.items():
            print('  %-12s %s' % (name, evaluate(cases, fn)))
