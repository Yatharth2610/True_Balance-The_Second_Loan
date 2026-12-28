#!/usr/bin/env python3
"""Try to break run.py: hostile encodings, mangled fields, a large file, another working directory.

    python tools/fuzz_run.py
Every check must hold: exit code 0, one row per readable case id, offer >= 0 and <= request,
tenure >= 1, both reasons non-empty, identical output on a second run, 100k cases well within 20 minutes.
"""
import copy
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from generate import generate  # noqa: E402

BAD_VALUES = [None, '', 'abc', -5, 0, 1e15, float('nan'), [], {}, True, '5000', 3.7, 'NaN', '2026-13-45']


def mutate(c, rng):
    c = copy.deepcopy(c)
    for _ in range(rng.randint(1, 4)):
        target = rng.choice(['profile', 'history', 'request', 'loan', 'drop'])
        if target == 'drop':
            c.pop(rng.choice(['profile', 'history', 'request']), None)
        elif target == 'loan' and isinstance(c.get('history'), list) and c['history']:
            l = rng.choice(c['history'])
            if isinstance(l, dict):
                l[rng.choice(['amount', 'tenure_months', 'disbursed_on', 'closed_on', 'max_days_late', 'status'])] = rng.choice(BAD_VALUES + ['CLOSED', 'defaulted'])
        elif target == 'history':
            c['history'] = rng.choice([None, [], 'x', [1, 2], c.get('history')])
        elif isinstance(c.get(target), dict):
            c[target][rng.choice(list(c[target]) + ['extra'])] = rng.choice(BAD_VALUES)
        else:
            c[target] = rng.choice(BAD_VALUES)
    return c


def write_jsonl(path, cases, bom=False, crlf=False):
    nl = '\r\n' if crlf else '\n'
    with open(path, 'w', encoding='utf-8-sig' if bom else 'utf-8', newline='') as f:
        for c in cases:
            f.write(json.dumps({k: v for k, v in c.items() if k != 'truth'}, ensure_ascii=False) + nl)


def run(inp, out, cwd):
    t = time.time()
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'run.py'), '--input', inp, '--output', out],
                       cwd=cwd, capture_output=True, text=True)
    return p, time.time() - t


def check(name, cases, out, fails, req_of):
    with open(out, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [str(c['case_id']) for c in cases]
    got = [r['case_id'] for r in rows]
    if got != ids:
        fails.append('%s: case ids in output differ from input (%d vs %d)' % (name, len(got), len(ids)))
    for r in rows:
        a, t = float(r['offer_amount']), float(r['offer_tenure_months'])
        if a < 0 or t < 1 or not r['reason_en'].strip() or not r['reason_hi'].strip():
            fails.append('%s %s: bad row %s' % (name, r['case_id'], r))
        q = req_of.get(r['case_id'])
        if q is not None and a > max(q, 0):
            fails.append('%s %s: offer %s above request %s' % (name, r['case_id'], a, q))


def main():
    rng = random.Random(20261225)
    work = tempfile.mkdtemp(prefix='fuzz-')
    fails = []
    good = generate('base', 2000, seed=4)[0]
    fuzzed = [mutate(c, rng) for c in good[:1500]] + good[1500:]
    for i, c in enumerate(fuzzed):
        c['case_id'] = 'F%05d' % i
    req_of = {}
    for c in fuzzed:
        q = c.get('request')
        if isinstance(q, dict) and isinstance(q.get('amount'), (int, float)) and not isinstance(q.get('amount'), bool):
            req_of[c['case_id']] = q['amount']

    for name, kw in [('plain', {}), ('bom+crlf', dict(bom=True, crlf=True))]:
        inp = os.path.join(work, name + ' in.jsonl')            # a space in the path on purpose
        out = os.path.join(work, 'new dir', name, 'offers.csv')  # output folder that does not exist yet
        write_jsonl(inp, fuzzed, **kw)
        p, sec = run(inp, out, cwd=tempfile.gettempdir())       # not the repo folder
        if p.returncode != 0:
            fails.append('%s: exit %d\n%s' % (name, p.returncode, p.stderr[-1500:]))
            continue
        check(name, fuzzed, out, fails, req_of)
        first = open(out, 'rb').read()
        run(inp, out, cwd=ROOT)
        if open(out, 'rb').read() != first:
            fails.append('%s: second run differs' % name)
        print('%-9s %d cases, %.1f s' % (name, len(fuzzed), sec))

    big = generate('base', 20000, seed=5)[0]
    big = [dict(c, case_id='B%06d' % (k * 20000 + i)) for k in range(5) for i, c in enumerate(big)]
    inp, out = os.path.join(work, 'big.jsonl'), os.path.join(work, 'big.csv')
    write_jsonl(inp, big)
    p, sec = run(inp, out, cwd=ROOT)
    if p.returncode != 0:
        fails.append('big: exit %d %s' % (p.returncode, p.stderr[-500:]))
    else:
        check('big', big, out, fails, {c['case_id']: c['request']['amount'] for c in big})
    print('big       %d cases, %.1f s (limit 1200 s)' % (len(big), sec))
    if sec > 120:
        fails.append('big: %.0f s is too slow' % sec)

    print('\n'.join(fails[:20]) if fails else 'fuzz: all checks passed')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
