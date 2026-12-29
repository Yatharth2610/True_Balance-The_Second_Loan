#!/usr/bin/env python3
"""Robustness and reason-quality tests. Run: python tools/test_policy.py  (exits non-zero on failure)."""
import csv
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy.core import DEFAULT, decide  # noqa: E402
from policy.explain import EN, HI, reasons  # noqa: E402

BANNED_EN = ['guarantee', 'guaranteed', 'will get', 'you will', 'legal action', 'police', 'court', 'failure', 'fail ',
             'blacklist', 'default', 'penalty', 'shame', 'warning', '!']
BANNED_HI = ['गारंटी', 'कानूनी', 'पुलिस', 'अदालत', 'ब्लैकलिस्ट', 'जुर्माना', 'चेतावनी', '!', 'ज़रूर मिलेगा']
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def sentences_en(t):
    return [x for x in re.split(r'(?<=[.?])\s+', t.strip()) if x]


def sentences_hi(t):
    return [x for x in re.split(r'(?<=[।?])\s*', t.strip()) if x]


# 1. every template renders to exactly 3 sentences, no banned words, amounts shown
f = dict(request=25000, recent_late=12)
for code in EN:
    check(code in HI, 'missing Hindi for %s' % code)
    en, hi = reasons(code, 18500 if not code.startswith('DECLINE') else 0, 6, f)
    check(len(sentences_en(en)) == 3, '%s EN has %d sentences: %s' % (code, len(sentences_en(en)), en))
    check(len(sentences_hi(hi)) == 3, '%s HI has %d sentences: %s' % (code, len(sentences_hi(hi)), hi))
    for w in BANNED_EN:
        check(w not in en.lower(), '%s EN contains banned "%s"' % (code, w))
    for w in BANNED_HI:
        check(w not in hi, '%s HI contains banned "%s"' % (code, w))
    for s in sentences_en(en):
        check(len(s.split()) <= 22, '%s EN sentence too long (%d words): %s' % (code, len(s.split()), s))
    if not code.startswith('DECLINE'):
        check('18,500' in en and '18,500' in hi, '%s does not state the offer amount' % code)

# 2. malformed and odd cases never crash, never offer more than requested
base = {'case_id': 'T', 'profile': {'age_band': '25-34', 'city_tier': 2, 'months_on_app': 10, 'declared_income': 25000},
        'history': [{'amount': 8000, 'tenure_months': 3, 'disbursed_on': '2025-01-01', 'closed_on': '2025-04-01',
                     'max_days_late': 0, 'status': 'closed'}],
        'request': {'amount': 12000, 'tenure_months': 6}}
odd = []
for mut in [
    lambda c: c['history'][0].update(status='CLOSED'),
    lambda c: c['history'][0].update(max_days_late=None),
    lambda c: c['history'][0].update(amount='8000'),
    lambda c: c['history'][0].update(disbursed_on=None),
    lambda c: c['history'].append({'amount': 5000, 'status': 'defaulted', 'max_days_late': 90}),
    lambda c: c['history'].append({'amount': 5000, 'status': 'active'}),
    lambda c: c.update(history=[]),
    lambda c: c.update(history=None),
    lambda c: c['history'][0].update(status='active'),
    lambda c: c['profile'].update(declared_income=None),
    lambda c: c['profile'].update(declared_income=-5),
    lambda c: c.pop('profile'),
    lambda c: c['request'].update(tenure_months=0),
    lambda c: c['request'].update(tenure_months=None),
    lambda c: c['request'].update(amount=0),
    lambda c: c['request'].update(amount='abc'),
    lambda c: c.pop('request'),
    lambda c: c['request'].update(amount=1e12),
]:
    c = json.loads(json.dumps(base))
    mut(c)
    odd.append(c)
for i, c in enumerate(odd):
    try:
        o, t, code, ff = decide(c, DEFAULT)
        en, hi = reasons(code, o, t, ff)
        req = (c.get('request') or {}).get('amount')
        reqv = float(req) if isinstance(req, (int, float)) else 0
        check(o >= 0 and (o == 0 or o <= reqv), 'odd case %d offered %s for request %s' % (i, o, req))
        check(isinstance(t, int) and t >= 1, 'odd case %d bad tenure %s' % (i, t))
        check(en and hi, 'odd case %d empty reason' % i)
    except Exception as e:  # noqa: BLE001
        fails.append('odd case %d crashed: %r' % (i, e))

# 3. end-to-end: run.py on a file with odd cases and a broken line still writes one row per readable case
with tempfile.TemporaryDirectory() as d:
    inp, out = os.path.join(d, 'in.jsonl'), os.path.join(d, 'out.csv')
    with open(inp, 'w', encoding='utf-8') as fh:
        for i, c in enumerate(odd):
            c['case_id'] = 'ODD-%02d' % i
            fh.write(json.dumps(c) + '\n')
        fh.write('{this is not json\n\n')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'run.py'), '--input', inp, '--output', out],
                       capture_output=True, text=True)
    check(r.returncode == 0, 'run.py failed on odd file: %s' % r.stderr[-500:])
    if r.returncode == 0:
        rows = list(csv.DictReader(open(out, encoding='utf-8')))
        check(len(rows) == len(odd), 'expected %d rows, got %d' % (len(odd), len(rows)))

# 4. rules the policy promises
d = json.loads(json.dumps(base))
d['history'].append({'amount': 9000, 'tenure_months': 3, 'disbursed_on': '2025-06-01', 'closed_on': None,
                     'max_days_late': 0, 'status': 'active'})
o_active = decide(d, DEFAULT)
check(o_active[2] in ('PARTIAL_ACTIVE', 'DECLINE_LIMIT', 'FULL'), 'on-time active loan should be sized, not hard-declined: %s' % o_active[2])
d2 = json.loads(json.dumps(base))
d2['history'].append({'amount': 9000, 'tenure_months': 3, 'disbursed_on': '2025-06-01', 'closed_on': None,
                      'max_days_late': 4, 'status': 'active'})
check(decide(d2, DEFAULT)[0] == 0 and decide(d2, DEFAULT)[2] == 'DECLINE_ACTIVE_LATE', 'late active loan must be declined')
d3 = json.loads(json.dumps(base))
check(decide(d, DEFAULT)[0] <= decide(d3, DEFAULT)[0], 'a running loan must never raise the offer')
d = json.loads(json.dumps(base))
d['request']['amount'] = 500000
check(decide(d, DEFAULT)[0] <= 500000, 'offer above request')

# 5. found in the full review (25 Dec)
rich = json.loads(json.dumps(base))
rich['profile']['declared_income'] = 500000
rich['request']['amount'] = 2300                     # small, odd request that is clearly safe
o = decide(rich, DEFAULT)
check(o[0] == 2300 and o[2] == 'FULL', 'a safe odd request must be met in full, not rounded down: %s' % (o[:3],))
zero = json.loads(json.dumps(base))
zero['profile']['declared_income'] = 0
check(decide(zero, DEFAULT)[2] == 'DECLINE_INCOME', 'declared income 0 must not get a loan (RBI 50% rule)')
en, hi = reasons('FULL', 9300, 6, dict(request=9300, recent_late=20))
check('well' not in en, 'FULL reason must not praise repayment that may have been late')

# 6. tenure rule (28 Dec): never changes the amount, never longer than asked, instalment within budget
from policy.core import instalment, band_of  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from generate import generate  # noqa: E402
for c in generate('base', 3000, seed=28)[0]:
    o, t, code, f = decide(c, DEFAULT)
    if o <= 0:
        continue
    asked = f['req_tenure']
    check(1 <= t <= asked, 'tenure %d outside 1..%d' % (t, asked))
    clean = band_of(f['recent_late']) == 0 and not f['active']
    if clean:
        planned = instalment(f['request'], asked, DEFAULT['monthly_rate'])
        room = DEFAULT['foir'] * f['income'] - f['active_instalment']
        h = DEFAULT['haircut'] if f['n_closed'] >= 2 else DEFAULT['haircut_thin']
        e = instalment(o, t, DEFAULT['monthly_rate'])
        floor_e = instalment(o, max(1, int(o // DEFAULT['min_instalment'])), DEFAULT['monthly_rate'])
        check(e <= max(planned, floor_e) + 1 and e <= max(h * room, floor_e) + 1,
              '%s instalment %.0f above budget (planned %.0f, room %.0f)' % (c['case_id'], e, planned, h * room))
    else:
        check(t == min(asked, max(1, int(o // DEFAULT['min_instalment']))), '%s: non-clean file must keep the tenure asked' % c['case_id'])
en, hi = reasons('PARTIAL_HISTORY', 1500, 1, dict(request=10000, recent_late=0))
check('1 month (one payment' in en and 'एक बार में' in hi, 'one-month wording: ' + en)

print('FAILED:\n  ' + '\n  '.join(fails) if fails else 'all policy and reason tests passed')
sys.exit(1 if fails else 0)
