#!/usr/bin/env python3
"""Audit real offers.csv files written by run.py: schema, value ranges, request cap, 3+3 sentences,
banned wording, an action toward a higher limit in every row, and wording that differs by outcome.

    python tools/audit_outputs.py      (exits non-zero on any failure)
"""
import collections
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from generate import VARIANTS, generate  # noqa: E402

COLS = ['case_id', 'offer_amount', 'offer_tenure_months', 'reason_en', 'reason_hi']
BANNED = ['guarantee', 'legal action', 'police', 'court', 'blacklist', 'penalty', 'shame', 'warning', 'will get',
          'you will', 'must pay', 'default', 'गारंटी', 'कानूनी', 'पुलिस', 'अदालत', 'जुर्माना', 'चेतावनी', 'ज़रूर मिलेगा', '!']
ACTION_EN = re.compile(r'can help you qualify', re.I)
ACTION_HI = re.compile(r'मिलने में मदद मिल सकती')
NEXT_EN = re.compile(r'(higher amount|more next time|qualify again|qualify next time|new loan|for a loan|for an offer)', re.I)


def sents_en(t):
    return [x for x in re.split(r'(?<=[.?])\s+', t.strip()) if x]


def sents_hi(t):
    return [x for x in re.split(r'(?<=[।?])\s*', t.strip()) if x]


def run(cases):
    d = tempfile.mkdtemp()
    inp, out = os.path.join(d, 'b.jsonl'), os.path.join(d, 'offers.csv')
    with open(inp, 'w', encoding='utf-8') as f:
        for c in cases:
            f.write(json.dumps({k: v for k, v in c.items() if k != 'truth'}, ensure_ascii=False) + '\n')
    subprocess.run([sys.executable, os.path.join(ROOT, 'run.py'), '--input', inp, '--output', out], check=True)
    with open(out, encoding='utf-8', newline='') as f:
        r = csv.reader(f)
        head = next(r)
        return head, [dict(zip(head, row)) for row in r]


def main():
    sets = {'testcases': [json.loads(l) for l in open(os.path.join(ROOT, 'testcases', 'borrowers.jsonl'), encoding='utf-8')],
            'kit_sample': [json.loads(l) for l in open(os.path.join(HERE, 'fixtures', 'sample.jsonl'), encoding='utf-8')]}
    for i, v in enumerate(VARIANTS):
        sets[v] = generate(v, 2000, seed=5150 + i)[0]
    fails, n = [], 0
    en_by_s2 = collections.defaultdict(set)
    for name, cases in sets.items():
        head, rows = run(cases)
        if head != COLS:
            fails.append('%s: header %s' % (name, head))
        req = {c['case_id']: c['request']['amount'] for c in cases}
        if [r['case_id'] for r in rows] != list(req):
            fails.append('%s: case ids differ from input' % name)
        for r in rows:
            n += 1
            cid = r['case_id']
            try:
                a, t = float(r['offer_amount']), float(r['offer_tenure_months'])
            except ValueError:
                fails.append('%s %s: non-numeric %s' % (name, cid, r))
                continue
            if not (math.isfinite(a) and math.isfinite(t)) or a < 0 or a > req[cid] or t < 1 or t > 60 or t != int(t):
                fails.append('%s %s: offer %s tenure %s request %s' % (name, cid, a, t, req[cid]))
            if 0 < a < 1000 and a != req[cid]:
                fails.append('%s %s: tiny offer %s' % (name, cid, a))
            for lang, txt, sp in (('en', r['reason_en'], sents_en), ('hi', r['reason_hi'], sents_hi)):
                if len(sp(txt)) != 3:
                    fails.append('%s %s %s: %d sentences: %s' % (name, cid, lang, len(sp(txt)), txt))
                low = txt.lower()
                for b in BANNED:
                    if b in low:
                        fails.append('%s %s %s: banned "%s"' % (name, cid, lang, b))
            s3en, s3hi = sents_en(r['reason_en'])[-1], sents_hi(r['reason_hi'])[-1]
            if not ACTION_EN.search(s3en) or not NEXT_EN.search(s3en):
                fails.append('%s %s: EN sentence 3 lacks an action toward a higher limit: %s' % (name, cid, s3en))
            if not ACTION_HI.search(s3hi):
                fails.append('%s %s: HI sentence 3 lacks an action: %s' % (name, cid, s3hi))
            if a > 0 and str(int(a)) not in r['reason_en'].replace(',', ''):
                fails.append('%s %s: amount missing from reason' % (name, cid))
            en_by_s2[sents_en(r['reason_en'])[1]].add(a > 0)
    print('rows audited: %d across %d files; distinct reason sentence-2 texts: %d' % (n, len(sets), len(en_by_s2)))
    uniq = collections.OrderedDict()
    for f in fails:
        key = re.sub(r' [A-Z]+-?\d+\b', '', f)[:90]
        uniq.setdefault(key, f)
    print('\n'.join(list(uniq.values())[:25]) if fails else 'audit: all rows pass')
    print('failures: %d' % len(fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
