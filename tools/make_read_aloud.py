#!/usr/bin/env python3
"""Write report/read_aloud_sheet.md (and its HTML source) from the live reason templates, so the sheet
always matches what run.py outputs. Then: bash tools/build_reports.sh"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy.explain import EN, reasons  # noqa: E402

EXAMPLES = [('FULL', 12000, 3, 12000, 0, 'Full amount approved'),
            ('PARTIAL_HISTORY', 6000, 6, 15000, 0, 'Smaller offer: short history'),
            ('PARTIAL_LATE', 4500, 4, 10000, 12, 'Smaller offer: recent late payment'),
            ('PARTIAL_INCOME', 8000, 6, 20000, 0, 'Smaller offer: income'),
            ('PARTIAL_ACTIVE', 3500, 6, 20000, 0, 'Smaller offer: a loan is still running'),
            ('DECLINE_ACTIVE_LATE', 0, 6, 15000, 9, 'Declined: running loan paid late'),
            ('DECLINE_ACTIVE', 0, 6, 15000, 0, 'Declined: running loan, too little room'),
            ('DECLINE_WRITTEN_OFF', 0, 6, 15000, 0, 'Declined: earlier loan not repaid'),
            ('DECLINE_INCOME', 0, 6, 15000, 0, 'Declined: income too low for the instalment'),
            ('DECLINE_LIMIT', 0, 6, 15000, 0, 'Declined: safe amount too small'),
            ('DECLINE_REVIEW', 0, 6, 15000, 0, 'Declined: details need a manual check')]
CSS = '''@page { size: A4; margin: 14mm 15mm; } body{font-size:10pt;line-height:1.45}
h1{font-size:17pt;margin:0 0 3mm} h2{font-size:11.5pt;margin:5mm 0 1.5mm;border-top:1.2px solid #1c1f24;padding-top:1.5mm;break-after:avoid}
p{margin:0 0 1.8mm} ol{margin:0 0 2mm;padding-left:6mm}
table{font-size:9pt;margin:1mm 0 2mm;break-inside:avoid;width:100%;border-collapse:collapse}
th{border-bottom:1px solid #1c1f24;padding:1mm 1.5mm;text-align:left;background:#f5f6f8}
td{border-bottom:0.6px solid #d9dce1;padding:2.6mm 1.5mm;height:7mm} strong{font-weight:600}'''
INTRO = ('For 3 people outside finance (hostel-mates, family). About 10 minutes each.',
         'How to run it.', 'Ask each person to read a reason aloud, in Hindi or English as they prefer, then answer three '
         'questions without looking back at the text. Note their answers and any word they stumble on.',
         ['What did the lender decide?', 'Why?', 'What would you do next?'],
         'Mark each reason: ✓ understood all three, ~ partly, ✗ not understood. Also note any word that felt confusing, rude or scary.')


def main():
    assert {e[0] for e in EXAMPLES} == set(EN)
    md = ['# Read-aloud test sheet', '', INTRO[0], '', '**%s** %s' % (INTRO[1], INTRO[2]), '']
    md += ['%d. %s' % (i, q) for i, q in enumerate(INTRO[3], 1)] + ['', INTRO[4], '']
    grid = '<table><tr><th>Reader</th><th>Decided?</th><th>Why?</th><th>Next step?</th><th>Words that confused</th></tr>' + \
        ''.join('<tr><td>%d</td><td></td><td></td><td></td><td></td></tr>' % r for r in (1, 2, 3)) + '</table>'
    html = ['<!DOCTYPE html><html><head><meta charset="utf-8"><link rel="stylesheet" href="style.css"><style>%s</style></head><body>' % CSS,
            '<h1>Read-aloud test sheet</h1><p>%s</p><p><strong>%s</strong> %s</p><ol>%s</ol><p>%s</p>'
            % (INTRO[0], INTRO[1], INTRO[2], ''.join('<li>%s</li>' % q for q in INTRO[3]), INTRO[4])]
    for i, (code, x, n, r, d, title) in enumerate(EXAMPLES, 1):
        en, hi = reasons(code, x, n, dict(request=r, recent_late=d))
        md += ['## %d. %s' % (i, title), '', '**English:** ' + en, '', '**हिंदी:** ' + hi, '',
               '| Reader | Decided? | Why? | Next step? | Words that confused |', '| --- | --- | --- | --- | --- |',
               '| 1 |  |  |  |  |', '| 2 |  |  |  |  |', '| 3 |  |  |  |  |', '']
        html.append('<h2>%d. %s</h2><p><strong>English:</strong> %s</p><p><strong>हिंदी:</strong> <span class="hi">%s</span></p>%s'
                    % (i, title, en, hi, grid))
    md += ['## After the test', '', 'Send the marked sheets or a photo. Any reason with a ✗, or a word flagged twice, gets rewritten.']
    html.append('<h2>After the test</h2><p>Send the marked sheets or a photo. Any reason with a ✗, or a word flagged twice, gets rewritten.</p></body></html>')
    open(os.path.join(ROOT, 'report', 'read_aloud_sheet.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    open(os.path.join(ROOT, 'report', 'src', 'read_aloud_sheet.html'), 'w', encoding='utf-8').write('\n'.join(html))
    print('wrote report/read_aloud_sheet.md and report/src/read_aloud_sheet.html')


if __name__ == '__main__':
    main()
