#!/usr/bin/env python3
"""Reliability diagram and risk-quintile chart for the Layer 3 model (offline)."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'report', 'model')
bins = pd.read_csv(os.path.join(D, 'reliability_bins.csv'), index_col=[0, 1])
m = json.load(open(os.path.join(D, 'metrics.json')))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
lim = 0.035
ax[0].plot([0, lim * 100], [0, lim * 100], color='#9a9a9a', lw=1, ls='--', label='Perfect calibration')
for key, lab, col in [('raw', 'Raw model score', '#c97b4a'),
                      ('calibrated_train_sample', 'Isotonic, fitted on training years', '#8c8cc4'),
                      ('calibrated_recent', 'Isotonic, fitted on most recent year (used)', '#1d6f5a')]:
    g = bins.loc[key]
    ax[0].plot(g['p'] * 100, g['y'] * 100, marker='o', ms=4, lw=1.6, color=col, label=lab)
ax[0].set_xlim(0, lim * 100); ax[0].set_ylim(0, lim * 100)
ax[0].set_xlabel('Predicted default on next loan (%)'); ax[0].set_ylabel('Actual default (%)')
ax[0].set_title('Reliability on test years (10 equal-size bins)', fontsize=11)
ax[0].legend(fontsize=8, frameon=False, loc='upper left')
ax[0].text(0.98, 0.04, 'ECE %.2f pts (raw %.2f)\nBrier %.5f\nAUC %.3f' % (
    m['ece_test_calibrated_on_recent_window'] * 100, m['ece_test_raw'] * 100,
    m['brier_test_calibrated'], m['auc_test_raw_score']), transform=ax[0].transAxes, ha='right', va='bottom', fontsize=8)

q = m['test_default_by_relative_risk_quintile']
xs = [int(k) + 1 for k in q]
ys = [v['actual_default'] * 100 for v in q.values()]
ax[1].bar(xs, ys, color='#1d6f5a', width=0.6)
for x, y in zip(xs, ys):
    ax[1].text(x, y + 0.02, '%.2f%%' % y, ha='center', fontsize=8)
ax[1].axhline(m['default_rate_test'] * 100, color='#9a9a9a', ls='--', lw=1)
ax[1].text(0.6, m['default_rate_test'] * 100 + 0.02, 'test average %.2f%%' % (m['default_rate_test'] * 100), fontsize=8, color='#6a6a6a')
ax[1].set_xticks(xs, ['1\nlowest', '2', '3', '4', '5\nhighest'])
ax[1].set_xlabel('Relative-risk quintile (model risk / median)'); ax[1].set_ylabel('Actual default (%)')
ax[1].set_title('Ranking on test years', fontsize=11)
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(D, 'reliability.png'))
print('saved')
