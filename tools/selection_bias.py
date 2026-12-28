#!/usr/bin/env python3
"""Selection bias and reject inference on Lending Club (offline tool).

Problem: a lender only sees repayment for loans it approved (and the borrower took). A model trained on
those loans can misjudge the applicants it declined. Our policy creates the same blind spot.

Part 1, a ground-truth experiment on real outcomes. Among finished Lending Club loans, a stricter
"old policy" approves only part of them. A model trained on the approved part is checked on the part
it would have declined, whose true outcomes we know. Reject-inference methods are then judged by
whether they close that gap.
Part 2, real rejected applicants (no outcomes). The same methods estimate how risky Lending Club's
actual rejects were, showing how much the answer depends on the method's assumption.

Features are those shared by accepted and rejected files: amount, debt-to-income, employment length,
credit score.

    python tools/selection_bias.py     # writes report/selection_bias/results.json, results.md, chart
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'data', 'kaggle_small')
OUT = os.path.join(ROOT, 'report', 'selection_bias')
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(7)


def emp_years(s):
    s = s.astype(str)
    out = s.str.extract(r'(\d+)')[0].astype(float)
    out[s.str.contains('<')] = 0.5
    return out


def features(amount, dti, emp, score):
    return np.column_stack([np.log1p(amount), np.clip(dti, 0, 60), np.nan_to_num(emp, nan=0.0), score])


def fit(X, y, w=None):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(max_iter=1000, C=1.0).fit((X - mu) / sd, y, sample_weight=w)
    return lambda Z: m.predict_proba((Z - mu) / sd)[:, 1]


def summary(p, y=None):
    d = {'mean_predicted': float(np.mean(p))}
    if y is not None:
        d.update(actual=float(np.mean(y)), auc=float(roc_auc_score(y, p)),
                 gap_points=float(100 * (np.mean(p) - np.mean(y))))
    return d


def reject_inference(X_acc, y_acc, X_rej, X_all_for_weights=None, acc_mask=None):
    """Return dict of method -> scoring function."""
    kgb = fit(X_acc, y_acc)                                          # known good/bad only
    methods = {'Accepted loans only (no correction)': kgb}
    p_rej = kgb(X_rej)
    for k in (1.0, 1.5, 2.0):                                        # parceling with a prudence factor k
        y_inf = (RNG.random(len(X_rej)) < np.clip(k * p_rej, 0, 1)).astype(int)
        methods['Parceling, k = %.1f' % k] = fit(np.vstack([X_acc, X_rej]), np.concatenate([y_acc, y_inf]))
    # fuzzy augmentation: each reject counted as bad with weight k*p and good with weight 1-k*p (k = 1)
    Xf = np.vstack([X_acc, X_rej, X_rej])
    yf = np.concatenate([y_acc, np.ones(len(X_rej)), np.zeros(len(X_rej))])
    wf = np.concatenate([np.ones(len(X_acc)), p_rej, 1 - p_rej])
    methods['Fuzzy augmentation'] = fit(Xf, yf, wf)
    # reweighting: approved loans weighted by 1 / P(approved | x)
    Xw = np.vstack([X_acc, X_rej])
    a = np.concatenate([np.ones(len(X_acc)), np.zeros(len(X_rej))])
    pa = fit(Xw, a)(X_acc)
    methods['Reweighting by 1/P(approve)'] = fit(X_acc, y_acc, 1 / np.clip(pa, 0.05, 1))
    return methods


def main():
    acc = pd.read_parquet(os.path.join(SRC, 'lc_accepted.parquet'))
    acc = acc[acc.loan_status.isin(['Fully Paid', 'Charged Off', 'Default'])].dropna(subset=['fico_range_low', 'dti', 'loan_amnt'])
    acc = acc.sample(n=min(400000, len(acc)), random_state=1)
    y = acc.loan_status.isin(['Charged Off', 'Default']).astype(int).values
    X = features(acc.loan_amnt.values, acc.dti.values, emp_years(acc.emp_length).values, acc.fico_range_low.values)
    res = {'n_finished_loans_used': int(len(acc)), 'overall_bad_rate': float(y.mean())}

    # ---------------- Part 1: ground-truth experiment
    old_approve = (acc.fico_range_low.values >= 690) & (acc.dti.values <= 20)
    res['experiment'] = {'old_policy': 'approve if credit score >= 690 and debt-to-income <= 20%',
                         'approval_rate': float(old_approve.mean()),
                         'bad_rate_approved': float(y[old_approve].mean()),
                         'bad_rate_declined_true': float(y[~old_approve].mean())}
    methods = reject_inference(X[old_approve], y[old_approve], X[~old_approve])
    exp = {}
    for name, f in methods.items():
        exp[name] = {'declined_applicants': summary(f(X[~old_approve]), y[~old_approve]),
                     'all_applicants': summary(f(X), y)}
    oracle = fit(X, y)
    exp['Reference: model trained on everyone'] = {'declined_applicants': summary(oracle(X[~old_approve]), y[~old_approve]),
                                                   'all_applicants': summary(oracle(X), y)}
    res['experiment']['methods'] = exp

    # ---------------- Part 2: real rejected applicants
    rej = pd.read_parquet(os.path.join(SRC, 'lc_rejected_sample.parquet'))
    rej = rej.dropna(subset=['Risk_Score'])
    rej = rej[(rej['Risk_Score'] >= 300) & (rej['Risk_Score'] <= 850)]
    dti_r = pd.to_numeric(rej['Debt-To-Income Ratio'].astype(str).str.rstrip('%'), errors='coerce')
    rej = rej[dti_r.between(0, 100)]
    dti_r = dti_r[dti_r.between(0, 100)]
    rej = rej.sample(n=min(400000, len(rej)), random_state=2)
    dti_r = dti_r.loc[rej.index]
    Xr = features(rej['Amount Requested'].values, dti_r.values, emp_years(rej['Employment Length']).values, rej['Risk_Score'].values)
    methods_r = reject_inference(X, y, Xr)
    real = {name: {'rejected_mean_predicted_default': float(f(Xr).mean()),
                   'accepted_mean_predicted_default': float(f(X).mean())} for name, f in methods_r.items()}
    res['real_rejects'] = {'n_rejected_with_score': int(len(rej)),
                           'rejected_median_score': float(np.median(rej['Risk_Score'])),
                           'accepted_median_score': float(np.median(acc.fico_range_low)),
                           'methods': real}
    with open(os.path.join(OUT, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)

    E = res['experiment']
    L = ['# Selection bias and reject inference (Lending Club)', '',
         '%s finished loans (Fully Paid vs Charged Off), overall bad rate %.1f%%. Features shared with the rejected file: amount, debt-to-income, employment length, credit score.' % (format(len(acc), ','), 100 * y.mean()), '',
         '## Part 1: ground-truth experiment', '',
         'Old policy: %s. It approves %.0f%% of these loans. True bad rate: %.1f%% among approved, %.1f%% among declined.' % (
             E['old_policy'], 100 * E['approval_rate'], 100 * E['bad_rate_approved'], 100 * E['bad_rate_declined_true']), '',
         '| Method | Predicted bad rate, declined | Actual, declined | Gap (pts) | AUC, declined | AUC, everyone |', '| --- | --- | --- | --- | --- | --- |']
    for name, v in E['methods'].items():
        dd, aa = v['declined_applicants'], v['all_applicants']
        L.append('| %s | %.1f%% | %.1f%% | %+.1f | %.3f | %.3f |' % (name, 100 * dd['mean_predicted'], 100 * dd['actual'], dd['gap_points'], dd['auc'], aa['auc']))
    R = res['real_rejects']
    L += ['', '## Part 2: real rejected applicants (no outcomes)', '',
          '%s rejected applications with a credit score (median %d, against %d for accepted loans).' % (
              format(R['n_rejected_with_score'], ','), R['rejected_median_score'], R['accepted_median_score']), '',
          '| Method | Predicted bad rate, rejected | Predicted bad rate, accepted |', '| --- | --- | --- |']
    for name, v in R['methods'].items():
        L.append('| %s | %.1f%% | %.1f%% |' % (name, 100 * v['rejected_mean_predicted_default'], 100 * v['accepted_mean_predicted_default']))
    with open(os.path.join(OUT, 'results.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [n for n in E['methods'] if not n.startswith('Reference')]
    pred = [100 * E['methods'][n]['declined_applicants']['mean_predicted'] for n in names]
    actual = 100 * E['bad_rate_declined_true']
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    ax.barh(range(len(names)), pred, color=['#c97b4a'] + ['#1d6f5a'] * (len(names) - 1), height=0.6)
    ax.set_ylim(len(names) - 0.5, -0.9)
    ax.axvline(actual, color='#26215C', ls='--', lw=1.2)
    ax.text(actual + 0.3, -0.62, 'actual bad rate %.1f%%' % actual, fontsize=8, color='#26215C')
    for i, v in enumerate(pred):
        ax.text(v + 0.35 if (v > actual or actual - v > 3) else actual + 0.4, i, '%.1f%%' % v, va='center', fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8.5)
    ax.set_xlabel('Predicted bad rate among applicants the old policy declined (%)')
    ax.set_title('Can reject inference recover the declined applicants\' risk?', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'reject_inference.png'))


if __name__ == '__main__':
    main()
