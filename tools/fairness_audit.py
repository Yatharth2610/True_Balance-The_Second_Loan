#!/usr/bin/env python3
"""Fairness audit of the submitted policy (offline tool).

Question (from the brief): do offers differ by gender or region once underlying credit risk is
controlled for? The policy never sees gender or region; the audit checks whether income, history or
city tier act as proxies.

A. Synthetic audit world (20,000 borrowers). Women declare 20% lower income (and truly earn 20% less);
   the North-East has more tier-3/4 cities. True capacity is known, so risk control is exact.
B. Home Credit, real data (repeat instalment loans of 1-12 months). The policy's rules are applied to
   each loan's history; risk is controlled with the actual outcome and the calibrated risk model.

    python tools/fairness_audit.py     # writes report/fairness/audit.json, audit.md, fairness_gaps.png
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from generate import generate  # noqa: E402
from policy.core import DEFAULT, annuity_factor, band_of, decide  # noqa: E402

OUT = os.path.join(ROOT, 'report', 'fairness')
os.makedirs(OUT, exist_ok=True)


def ols(y, X, names):
    """OLS with heteroskedasticity-robust (HC1) standard errors."""
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = (X * e[:, None] ** 2).T @ X
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(V))
    return {nm: dict(coef=float(b), se=float(s), lo=float(b - 1.96 * s), hi=float(b + 1.96 * s))
            for nm, b, s in zip(['const'] + names, beta, se)}


def group_table(d, col):
    g = d.groupby(col)
    cw = d[d.creditworthy]
    acc = d[d.accepted]
    t = pd.DataFrame({
        'n': g.size(),
        'approval_rate': g.approved.mean(),
        'mean_offer_to_request': g.offer_ratio.mean(),
        'creditworthy_served_rate': cw.groupby(col).served.mean(),
        'offer_to_capacity_creditworthy': cw.groupby(col).offer_to_cap.mean(),
        'overextension_rate_accepted': acc.groupby(col).overext.mean(),
        'income_ceiling_binding': g.income_bound.mean(),
    })
    return t.round(4)


# ---------------------------------------------------------------- A. synthetic audit world
def audit_synthetic(n=20000, seed=8080):
    cases, attrs = generate('audit', n, seed=seed)
    rows = []
    for c, a in zip(cases, attrs):
        o, ten, code, f = decide(c, DEFAULT)
        t = c['truth']
        C, A, R = t['repays_up_to'], t['accepts_from'], c['request']['amount']
        rows.append(dict(
            gender=a['gender'], region=a['region'], tier=c['profile']['city_tier'],
            offer=o, offer_ratio=o / R, approved=o > 0,
            accepted=o > 0 and o >= A, served=A <= o <= C, overext=o >= A and o > C and o > 0,
            creditworthy=C >= A and C > 0, offer_to_cap=(o / C) if C > 0 else np.nan,
            cap_ratio=C / R, income_bound=code == 'PARTIAL_INCOME',
            band=band_of(f.get('recent_late', 0)) if 'n_closed' in f else 0,
            n_closed=min(f.get('n_closed', 1), 3), active=float(f.get('active', False))))
    d = pd.DataFrame(rows)
    res = {'by_gender': group_table(d, 'gender').to_dict('index'),
           'by_region': group_table(d, 'region').to_dict('index')}

    # conditional gap: offer/request on group dummies + exact risk controls
    regions = ['North', 'South', 'East', 'West']                     # North-East is the reference
    X_ctrl = np.column_stack([np.log1p(d.cap_ratio.values), *[(d.band == b).values for b in range(1, 5)],
                              (d.n_closed == 2).values, (d.n_closed == 3).values, d.active.values])
    X_grp = np.column_stack([(d.gender == 'F').values, *[(d.region == r).values for r in regions]]).astype(float)
    names_g = ['female'] + ['region_' + r for r in regions]
    names_c = ['log_capacity_ratio', 'late_band_1', 'late_band_2', 'late_band_3', 'late_band_4',
               'closed_2', 'closed_3plus', 'active']
    y = d.offer_ratio.values
    raw = ols(y, X_grp, names_g)
    cond = ols(y, np.column_stack([X_grp, X_ctrl.astype(float)]), names_g + names_c)
    res['offer_ratio_gap_raw'] = {k: raw[k] for k in names_g}
    res['offer_ratio_gap_risk_controlled'] = {k: cond[k] for k in names_g}

    # does tier or income explain any raw gap? add income and tier as controls too
    X_more = np.column_stack([X_grp, X_ctrl.astype(float),
                              *[(d.tier == t).values for t in (2, 3, 4)]]).astype(float)
    tier_ctl = ols(y, X_more, names_g + names_c + ['tier_2', 'tier_3', 'tier_4'])
    res['offer_ratio_gap_risk_and_tier_controlled'] = {k: tier_ctl[k] for k in names_g}

    # equal opportunity within capacity bands: creditworthy served rate, women vs men
    cw = d[d.creditworthy].copy()
    cw['cap_band'] = pd.qcut(cw.cap_ratio, 5, labels=['Q1 lowest', 'Q2', 'Q3', 'Q4', 'Q5 highest'])
    eo = cw.groupby(['cap_band', 'gender'], observed=True).served.mean().unstack().round(4)
    res['served_rate_by_capacity_band'] = {str(k): v for k, v in eo.to_dict('index').items()}
    return res, d


# ---------------------------------------------------------------- B. Home Credit, real data
def hc_offers(s, req, scale=1.0, income_ceiling=True, decline_active=False):
    """Apply the policy's rules to Home Credit loan histories. scale rescales loan amounts so that the
    request-to-income ratio can match True Balance-sized loans."""
    P = DEFAULT
    recent = np.maximum(s.last_closed_late.values, np.where(s.n_active > 0, s.active_late.values, 0))
    bands = np.array([band_of(x) for x in recent])
    est = s.largest_repaid.values * scale * P['g0'] * np.array(P['late_mult'])[bands] * (1 + P['loans_bonus'] * (s.n_closed.values - 1))
    if not decline_active:   # mirror Layer 2 when active loans are not declined: lower growth factor
        est = np.where(s.n_active.values > 0, est * P['active_ontime_mult'], est)
    afford = P['foir'] * s.AMT_INCOME_TOTAL.values / 12 * np.array([annuity_factor(P['monthly_rate'], int(t)) for t in s.tenure])
    bound = afford < est
    if income_ceiling:
        est = np.minimum(est, afford)
    h = np.where(s.n_closed.values >= 2, P['haircut'], P['haircut_thin'])
    offer = np.minimum(req * scale, est * h)
    late_active = (s.n_active.values > 0) & (s.active_late.values > 0)
    off = np.where(late_active | ((s.n_active.values > 0) & decline_active), 0, offer)
    return off / (req * scale), bands, bound


def audit_home_credit():
    s = pd.read_parquet(os.path.join(ROOT, 'data', 'hc', 'seq.parquet'))
    a = pd.read_parquet(os.path.join(ROOT, 'data', 'kaggle_small', 'hc_application.parquet'))[['SK_ID_CURR', 'AMT_INCOME_TOTAL', 'CODE_GENDER',
                                                                     'REGION_RATING_CLIENT', 'DAYS_BIRTH']]
    s = s.merge(a, on='SK_ID_CURR', how='left')
    s = s[(s.tenure >= 1) & (s.tenure <= 12) & s.CODE_GENDER.isin(['F', 'M'])]
    n_before = len(s)
    s = s.dropna(subset=['AMT_INCOME_TOTAL', 'largest_repaid', 'last_amount', 'last_closed_late', 'prior_max_late', 'active_late',
                         'REGION_RATING_CLIENT', 'DAYS_BIRTH']).reset_index(drop=True)
    dropped = n_before - len(s)
    req = np.where(s.requested > 0, s.requested, s.amount)
    ratio, bands, bound = hc_offers(s, req, scale=1.0, decline_active=DEFAULT['decline_any_active'])
    income_bound = bound & ~((s.n_active.values > 0) & (s.active_late.values > 0))
    offer = ratio * req
    d = pd.DataFrame(dict(gender=s.CODE_GENDER.values, region=s.REGION_RATING_CLIENT.astype(int).values,
                          offer_ratio=offer / req, approved=offer > 0, bad=s.bad.astype(float).values,
                          income_bound=income_bound, n_closed=np.minimum(s.n_closed.values, 3),
                          band=bands, active=(s.n_active.values > 0).astype(float)))
    # model risk as an extra control
    from policy.risk import RiskModel
    import lightgbm as lgb  # noqa: F401
    rm = RiskModel(os.path.join(ROOT, 'models'))
    feats = np.column_stack([s.n_closed, s.prior_max_late, s.last_closed_late, (s.n_active > 0).astype(float),
                             (s.active_late > 0).astype(float), req / s.largest_repaid.clip(lower=1),
                             req / s.last_amount.clip(lower=1), req / s.AMT_INCOME_TOTAL, s.tenure,
                             np.select([(-s.DAYS_BIRTH / 365.25) < 25, (-s.DAYS_BIRTH / 365.25) < 35,
                                        (-s.DAYS_BIRTH / 365.25) < 45, (-s.DAYS_BIRTH / 365.25) < 55],
                                       [21.0, 29.5, 39.5, 49.5], 60.0)])
    pd_hat = np.interp(rm.booster.predict(feats, num_threads=2), rm.cx, rm.cy)
    d['log_pd'] = np.log(pd_hat)

    res = {}
    for col in ['gender', 'region']:
        t = d.groupby(col).agg(n=('bad', 'size'), approval_rate=('approved', 'mean'),
                               mean_offer_to_request=('offer_ratio', 'mean'), actual_default=('bad', 'mean'),
                               income_ceiling_binding=('income_bound', 'mean')).round(4)
        rep = d[d.bad == 0].groupby(col).offer_ratio.mean().round(4)
        t['offer_to_request_among_repaid'] = rep
        res['by_' + col] = {str(k): v for k, v in t.to_dict('index').items()}
    X_grp = np.column_stack([(d.gender == 'F').values, (d.region == 1).values, (d.region == 3).values]).astype(float)
    names_g = ['female', 'region_rating_1', 'region_rating_3']        # rating 2 is the reference
    X_ctrl = np.column_stack([d.bad.values, d.log_pd.values, *[(d.band == b).values for b in range(1, 5)],
                              (d.n_closed == 2).values, (d.n_closed == 3).values, d.active.values]).astype(float)
    names_c = ['actual_default', 'log_model_pd', 'late_band_1', 'late_band_2', 'late_band_3', 'late_band_4',
               'closed_2', 'closed_3plus', 'active']
    y = d.offer_ratio.values
    raw = ols(y, X_grp, names_g)
    cond = ols(y, np.column_stack([X_grp, X_ctrl]), names_g + names_c)
    res['offer_ratio_gap_raw'] = {k: raw[k] for k in names_g}
    res['offer_ratio_gap_risk_controlled'] = {k: cond[k] for k in names_g}

    # proxy test: how well do the policy's inputs predict gender?
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    recent = np.maximum(s.last_closed_late.values, np.where(s.n_active > 0, s.active_late.values, 0))
    Xp = np.column_stack([np.log1p(s.largest_repaid), s.n_closed, recent, (s.n_active > 0), np.log1p(req),
                          s.tenure, np.log1p(s.AMT_INCOME_TOTAL)]).astype(float)
    yp = (d.gender == 'F').values.astype(int)
    idx = np.arange(len(yp))
    tr, te = idx % 5 != 0, idx % 5 == 0
    lr = LogisticRegression(max_iter=2000).fit((Xp[tr] - Xp[tr].mean(0)) / Xp[tr].std(0), yp[tr])
    auc = roc_auc_score(yp[te], lr.predict_proba((Xp[te] - Xp[tr].mean(0)) / Xp[tr].std(0))[:, 1])
    auc_no_income = roc_auc_score(yp[te], LogisticRegression(max_iter=2000).fit(
        (Xp[tr][:, :-1] - Xp[tr][:, :-1].mean(0)) / Xp[tr][:, :-1].std(0), yp[tr]).predict_proba(
        (Xp[te][:, :-1] - Xp[tr][:, :-1].mean(0)) / Xp[tr][:, :-1].std(0))[:, 1])
    res['proxy_test_auc_predicting_female'] = {'all_policy_inputs': round(float(auc), 3),
                                               'without_income': round(float(auc_no_income), 3)}
    # sensitivity: product-scale loans, and the two rules that drive the gap
    cs, _ = generate('base', 20000, seed=3)
    ours = np.median([c['request']['amount'] / max(c['profile']['declared_income'], 1) for c in cs])
    scale = float(ours / np.median(req / (s.AMT_INCOME_TOTAL.values / 12)))
    Xc_base = np.column_stack([d.bad.values, d.log_pd.values, *[(d.band == b).values for b in range(1, 5)],
                               (d.n_closed == 2).values, (d.n_closed == 3).values]).astype(float)
    sens = {}
    for name, kw in [('Home Credit loan sizes (as above)', dict(scale=1.0)),
                     ('True Balance-sized loans (submitted policy)', dict(scale=scale)),
                     ('True Balance-sized, old rule: decline every running loan', dict(scale=scale, decline_active=True)),
                     ('True Balance-sized, no income ceiling', dict(scale=scale, income_ceiling=False))]:
        r, _, _ = hc_offers(s, req, **kw)
        rawg = ols(r, X_grp[:, :1], ['female'])['female']
        cg = ols(r, np.column_stack([X_grp, Xc_base, d.active.values]), names_g + ['c%d' % i for i in range(Xc_base.shape[1] + 1)])['female']
        rg = ols(r, np.column_stack([X_grp, d.bad.values, d.log_pd.values]), names_g + ['bad', 'log_pd'])['female']
        sens[name] = dict(raw=rawg, risk_only=rg, risk_controlled=cg, mean_offer_ratio=float(r.mean()))
    res['sensitivity_female_gap'] = sens
    # within the same risk decile (deciles of model-predicted default): offer / request by gender and region
    r_tb, _, _ = hc_offers(s, req, scale=scale)
    dd = pd.DataFrame({'r': r_tb, 'g': d.gender.values, 'reg': d.region.values, 'bad': d.bad.values,
                       'dec': pd.qcut(pd.Series(d.log_pd.values).rank(method='first'), 10, labels=False).values + 1})
    dec = {}
    for k, x in dd.groupby('dec'):
        m = x.groupby('g').r.mean()
        rg = x.groupby('reg').r.mean()
        dec[int(k)] = dict(n=int(len(x)), default=round(float(x.bad.mean()), 4), women=round(float(m.get('F', np.nan)), 4),
                           men=round(float(m.get('M', np.nan)), 4), gap_f_m=round(float(m.get('F', np.nan) - m.get('M', np.nan)), 4),
                           region_1=round(float(rg.get(1, np.nan)), 4), region_2=round(float(rg.get(2, np.nan)), 4),
                           region_3=round(float(rg.get(3, np.nan)), 4))
    w = np.array([v['n'] for v in dec.values()])
    res['within_risk_decile_true_balance_size'] = dec
    res['within_risk_decile_weighted_gap'] = {
        'female_minus_male': round(float(np.average([v['gap_f_m'] for v in dec.values()], weights=w)), 4),
        'region1_minus_region2': round(float(np.average([v['region_1'] - v['region_2'] for v in dec.values()], weights=w)), 4),
        'region3_minus_region2': round(float(np.average([v['region_3'] - v['region_2'] for v in dec.values()], weights=w)), 4)}
    # are the penalised features equally predictive for women and men?
    st = np.where(s.n_active.values == 0, 'no running loan',
                  np.where(s.active_late.values > 0, 'running loan, late', 'running loan, on time'))
    tb = pd.DataFrame({'band': d.band, 'state': st, 'g': d.gender, 'bad': d.bad})
    res['default_by_lateness_band_and_gender'] = {
        int(b): {g: dict(n=int(x.size), default=round(float(x.mean()), 4)) for g, x in grp.groupby('g').bad}
        for b, grp in tb.groupby('band')}
    res['default_by_running_loan_and_gender'] = {
        k: {g: dict(n=int(x.size), default=round(float(x.mean()), 4)) for g, x in grp.groupby('g').bad}
        for k, grp in tb.groupby('state')}
    res['product_scale_factor'] = round(scale, 4)
    res['n_loans'] = int(len(d))
    res['n_dropped_incomplete'] = int(dropped)
    return res


def fmt_gap(g):
    return '%+.1f pts (95%% CI %+.1f to %+.1f)' % (100 * g['coef'], 100 * g['lo'], 100 * g['hi'])


def main():
    syn, d = audit_synthetic()
    hc = audit_home_credit()
    out = {'synthetic_audit_world': syn, 'home_credit_real': hc}
    with open(os.path.join(OUT, 'audit.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=float)

    L = ['# Fairness audit', '',
         'Outcome: offer as a share of the request (0 = declined). Gaps are percentage points, women minus men, or region minus the reference region. Robust (HC1) 95% confidence intervals.', '',
         '## A. Synthetic audit world (20,000 borrowers; women earn 20% less; North-East has more tier-3/4 cities)', '',
         '| Group | Borrowers | Approval | Offer / request | Creditworthy served | Offer / capacity (creditworthy) | Over-extended (accepted) | Income ceiling binds |',
         '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for grp in ['by_gender', 'by_region']:
        for k, v in syn[grp].items():
            L.append('| %s | %d | %.1f%% | %.1f%% | %.1f%% | %.2f | %.1f%% | %.1f%% |' % (
                k, v['n'], 100 * v['approval_rate'], 100 * v['mean_offer_to_request'], 100 * v['creditworthy_served_rate'],
                v['offer_to_capacity_creditworthy'], 100 * v['overextension_rate_accepted'], 100 * v['income_ceiling_binding']))
    L += ['', '| Gap in offer / request | Raw | Controlling for true capacity, lateness, loans, active | Also controlling for city tier |', '| --- | --- | --- | --- |']
    for k in syn['offer_ratio_gap_raw']:
        L.append('| %s | %s | %s | %s |' % (k, fmt_gap(syn['offer_ratio_gap_raw'][k]), fmt_gap(syn['offer_ratio_gap_risk_controlled'][k]),
                                           fmt_gap(syn['offer_ratio_gap_risk_and_tier_controlled'][k])))
    L += ['', '| Capacity band (creditworthy) | Women served | Men served |', '| --- | --- | --- |']
    for k, v in syn['served_rate_by_capacity_band'].items():
        L.append('| %s | %.1f%% | %.1f%% |' % (k, 100 * v['F'], 100 * v['M']))
    L += ['', '## B. Home Credit, real repeat loans (%s loans)' % format(hc['n_loans'], ','), '',
          '| Group | Loans | Approval | Offer / request | Offer / request among repaid | Actual default | Income ceiling binds |',
          '| --- | --- | --- | --- | --- | --- | --- |']
    for grp in ['by_gender', 'by_region']:
        for k, v in hc[grp].items():
            label = ('region rating ' + k) if grp == 'by_region' else k
            L.append('| %s | %d | %.1f%% | %.1f%% | %.1f%% | %.2f%% | %.1f%% |' % (
                label, v['n'], 100 * v['approval_rate'], 100 * v['mean_offer_to_request'],
                100 * v['offer_to_request_among_repaid'], 100 * v['actual_default'], 100 * v['income_ceiling_binding']))
    L += ['', '| Gap in offer / request | Raw | Controlling for actual default, model risk, lateness, loans, active |', '| --- | --- | --- |']
    for k in hc['offer_ratio_gap_raw']:
        L.append('| %s | %s | %s |' % (k, fmt_gap(hc['offer_ratio_gap_raw'][k]), fmt_gap(hc['offer_ratio_gap_risk_controlled'][k])))
    L += ['', '### Where the gender gap comes from (Home Credit, risk-controlled)', '',
          'Risk only = controlling for actual default and model-predicted risk. Risk + inputs = also lateness band, closed-loan count and active-loan flag.', '',
          '| Scenario | Raw gap | Risk only | Risk + policy inputs | Mean offer / request |', '| --- | --- | --- | --- | --- |']
    for k, v in hc['sensitivity_female_gap'].items():
        L.append('| %s | %s | %s | %s | %.1f%% |' % (k, fmt_gap(v['raw']), fmt_gap(v['risk_only']), fmt_gap(v['risk_controlled']), 100 * v['mean_offer_ratio']))
    L += ['', '### Within the same risk decile (True Balance-sized loans, submitted policy)', '',
          'Deciles of model-predicted default (1 = safest). Offer / request by group inside each decile.', '',
          '| Risk decile | Loans | Actual default | Women | Men | Women - men | Region 1 | Region 2 | Region 3 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for k, v in hc['within_risk_decile_true_balance_size'].items():
        L.append('| %s | %d | %.2f%% | %.1f%% | %.1f%% | %+.1f pts | %.1f%% | %.1f%% | %.1f%% |' % (
            k, v['n'], 100 * v['default'], 100 * v['women'], 100 * v['men'], 100 * v['gap_f_m'],
            100 * v['region_1'], 100 * v['region_2'], 100 * v['region_3']))
    wg = hc['within_risk_decile_weighted_gap']
    L += ['', 'Decile-weighted gaps: women - men %+.1f pts; region 1 - region 2 %+.1f pts; region 3 - region 2 %+.1f pts.' % (
        100 * wg['female_minus_male'], 100 * wg['region1_minus_region2'], 100 * wg['region3_minus_region2'])]
    L += ['', '### Do the penalised features predict default equally for women and men?', '',
          '| Feature value | Women: loans | Women: default | Men: loans | Men: default |', '| --- | --- | --- | --- | --- |']
    bl = ['0 days late', '1-7 days', '8-15 days', '16-30 days', '31+ days']
    for b, v in hc['default_by_lateness_band_and_gender'].items():
        L.append('| Recent lateness: %s | %d | %.2f%% | %d | %.2f%% |' % (bl[int(b)], v['F']['n'], 100 * v['F']['default'], v['M']['n'], 100 * v['M']['default']))
    for k, v in hc['default_by_running_loan_and_gender'].items():
        L.append('| %s | %d | %.2f%% | %d | %.2f%% |' % (k[0].upper() + k[1:], v['F']['n'], 100 * v['F']['default'], v['M']['n'], 100 * v['M']['default']))
    L += ['', 'Proxy test (Home Credit): AUC for predicting a borrower is a woman from the policy inputs = %.3f; without income = %.3f (0.5 = no information).' % (
        hc['proxy_test_auc_predicting_female']['all_policy_inputs'], hc['proxy_test_auc_predicting_female']['without_income'])]
    with open(os.path.join(OUT, 'audit.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))

    # chart: raw vs risk-controlled gaps
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sens = hc['sensitivity_female_gap']
    rows = [('Women vs men\nsynthetic world', syn['offer_ratio_gap_raw']['female'], syn['offer_ratio_gap_risk_controlled']['female'], 1),
            ('North-East vs North\nsynthetic world', syn['offer_ratio_gap_raw']['region_North'], syn['offer_ratio_gap_risk_controlled']['region_North'], -1),
            ('Women vs men, Home Credit\nat its own loan sizes', sens['Home Credit loan sizes (as above)']['raw'], sens['Home Credit loan sizes (as above)']['risk_only'], 1),
            ('Women vs men, Home Credit, True\nBalance loan sizes, old rule', sens['True Balance-sized, old rule: decline every running loan']['raw'], sens['True Balance-sized, old rule: decline every running loan']['risk_only'], 1),
            ('Women vs men, Home Credit, True\nBalance loan sizes, submitted', sens['True Balance-sized loans (submitted policy)']['raw'], sens['True Balance-sized loans (submitted policy)']['risk_only'], 1)]
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    for i, (lab, rg, cg, sign) in enumerate(rows):
        for j, (gg, col, name) in enumerate([(rg, '#c97b4a', 'Raw gap'),
                                             (cg, '#1d6f5a', 'Risk-controlled gap (synthetic: true capacity; Home Credit: actual default + model risk)')]):
            c, lo, hi = sign * gg['coef'] * 100, sign * gg['lo'] * 100, sign * gg['hi'] * 100
            lo, hi = min(lo, hi), max(lo, hi)
            ax.errorbar(c, i + (j - 0.5) * 0.3, xerr=[[c - lo], [hi - c]], fmt='o', color=col, ms=5, capsize=3,
                        label=name if i == 0 else None)
    ax.axvline(0, color='#9a9a9a', lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Difference in offer as % of request (percentage points, 95% CI)')
    ax.set_title('Offer gaps before and after controlling for credit risk', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fairness_gaps.png'))


if __name__ == '__main__':
    main()
