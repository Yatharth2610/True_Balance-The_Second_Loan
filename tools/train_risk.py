#!/usr/bin/env python3
"""Train, calibrate, evaluate and save the Layer 3 risk model on Home Credit (offline only).

Target (formal): for an approved loan k whose instalments were all due before the client's application
date, and which had at least one earlier loan fully closed before loan k's decision, y = 1 if any
instalment of loan k was paid more than 30 days after its due date, or if less than 90% of the
scheduled amount was paid. Features use only loans closed before loan k's decision date.

Scope: instalment loans of 1-12 months (True Balance's product range). Revolving credit (tenure 0) and
longer loans are excluded.

Split by decision date (days before the client's application; Home Credit has no calendar dates):
  train  decided more than 3 years before application
  calib  decided 3 to 2 years before   (isotonic calibration, the most recent pre-test window)
  test   decided in the last 2 years   (WINDOW=B shifts all three one year later, for comparison)
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from policy.risk import FEATURES, MONOTONE  # noqa: E402

SEQ = os.path.join(ROOT, 'data', 'hc', 'seq.parquet')                     # tools/build_hc_sequences.py
APP = os.path.join(ROOT, 'data', 'kaggle_small', 'hc_application.parquet')   # tools/shrink_data.py
OUT_MODELS = os.path.join(ROOT, 'models')
OUT_REPORT = os.path.join(ROOT, 'report', 'model')
os.makedirs(OUT_REPORT, exist_ok=True)


def age_mid(years):
    return np.select([years < 25, years < 35, years < 45, years < 55], [21.0, 29.5, 39.5, 49.5], 60.0)


def build():
    s = pd.read_parquet(SEQ)
    a = pd.read_parquet(APP)[['SK_ID_CURR', 'AMT_INCOME_TOTAL', 'DAYS_BIRTH', 'CODE_GENDER', 'REGION_RATING_CLIENT']]
    s = s.merge(a, on='SK_ID_CURR', how='left')
    s = s[(s.tenure >= 1) & (s.tenure <= 12)].reset_index(drop=True)
    req = np.where(s.requested > 0, s.requested, s.amount)
    years = -s.DAYS_BIRTH / 365.25 + s.decision_day / 365.25    # age at the loan's decision
    X = pd.DataFrame({
        'n_closed': s.n_closed,
        'worst_closed_late': s.prior_max_late,
        'last_closed_late': s.last_closed_late,
        'active': (s.n_active > 0).astype(float),
        'active_late': (s.active_late > 0).astype(float),
        'req_over_largest': req / s.largest_repaid.clip(lower=1),
        'req_over_last': req / s.last_amount.clip(lower=1),
        'req_over_annual_income': req / s.AMT_INCOME_TOTAL,
        'tenure': s.tenure,
        'age_mid': age_mid(years),
    })[FEATURES]
    return s, X


def ece(p, y, bins=10):
    d = pd.DataFrame({'p': p, 'y': y})
    d['bin'] = pd.qcut(d.p.rank(method='first'), bins, labels=False)
    g = d.groupby('bin').agg(p=('p', 'mean'), y=('y', 'mean'), n=('y', 'size'))
    return float((abs(g.p - g.y) * g.n).sum() / g.n.sum()), g


def main():
    s, X = build()
    y = s.bad.astype(int).values
    a_, b_ = (-1095, -730) if os.environ.get('WINDOW', 'A') == 'A' else (-730, -365)   # A is the reported split
    tr = (s.decision_day < a_).values
    ca = ((s.decision_day >= a_) & (s.decision_day < b_)).values
    te = (s.decision_day >= b_).values

    model = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=300,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=5.0,
        monotone_constraints=MONOTONE, deterministic=True, num_threads=2, random_state=0, verbose=-1)
    model.fit(X[tr], y[tr])
    raw = lambda m: model.predict_proba(X[m])[:, 1]  # noqa: E731

    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0005, y_max=0.5).fit(raw(ca), y[ca])
    iso_rand = IsotonicRegression(out_of_bounds='clip').fit(raw(tr)[::5], y[tr][::5])   # comparison only

    p_raw, p_cal, p_rand = raw(te), iso.predict(raw(te)), iso_rand.predict(raw(te))
    base_rate = y[ca].mean()
    m = {
        'n_train': int(tr.sum()), 'n_calib': int(ca.sum()), 'n_test': int(te.sum()),
        'default_rate_train': round(float(y[tr].mean()), 4), 'default_rate_calib': round(float(base_rate), 4),
        'default_rate_test': round(float(y[te].mean()), 4),
        'auc_test_raw_score': round(float(roc_auc_score(y[te], p_raw)), 4),
        'auc_test_calibrated': round(float(roc_auc_score(y[te], p_cal)), 4),
        'n_test_defaults': int(y[te].sum()),
        'brier_test_calibrated': round(float(brier_score_loss(y[te], p_cal)), 6),
        'brier_test_raw': round(float(brier_score_loss(y[te], p_raw)), 6),
        'brier_test_constant_rate': round(float(brier_score_loss(y[te], np.full(te.sum(), base_rate))), 6),
        'ece_test_calibrated_on_recent_window': round(ece(p_cal, y[te])[0], 5),
        'ece_test_calibrated_on_train_sample': round(ece(p_rand, y[te])[0], 5),
        'ece_test_raw': round(ece(p_raw, y[te])[0], 5),
        'mean_predicted_test': round(float(p_cal.mean()), 4),
        'share_test_above_breakeven_9.1pct': round(float((p_cal >= 0.091).mean()), 5),
    }
    imp = pd.Series(model.booster_.feature_importance('gain'), FEATURES)
    # relative risk (PD / median PD) is what the policy uses; check it ranks the same way on test
    med = float(np.median(iso.predict(raw(ca))))
    rel = p_cal / med
    q = pd.qcut(pd.Series(rel).rank(method='first'), 5, labels=False)
    m['median_pd_calib'] = round(med, 5)
    m['test_default_by_relative_risk_quintile'] = {
        int(k): {'mean_relative_risk': round(float(rel[q == k].mean()), 2), 'actual_default': round(float(y[te][q == k].mean()), 4)}
        for k in range(5)}
    m['feature_gain_share'] = {k: round(float(v), 3) for k, v in (imp / imp.sum()).sort_values(ascending=False).items()}

    # calibration by group (fairness evidence; gender and region never enter the model)
    grp = {}
    for col in ['CODE_GENDER', 'REGION_RATING_CLIENT']:
        g = pd.DataFrame({'g': s.loc[te, col].values, 'p': p_cal, 'y': y[te]}).groupby('g').agg(
            n=('y', 'size'), predicted=('p', 'mean'), actual=('y', 'mean'))
        g = g[g.n >= 1000]
        grp[col] = {str(k): {kk: (round(float(vv), 4) if kk != 'n' else int(vv)) for kk, vv in r.items()}
                    for k, r in g.iterrows()}
    m['calibration_by_group_test'] = grp

    # save model + calibration map
    os.makedirs(OUT_MODELS, exist_ok=True)
    model.booster_.save_model(os.path.join(OUT_MODELS, 'risk_lgbm.txt'))
    with open(os.path.join(OUT_MODELS, 'risk_calibration.json'), 'w', encoding='utf-8') as f:
        json.dump({'x': [float(v) for v in iso.X_thresholds_], 'y': [float(v) for v in iso.y_thresholds_],
                   'median_pd_calib': med,
                   'note': 'isotonic map from raw LightGBM score to probability; apply with linear interpolation'}, f)
    with open(os.path.join(OUT_REPORT, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(m, f, indent=2)
    _, rel_cal = ece(p_cal, y[te])
    _, rel_raw = ece(p_raw, y[te])
    _, rel_rand = ece(p_rand, y[te])
    pd.concat({'calibrated_recent': rel_cal, 'calibrated_train_sample': rel_rand, 'raw': rel_raw}).to_csv(
        os.path.join(OUT_REPORT, 'reliability_bins.csv'))
    print(json.dumps(m, indent=2))


if __name__ == '__main__':
    main()
