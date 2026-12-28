"""Layer 3: calibrated probability of default on the next loan, trained offline on Home Credit.

The same feature definitions are used for training (from Home Credit loan sequences) and at run time
(from a borrower's input fields), so the model sees identical quantities in both places.
Model files live in models/ and are the only files run.py reads besides its input.
"""
import json
import os

import numpy as np

FEATURES = ['n_closed', 'worst_closed_late', 'last_closed_late', 'active', 'active_late',
            'req_over_largest', 'req_over_last', 'req_over_annual_income', 'tenure', 'age_mid']
# +1: risk may only rise with the feature, -1: only fall, 0: free
MONOTONE = [-1, 1, 1, 0, 1, 1, 1, 1, 0, 0]
AGE_MID = {'18-24': 21.0, '25-34': 29.5, '35-44': 39.5, '45-54': 49.5, '55+': 60.0}


def features_from_input(b):
    hist = b['history']
    closed = [l for l in hist if l['status'] == 'closed']
    active = [l for l in hist if l['status'] == 'active']
    last = max(closed, key=lambda l: l['disbursed_on'])
    largest = max(l['amount'] for l in closed)
    req = float(b['request']['amount'])
    inc = float(b['profile'].get('declared_income') or 0) * 12
    return [
        len(closed),
        max(l['max_days_late'] for l in closed),
        last['max_days_late'],
        1.0 if active else 0.0,
        1.0 if any(l['max_days_late'] > 0 for l in active) else 0.0,
        req / max(largest, 1),
        req / max(last['amount'], 1),
        req / inc if inc > 0 else np.nan,
        float(b['request']['tenure_months']),
        AGE_MID.get(b['profile'].get('age_band'), np.nan),
    ]


class RiskModel:
    def __init__(self, models_dir):
        import lightgbm as lgb
        self.booster = lgb.Booster(model_file=os.path.join(models_dir, 'risk_lgbm.txt'))
        with open(os.path.join(models_dir, 'risk_calibration.json'), encoding='utf-8') as f:
            cal = json.load(f)
        self.cx, self.cy = np.array(cal['x']), np.array(cal['y'])

    def predict(self, cases):
        if not cases:
            return np.array([])
        X = np.array([features_from_input(b) for b in cases], dtype=float)
        raw = self.booster.predict(X, num_threads=1)
        return np.interp(raw, self.cx, self.cy)
