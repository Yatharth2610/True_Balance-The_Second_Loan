# Layer 3 risk model: model card

**What it predicts.** Probability that a repeat borrower's next loan goes bad. Bad means any instalment paid more than 30 days late, or less than 90% of the scheduled amount paid.

**Status in the submitted policy: trained, calibrated and shipped in `models/`, switched off (`ml_beta = 0`).** In simulation across 9 generator worlds, a down-only multiplier (strength 0.1–0.2) lowered the rules-weighted score by 0.04–0.13 points and the organiser-like world by 0.1–0.3. A two-way multiplier did worse. The organiser score is the tie-breaker, so the policy stays rule-based. Setting `ml_beta = 0.2` in `policy/core.py` turns it on (then add `lightgbm` and `numpy` to `requirements.txt`). It can then only lower an offer, never below 70% of the rule-based amount.

## Data and target
- Home Credit Default Risk (Kaggle, anonymised public data; organisers confirmed it is allowed). Tables: `previous_application`, `installments_payments`, `application_train`.
- Unit: an approved instalment loan of 1–12 months, with all instalments due before the client's application date, and at least one earlier loan fully closed before its decision. 311,132 such loans.
- Features use only loans closed before the loan's decision date, and nothing from the loan being predicted.
- **Leaks found in audit (25 Dec) and how far they were removed.** (1) The Kaggle extract keeps one lateness figure per earlier loan. For a loan still running at the decision, that figure can include instalments paid after the decision. "Active loan has lateness" now counts only loans with an instalment due before the decision; loans already in repayment can still carry some post-decision lateness. (2) Income comes from the client's later application, the only income Home Credit stores, so it can postdate the loan. (3) "Time" is days before each client's own application, not a shared calendar, so the split is out-of-time per client rather than for the whole portfolio. After the fix AUC moved 0.657 → 0.655 and calibration error 0.42 → 0.39 points.

## Features (identical code path at training and run time: `policy/risk.py`)
| Feature | Monotone constraint |
| --- | --- |
| Number of closed loans | risk falls |
| Worst days late on any closed loan | risk rises |
| Days late on the most recent closed loan | risk rises |
| Has an active loan | free |
| Active loan has lateness | risk rises |
| Request ÷ largest repaid loan | risk rises |
| Request ÷ last closed loan | risk rises |
| Request ÷ annual declared income | risk rises |
| Requested tenure | free |
| Age band midpoint | free |

Gender, region and city tier are never inputs.

## Split and calibration
Home Credit stores days relative to each client's application, not calendar dates. So the split uses decision day:
- train: more than 3 years before application (109,535 loans)
- calibration: 3 to 2 years (54,663)
- test: last 2 years (146,934 loans, 728 defaults)

The model is LightGBM with monotone constraints, deterministic. Isotonic calibration is fitted on the calibration window, the most recent data before the test years.

## Results on the test years
| Metric | Value |
| --- | --- |
| AUC (raw score) | 0.655 |
| Brier score | 0.00495 (constant-rate baseline 0.00495; raw model 0.00528) |
| Expected calibration error | 0.39 points (raw 1.35; isotonic fitted on training years 1.31) |
| Default, lowest to highest relative-risk quintile | 0.23%, 0.36%, 0.38%, 0.47%, 1.03% |
| Loans predicted above the 9.1% break-even | 0 |

![Reliability diagram](reliability.png)

## Limitations, stated plainly
- **Strong drift.** Default falls from 2.3% in training years to 1.0% in the calibration window and 0.5% in the test years. It falls within every tenure bucket, so it is not only a censoring artefact. Even calibrated on the most recent window, predictions run about 1.8× the actual level. The policy would therefore use risk relative to the median (PD ÷ 0.86%), where a level shift cancels.
- **Modest ranking.** AUC 0.66, with most of the signal in the top quintile. The Brier score does not beat a constant rate, because the level is off.
- **Group calibration differs.** Predicted risk is equal for women and men (0.92% vs 0.93%) but actual default is 0.45% vs 0.62%. Switched on, the model would over-penalise women relative to their real risk. This is a further reason it stays off.
- **Selection bias.** Outcomes exist only for loans Home Credit approved and the client took up. The dip in default at 60+ days late (2.3% vs 3.2% at 31–60) is the visible trace: very late payers were re-approved only when other signals were strong.
- **Transfer.** Home Credit is a different market and currency. Only ratio and count features are used, so no raw amounts transfer.

## Reproduce
```
python tools/train_risk.py        # trains, calibrates, writes models/ and report/model/metrics.json
python tools/plot_reliability.py  # writes report/model/reliability.png
python tools/tune_ml.py           # tests the multiplier on every generator world
```
Training needs the extracted Kaggle files in `data/kaggle_small/` (not committed to the repo). `run.py` needs only `models/`.
