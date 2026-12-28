# Selection bias and reject inference (Lending Club)

400,000 finished loans (Fully Paid vs Charged Off), overall bad rate 19.9%. Features shared with the rejected file: amount, debt-to-income, employment length, credit score.

## Part 1: ground-truth experiment

Old policy: approve if credit score >= 690 and debt-to-income <= 20%. It approves 31% of these loans. True bad rate: 13.2% among approved, 22.9% among declined.

| Method | Predicted bad rate, declined | Actual, declined | Gap (pts) | AUC, declined | AUC, everyone |
| --- | --- | --- | --- | --- | --- |
| Accepted loans only (no correction) | 18.6% | 22.9% | -4.3 | 0.595 | 0.623 |
| Parceling, k = 1.0 | 18.5% | 22.9% | -4.4 | 0.594 | 0.623 |
| Parceling, k = 1.5 | 26.7% | 22.9% | +3.8 | 0.602 | 0.629 |
| Parceling, k = 2.0 | 34.7% | 22.9% | +11.8 | 0.603 | 0.630 |
| Fuzzy augmentation | 18.6% | 22.9% | -4.3 | 0.595 | 0.623 |
| Reweighting by 1/P(approve) | 20.6% | 22.9% | -2.4 | 0.606 | 0.632 |
| Reference: model trained on everyone | 22.8% | 22.9% | -0.1 | 0.610 | 0.634 |

## Part 2: real rejected applicants (no outcomes)

400,000 rejected applications with a credit score (median 637, against 690 for accepted loans).

| Method | Predicted bad rate, rejected | Predicted bad rate, accepted |
| --- | --- | --- |
| Accepted loans only (no correction) | 38.4% | 19.9% |
| Parceling, k = 1.0 | 38.4% | 19.9% |
| Parceling, k = 1.5 | 54.1% | 22.5% |
| Parceling, k = 2.0 | 65.0% | 25.3% |
| Fuzzy augmentation | 38.4% | 19.9% |
| Reweighting by 1/P(approve) | 39.0% | 20.0% |
