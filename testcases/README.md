# Test cases: where the simple answer is nearly right

100 synthetic second-loan borrowers. No real person's data.

**One rule sets every truth.** Capacity is about twice the largest repaid loan, lower after lateness, and never above what declared income can service at a 50% repayment share (RBI ceiling). Home Credit backs this anchor: after a step-down, the largest repaid loan predicts default best. Borrowers accept 75–100% of their request. No date is after 1 Dec 2026.

**Why they are hard.** The ladder, min(request, 2 × last closed loan), earns ₹169,800 here against ₹235,725 for perfect knowledge, so beating it takes knowing capacity better. Each group tests one departure:

| Group | Cases | What fails |
|---|---|---|
| Full request is right | 18 | Cutting the request: the borrower walks away |
| Step-down history | 25 | Sizing on the last, smaller loan only |
| Cured lateness | 25 | Declining any lateness |
| High declared income | 9 | Trusting stated income |
| Strong record, modest request | 13 | Lending above the request |
| On-time running loan | 8 | Declining every active loan |
| Write-off or late running loan | 2 | Lending like the ladder |

**How they were chosen.** From 2,220 candidates we greedily picked 100 against 17 imitations: fixed cuts, income caps, loan multiples, upsizing, blanket declines and ladder variants. 15 score 0; the ladder with obvious decline rules scores 15; "2 × largest loan", the truth rule itself, scores 27. Of 63 held-out policies the selection never saw, 61 score 0 and all score under 20.

**Validity.** All cases pass `bfb_checker.py`. Our own policy earns ₹72,975 with no over-lending but scores 0: too cautious to beat the ladder here.

Reproduce: `python tools/adversarial.py` (seed 20261226).
