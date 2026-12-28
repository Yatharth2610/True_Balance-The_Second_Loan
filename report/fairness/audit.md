# Fairness audit

Outcome: offer as a share of the request (0 = declined). Gaps are percentage points, women minus men, or region minus the reference region. Robust (HC1) 95% confidence intervals.

## A. Synthetic audit world (20,000 borrowers; women earn 20% less; North-East has more tier-3/4 cities)

| Group | Borrowers | Approval | Offer / request | Creditworthy served | Offer / capacity (creditworthy) | Over-extended (accepted) | Income ceiling binds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F | 3668 | 96.5% | 50.7% | 37.5% | 0.52 | 6.6% | 6.0% |
| M | 16332 | 97.0% | 51.8% | 40.5% | 0.52 | 7.3% | 3.9% |
| East | 3971 | 97.0% | 52.2% | 41.7% | 0.53 | 6.9% | 5.5% |
| North | 4003 | 97.0% | 51.3% | 39.0% | 0.52 | 6.2% | 3.8% |
| North-East | 3946 | 96.5% | 51.2% | 39.9% | 0.53 | 7.7% | 5.2% |
| South | 3968 | 97.0% | 52.0% | 40.1% | 0.52 | 7.1% | 3.8% |
| West | 4112 | 97.1% | 51.3% | 39.2% | 0.52 | 7.9% | 3.4% |

| Gap in offer / request | Raw | Controlling for true capacity, lateness, loans, active | Also controlling for city tier |
| --- | --- | --- | --- |
| female | -1.2 pts (95% CI -2.1 to -0.2) | -0.7 pts (95% CI -1.2 to -0.1) | -0.7 pts (95% CI -1.2 to -0.1) |
| region_North | +0.2 pts (95% CI -1.0 to +1.3) | -0.2 pts (95% CI -0.9 to +0.4) | -0.4 pts (95% CI -1.1 to +0.2) |
| region_South | +0.9 pts (95% CI -0.3 to +2.0) | -0.0 pts (95% CI -0.7 to +0.6) | -0.3 pts (95% CI -1.0 to +0.4) |
| region_East | +1.1 pts (95% CI -0.1 to +2.2) | +0.4 pts (95% CI -0.2 to +1.1) | +0.4 pts (95% CI -0.3 to +1.1) |
| region_West | +0.1 pts (95% CI -1.0 to +1.3) | -0.4 pts (95% CI -1.0 to +0.3) | -0.6 pts (95% CI -1.3 to +0.1) |

| Capacity band (creditworthy) | Women served | Men served |
| --- | --- | --- |
| Q1 lowest | 12.6% | 14.0% |
| Q2 | 19.6% | 21.8% |
| Q3 | 34.8% | 35.2% |
| Q4 | 45.5% | 51.4% |
| Q5 highest | 77.0% | 79.7% |

## B. Home Credit, real repeat loans (265,989 loans)

| Group | Loans | Approval | Offer / request | Offer / request among repaid | Actual default | Income ceiling binds |
| --- | --- | --- | --- | --- | --- | --- |
| F | 174447 | 84.3% | 32.8% | 32.8% | 1.26% | 69.9% |
| M | 91542 | 86.3% | 39.6% | 39.6% | 1.32% | 67.2% |
| region rating 1 | 22866 | 84.7% | 34.8% | 34.8% | 1.27% | 67.1% |
| region rating 2 | 202104 | 85.0% | 35.4% | 35.4% | 1.31% | 68.9% |
| region rating 3 | 41019 | 84.9% | 33.9% | 33.9% | 1.15% | 70.5% |

| Gap in offer / request | Raw | Controlling for actual default, model risk, lateness, loans, active |
| --- | --- | --- |
| female | -6.8 pts (95% CI -7.0 to -6.5) | -5.5 pts (95% CI -5.8 to -5.3) |
| region_rating_1 | -0.8 pts (95% CI -1.2 to -0.4) | -0.4 pts (95% CI -0.7 to -0.0) |
| region_rating_3 | -1.5 pts (95% CI -1.8 to -1.2) | -1.4 pts (95% CI -1.7 to -1.1) |

### Where the gender gap comes from (Home Credit, risk-controlled)

Risk only = controlling for actual default and model-predicted risk. Risk + inputs = also lateness band, closed-loan count and active-loan flag.

| Scenario | Raw gap | Risk only | Risk + policy inputs | Mean offer / request |
| --- | --- | --- | --- | --- |
| Home Credit loan sizes (as above) | -6.8 pts (95% CI -7.0 to -6.5) | -6.6 pts (95% CI -6.9 to -6.4) | -5.5 pts (95% CI -5.8 to -5.3) | 35.1% |
| True Balance-sized loans (submitted policy) | -2.5 pts (95% CI -2.8 to -2.2) | -2.2 pts (95% CI -2.5 to -1.9) | -0.3 pts (95% CI -0.6 to -0.1) | 62.6% |
| True Balance-sized, old rule: decline every running loan | -2.9 pts (95% CI -3.3 to -2.6) | -3.1 pts (95% CI -3.4 to -2.7) | -0.3 pts (95% CI -0.5 to -0.2) | 48.3% |
| True Balance-sized, no income ceiling | -2.2 pts (95% CI -2.5 to -1.9) | -1.9 pts (95% CI -2.2 to -1.6) | -0.1 pts (95% CI -0.3 to +0.1) | 62.9% |

### Within the same risk decile (True Balance-sized loans, submitted policy)

Deciles of model-predicted default (1 = safest). Offer / request by group inside each decile.

| Risk decile | Loans | Actual default | Women | Men | Women - men | Region 1 | Region 2 | Region 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 26599 | 0.23% | 84.2% | 83.5% | +0.8 pts | 83.1% | 84.1% | 83.9% |
| 2 | 26599 | 0.47% | 74.0% | 75.4% | -1.4 pts | 72.7% | 74.7% | 74.3% |
| 3 | 26599 | 0.53% | 70.0% | 72.2% | -2.2 pts | 68.4% | 71.2% | 69.6% |
| 4 | 26599 | 0.71% | 63.1% | 66.0% | -2.8 pts | 63.9% | 64.2% | 63.7% |
| 5 | 26599 | 0.92% | 66.6% | 70.1% | -3.5 pts | 67.2% | 67.8% | 68.3% |
| 6 | 26598 | 1.17% | 66.4% | 69.0% | -2.6 pts | 66.6% | 67.3% | 67.7% |
| 7 | 26599 | 1.32% | 59.6% | 61.2% | -1.7 pts | 59.5% | 60.0% | 61.3% |
| 8 | 26599 | 1.68% | 54.5% | 57.7% | -3.2 pts | 55.4% | 55.6% | 56.1% |
| 9 | 26599 | 2.31% | 49.1% | 50.7% | -1.6 pts | 47.4% | 49.9% | 49.4% |
| 10 | 26599 | 3.50% | 30.9% | 34.6% | -3.7 pts | 30.3% | 32.4% | 31.8% |

Decile-weighted gaps: women - men -2.2 pts; region 1 - region 2 -1.3 pts; region 3 - region 2 -0.1 pts.

### Do the penalised features predict default equally for women and men?

| Feature value | Women: loans | Women: default | Men: loans | Men: default |
| --- | --- | --- | --- | --- |
| Recent lateness: 0 days late | 104501 | 0.82% | 56832 | 0.88% |
| Recent lateness: 1-7 days | 35843 | 1.14% | 17657 | 1.13% |
| Recent lateness: 8-15 days | 14390 | 2.24% | 7442 | 2.34% |
| Recent lateness: 16-30 days | 13226 | 2.97% | 6679 | 3.11% |
| Recent lateness: 31+ days | 6487 | 3.53% | 2932 | 4.13% |
| No running loan | 109252 | 1.41% | 60112 | 1.44% |
| Running loan, late | 27448 | 1.83% | 12517 | 2.01% |
| Running loan, on time | 37747 | 0.42% | 18913 | 0.46% |

Proxy test (Home Credit): AUC for predicting a borrower is a woman from the policy inputs = 0.652; without income = 0.525 (0.5 = no information).
