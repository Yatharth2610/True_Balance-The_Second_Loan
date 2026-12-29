# Benchmark results

Scores are the kit formula (0 = ladder, 100 = perfect knowledge). Weighted = 36/60 organiser-like world + 24/60 mean of the other 8 worlds, mirroring the screening points. 5,000 held-out borrowers per world.

| Policy | Weighted | Organiser-like | Other worlds (mean) | Worst world | Base-world loss % of lent | Good borrowers served (base) | Organisers' sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ladder | 0.0 | 0.0 | 0.0 | 0.0 | 26.4% | 71% | 0.0 |
| static_tiers | 69.7 | 68.1 | 72.0 | 55.7 | 11.8% | 45% | 70.4 |
| static_pd_tiers (risk model) | 60.3 | 55.6 | 67.3 | 54.8 | 14.1% | 51% | 72.1 |
| bandit_thompson | 78.9 | 77.1 | 81.7 | 63.7 | 4.0% | 27% | 64.6 |
| bandit_greedy | 79.1 | 77.2 | 81.9 | 63.5 | 3.3% | 24% | 64.6 |
| layered (submitted) | 80.4 | 79.8 | 81.4 | 65.6 | 3.5% | 40% | 70.4 |
| decline_all | 78.7 | 76.5 | 82.1 | 62.5 | 0.0% | 0% | 64.6 |

## Ablation (remove one layer at a time)

| Variant | Weighted | Organiser-like | Other worlds | Base-world loss % | Good served (base) |
| --- | --- | --- | --- | --- | --- |
| layered (submitted) | 80.4 | 79.8 | 81.4 | 3.5% | 40% |
| - no hard rules | 80.4 | 79.8 | 81.4 | 3.5% | 40% |
| + decline every running loan (old rule) | 81.0 | 80.8 | 81.4 | 3.5% | 39% |
| - no lateness shrink | 77.2 | 77.6 | 76.5 | 8.8% | 47% |
| - no income ceiling | 69.4 | 67.0 | 73.1 | 11.4% | 42% |
| - no safety haircut | 61.4 | 71.2 | 46.8 | 18.1% | 71% |
| - single haircut 0.58 | 80.4 | 79.6 | 81.5 | 3.3% | 38% |
| + upsizing to 1.5x request | 80.4 | 80.0 | 81.1 | 3.6% | 40% |

## Borrower impact vs the ladder (base world, 5,000 borrowers)

| Policy | Approved | Over-extended (offer above capacity, accepted) | Creditworthy borrowers served | Credit to creditworthy borrowers (Rs lakh) | Newly served vs ladder | Lost vs ladder |
| --- | --- | --- | --- | --- | --- | --- |
| ladder | 5000 | 1624 (ladder 1624) | 2061 of 2893 | 323.8 (ladder 323.8) | 0 | 0 |
| static_tiers | 4168 | 181 (ladder 1624) | 1302 of 2893 | 175.4 (ladder 323.8) | 150 | 909 |
| static_pd_tiers (risk model) | 4693 | 401 (ladder 1624) | 1464 of 2893 | 183.8 (ladder 323.8) | 158 | 755 |
| bandit_thompson | 4321 | 49 (ladder 1624) | 778 of 2893 | 71.3 (ladder 323.8) | 68 | 1351 |
| bandit_greedy | 3916 | 43 (ladder 1624) | 703 of 2893 | 63.2 (ladder 323.8) | 59 | 1417 |
| layered (submitted) | 4834 | 84 (ladder 1624) | 1173 of 2893 | 137.3 (ladder 323.8) | 121 | 1009 |
| decline_all | 0 | 0 (ladder 1624) | 0 of 2893 | 0.0 (ladder 323.8) | 0 | 2061 |

## Static risk-based pricing (base world, held-out borrowers)

Fixed monthly rates per tier, set in advance. Break-even rate = cost of funds 1% + operating cost 0.5% + 2 x loss / (tenure + 1).
The kit's checker pays a flat 5% margin, so price does not enter the score.

| Tier | Who | Share | Rate charged (per month) | Loss, % of principal | Break-even rate (per month) |
| --- | --- | --- | --- | --- | --- |
| A | 2+ repaid loans, never late | 18% | 2.0% | 11.3% | 3.8% |
| B | one repaid loan, or up to 7 days late | 52% | 2.5% | 12.6% | 4.5% |
| C | 8-30 days late | 13% | 3.5% | 7.2% | 3.4% |
| D | write-off, running loan or 31+ days late: decline | 17% | declined | - | - |

## Churn: creditworthy borrowers who leave without a loan (base world)

| Policy | Declined | Offered less than they accept (walk away) | Churn, share of creditworthy |
| --- | --- | --- | --- |
| ladder | 0 | 273 | 9% |
| static_tiers | 269 | 1246 | 52% |
| static_pd_tiers (risk model) | 24 | 1246 | 44% |
| bandit_thompson | 243 | 1855 | 73% |
| bandit_greedy | 470 | 1706 | 75% |
| layered (submitted) | 6 | 1685 | 58% |
| decline_all | 2893 | 0 | 100% |

## Loss as % of money lent (accepted offers), every world, held-out borrowers

The brief's constraint is expected loss under 4% of principal lent.

| Policy | base | noisy | harsh | lenient | strict_accept | loose_accept | inflated_income | big_requests | organiser_like |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ladder | 26.4% | 25.6% | 41.8% | 15.7% | 25.9% | 27.2% | 27.8% | 30.4% | 20.0% |
| static_tiers | 11.8% | 16.6% | 26.6% | 8.5% | 12.7% | 12.4% | 11.7% | 13.9% | 9.3% |
| static_pd_tiers (risk model) | 14.1% | 16.7% | 31.7% | 8.4% | 14.9% | 15.4% | 15.8% | 17.4% | 15.1% |
| bandit_thompson | 4.0% | 7.6% | 16.0% | 2.4% | 2.2% | 5.6% | 3.3% | 5.2% | 3.6% |
| bandit_greedy | 3.3% | 7.3% | 13.8% | 2.6% | 2.1% | 5.4% | 3.1% | 5.7% | 3.4% |
| layered (submitted) | 3.5% | 7.9% | 19.1% | 1.8% | 3.6% | 3.6% | 4.7% | 6.4% | 1.7% |
| decline_all | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
