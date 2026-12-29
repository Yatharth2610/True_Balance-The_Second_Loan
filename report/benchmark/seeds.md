# Seed robustness

8 seeds; each draws new worlds (9 variants x 5,000) and retrains the bandits.

| Policy | Weighted, mean | SD | Range | Base-world loss |
| --- | --- | --- | --- | --- |
| layered | 80.6 | 0.32 | 80.1 to 81.0 | 3.8% |
| bandit_greedy | 79.3 | 0.59 | 78.4 to 79.9 | 4.7% |
| bandit_thompson | 78.9 | 0.63 | 77.9 to 79.9 | 5.4% |
| decline_all | 78.9 | 0.38 | 78.4 to 79.5 | 0.0% |
| static_tiers | 71.1 | 1.39 | 69.4 to 73.9 | 11.3% |
| static_pd_tiers | 59.9 | 1.15 | 59.0 to 62.7 | 16.9% |
| ladder | 0.0 | 0.00 | 0.0 to 0.0 | 26.9% |

Layered beats every other policy in 8 of 8 seeds. Gap to the greedy bandit: +1.3 (SD 0.41); to declining everyone: +1.8 (SD 0.14).
