# Stress test

Same borrowers, truth re-drawn by six rules we did not use anywhere else (alien worlds), plus the eight own worlds
and the organiser-like world. Kit score: 0 = ladder, 100 = perfect knowledge. 5,000 borrowers per world.

| Policy | Organiser-like | Own worlds (mean) | Alien worlds (mean) | Worst alien | Weighted (own) | Weighted (alien) |
| --- | --- | --- | --- | --- | --- | --- |
| decline_all | 76.5 | 82.0 | 66.5 | 25.7 | 78.7 | 72.5 |
| submitted (h 0.58/0.60) | 79.6 | 81.5 | 67.0 | 28.3 | 80.4 | 74.6 |
| haircut 0.50 | 79.1 | 82.4 | 67.3 | 27.5 | 80.4 | 74.4 |
| haircut 0.65 | 79.7 | 80.1 | 66.4 | 28.5 | 79.8 | 74.4 |
| haircut 0.70 | 80.1 | 78.3 | 64.9 | 27.1 | 79.4 | 74.0 |
| haircut 0.75 | 80.3 | 75.4 | 62.9 | 26.9 | 78.3 | 73.3 |
| haircut 0.80 | 80.3 | 71.9 | 60.2 | 26.2 | 76.9 | 72.3 |
| haircut 0.90 | 79.8 | 61.6 | 52.5 | 24.8 | 72.5 | 68.9 |

## Ceiling: how much score is left

A policy that knows each world's exact rules (but not the borrower's random draw) sets the ceiling.

| World | Decline all | Submitted | Ceiling |
| --- | --- | --- | --- |
| base | 84.1 | 85.1 | 85.4 |
| noisy | 79.3 | 76.1 | 79.8 |
| harsh | 95.7 | 87.3 | 95.9 |
| lenient | 65.5 | 68.0 | 70.2 |
| strict_accept | 83.7 | 84.5 | 84.6 |
| loose_accept | 84.6 | 85.3 | 86.0 |
| inflated_income | 85.2 | 84.2 | 86.0 |
| big_requests | 85.2 | 85.9 | 86.0 |
| organiser_like | 76.9 | 81.1 | 86.2 |
