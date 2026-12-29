# PS-03 The Second Loan: a layered offer policy

Build for Billions AI Hackathon (True Balance × IIT Guwahati CCD). Solo entry.

```
python run.py --input borrowers.jsonl --output offers.csv
```

`run.py` reads only its input file. It needs no third-party packages, decides each borrower from that borrower's own fields, and gives identical output on every run.

## The policy

For each repeat borrower, it offers at most the requested amount. The steps:

| Step | What it does | Why |
| --- | --- | --- |
| 1. Hard rules | Decline a borrower with a written-off loan or a running loan that is paid late | Defaults rarely cure; early lateness rolls forward in Indian small-ticket loans |
| 2. Capacity estimate | Largest repaid loan × 2.0, × lateness factor (1.0 → 0.35 by days late), × (1 + 8% per extra repaid loan), × 0.6 if a loan is running on time; capped by the RBI 50%-of-income repayment ceiling | Repayment record sizes the loan; income only limits it |
| 3. Risk model | Calibrated Home Credit model, shipped in `models/`, **switched off** (`ml_beta = 0`) | Added no profit in simulation; see `report/model/model_card.md` |
| 4. Safety haircut | Offer 58% of the estimate (60% with one repaid loan) | A default costs 10× a good loan's margin, so offers sit low in the capacity range |
| 5. Decision | Offer the full request if safe, else the safe amount; decline if under ₹1,000. Tenure: clean files repay faster at their planned monthly budget; lateness or a running loan keeps the tenure asked | Offers above the request add nothing and conflict with RBI's rule against automatic limit increases |
| 6. Reasons | Three sentences in English and Hindi, chosen by the step that decided | No threats, no promises; each names one step the borrower controls |

All parameters live in `policy/core.py` (`DEFAULT`).

## Results (5,000 held-out synthetic borrowers per world)

| Policy | Weighted score | Organiser-like world | Base-world loss (% of lent) | Creditworthy served |
| --- | --- | --- | --- | --- |
| Ladder | 0.0 | 0.0 | 26.4% | 71% |
| Static risk tiers: pricing and sizing | 69.7 | 68.1 | 11.8% | 45% |
| Static tiers by risk-model PD | 60.3 | 55.6 | 14.1% | 51% |
| Contextual bandit (greedy) | 79.1 | 77.2 | 3.3% | 24% |
| **Layered (this entry)** | **80.4** | **79.8** | **3.5%** | 40% |

The 4% loss cap holds in five of nine worlds out of sample (not in the noisy, harsh, big-request and inflated-income worlds), and 58% of creditworthy borrowers churn against the ladder's 9%. Compared with the ladder, it gives 95% fewer borrowers a loan they cannot repay (84 vs 1,624 of 5,000). It came first in all 8 seed reruns (80.6 ± 0.3, `report/benchmark/seeds.md`); the 58% haircut is a dial set by the margin-to-loss ratio (`report/benchmark/payoff_dial.md`). In the base world it scores 85.1 against a ceiling of 85.4 for a policy that knows the world's exact rules (`report/stress/results.md`). Full tables: `report/benchmark/results.md`. Fairness audit: `report/fairness/audit.md`.

## Repository

| Path | Contents |
| --- | --- |
| `run.py`, `policy/` | The entry: `core.py` (decisions), `explain.py` (reasons), `risk.py` (Layer 3 model loader) |
| `models/` | Layer 3 LightGBM model and isotonic calibration (used only if switched on) |
| `testcases/` | 100 adversarial cases and their README |
| `report/` | `memo.pdf`, `deck.pdf`, `summary.md`, `video_script.md`, `read_aloud_sheet.pdf`; model card, benchmark, fairness audit, selection bias, adversarial report; `src/` holds the HTML, fonts and logo the memo and read-aloud sheet are built from; `deck.pdf` is rendered from the Claude Slides deck; `design/` holds the clickable wireframe sources and screenshots |
| `tools/generate.py` | Synthetic borrower generator with 9 worlds (plus an audit world) |
| `tools/benchmark.py`, `tools/seeds.py`, `tools/payoff_dial.py`, `tools/fairness_audit.py`, `tools/selection_bias.py`, `tools/adversarial.py` | Reproduce the benchmark, seed reruns, payoff dial, fairness audit, reject-inference study and test suite |
| `tools/train_risk.py`, `tools/plot_reliability.py`, `tools/tune_ml.py` | Train and evaluate the risk model |
| `tools/test_policy.py`, `tools/fuzz_run.py`, `tools/audit_outputs.py` | Policy and reason tests; hostile-input, large-file and determinism tests of `run.py`; row-by-row audit of real `offers.csv` files |
| `tools/stress.py` | Alien worlds (truth rules used nowhere else) and the ceiling each world allows |
| `tools/make_read_aloud.py` | Builds the read-aloud test sheet from the live reason templates |
| `tools/tune.py`, `tools/train_quantile.py`, `tools/explore_anchor.py` | Experiments behind design choices (rejected alternatives) |
| `tools/bfb_checker.py`, `tools/fixtures/sample.jsonl` | Kit checker and the kit's 5 sample cases |

## Reproduce

```
python tools/test_policy.py                   # tests
python tools/fuzz_run.py                      # malformed input, BOM, 100k cases, determinism
python tools/audit_outputs.py                 # every row: schema, request cap, 3+3 sentences, next step
python tools/bfb_checker.py --problem PS-03 --repo . --run
python tools/benchmark.py                     # benchmark, ablation, borrower impact
python tools/seeds.py                         # 8 seed reruns with fresh worlds and bandits
python tools/payoff_dial.py                   # best haircut by margin-to-loss ratio
python tools/adversarial.py                   # rebuilds testcases/borrowers.jsonl (seed 20261226)
python tools/stress.py                        # alien worlds and the ceiling
```

The risk model and fairness audit need Kaggle data, which is not in the repo:

```
# where the Kaggle Home Credit and Lending Club files are:
python tools/shrink_data.py                   # writes ps03_small/; copy its files to data/kaggle_small/
python tools/build_hc_sequences.py            # writes data/hc/seq.parquet (about 3 minutes)
python tools/train_risk.py && python tools/plot_reliability.py
python tools/fairness_audit.py
python tools/selection_bias.py                # Lending Club reject inference
python tools/make_read_aloud.py && bash tools/build_reports.sh                   # rebuilds memo.pdf and read_aloud_sheet.pdf (needs Chrome)
```

## Data

- **Synthetic borrowers:** generated by `tools/generate.py`. No real person's data.
- **[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)** and **[Lending Club](https://www.kaggle.com/datasets/wordsforthewise/lending-club):** anonymised public Kaggle datasets, used offline for training and auditing only. The organisers confirmed public anonymised data is allowed.
