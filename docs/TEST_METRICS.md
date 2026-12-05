# Test metrics you can read without running code

These numbers are copied from the local files `artifacts/fairness_report.json` and `artifacts/model_metrics.json`. Both say the metrics are from the held-out test set only. The fairness file is timestamped `2026-09-02T08:14:26.641579 UTC`. The split is a grouped shuffle by machine UDI, test size 0.2, random state 42: 8,000 train runs and 2,000 test runs.

`artifacts/` is gitignored. `artifacts/evidence-pack.json` is not in this working tree, so this page is the committed copy of that local run. It is not a screenshot, and it is not a page from `compliance_report.pdf`. That PDF is produced by `make_compliance_report.py` and is not stored in the repository.

## What to read first

On this test split, 61 of 2,000 runs failed (47 type L, 8 type M, 6 type H). A model that always says "no failure" is already 96.95% accurate. The stored test accuracy is 98.15%. Accuracy is not the headline.

False-negative rate is the share of real failures the model missed.

| Machine type | Test runs | Real failures | Missed failures | False-negative rate |
| --- | ---: | ---: | ---: | ---: |
| L | 1,224 | 47 | 6 | 12.77% |
| M | 575 | 8 | 2 | 25.00% |
| H | 201 | 6 | 1 | 16.67% |

Type M has the highest missed-failure rate on this split.

Other stored test-set figures, from the same fairness file: precision 65.00%, recall 85.25%, F1 73.76%.

## Not in this pack

PR-AUC, Brier score, and expected calibration error were not computed for this Random Forest run. They are not quoted here. The probability-calibration check, for logistic regression rather than this Random Forest, is the Stanford Probability for AI page linked from the model section of the README.
