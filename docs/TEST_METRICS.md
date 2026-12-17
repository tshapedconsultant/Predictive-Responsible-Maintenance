# Test metrics you can read without running code

These numbers are copied from the local files `artifacts/fairness_report.json` and `artifacts/model_metrics.json`. Both say the metrics are from the held-out test set only. The fairness file is timestamped `2026-09-02T08:14:26.641579 UTC`. The split described there is a grouped shuffle by machine UDI, test size 0.2, random state 42: 8,000 train runs and 2,000 test runs.

Those JSON files do not store a git SHA or a hash of the model file. This page is not pinned to the current commit, and GitHub Actions does not regenerate it. `artifacts/` is gitignored, so the evidence pack from Actions usually does not contain these scores.

L, M, and H are product subgroups, not demographic groups. The rates below are missed failures within each product type.

This snapshot is the forest on the grouped 8,000 / 2,000 split. The logistic study on the Stanford Probability for AI (PAI) showcase, [When can a failure probability stop the line?](https://pai.stanford.edu/showcase), uses 6,000 / 2,000 / 2,000, four inputs, and log10 likelihood. Its counts are in the README section "Probability for AI (PAI)". A later calibration check of this forest, on the 8,000 / 2,000 split only, is in [RF_CALIBRATION.md](RF_CALIBRATION.md).

## What to read first

On this test split, 61 of 2,000 runs failed (47 type L, 8 type M, 6 type H). A model that always says "no failure" is already 96.95% accurate. The stored test accuracy is 98.15%. Accuracy is not the headline.

False-negative rate is the share of real failures the model missed.

| Machine type | Test runs | Real failures | Missed failures | False-negative rate | Wilson interval |
| --- | ---: | ---: | ---: | ---: | --- |
| L | 1,224 | 47 | 6 | 12.77% | 6.0% to 25.2% |
| M | 575 | 8 | 2 | 25.00% | 7.1% to 59.1% |
| H | 201 | 6 | 1 | 16.67% | 3.0% to 56.4% |

The Wilson interval is for the missed-failure count in that type, with z = 1.96. It stays between 0 and 1. Type M has eight failures and Type H has six, so those intervals are wide. The point rates are not a precise ranking.

Other stored test-set figures, from the same fairness file: precision 65.00%, recall 85.25%, F1 73.76%.

## Not in this September snapshot

PR-AUC and expected calibration error were not computed for the 2 September files. A later refit of this forest reports Brier score, natural-log loss, calibration slope, and a reliability table in [RF_CALIBRATION.md](RF_CALIBRATION.md). That refit is not this snapshot, and it is not the PAI logistic study.
