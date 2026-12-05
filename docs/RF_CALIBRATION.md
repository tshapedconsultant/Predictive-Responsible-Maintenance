# Random Forest calibration on this repository's split

This check measures the Random Forest in `ml_pipeline.py`. It does not measure the logistic-regression study, and it is not a contest against that study.

The logistic study uses 6,000 training runs, 2,000 validation runs, and 2,000 locked-test runs. This forest uses `GroupShuffleSplit` by UDI, test size 0.2, random state 42: the same helper as the pipeline. Preprocessing is fit on the training rows only. Failure-mode flags, UDI, Product ID, and `OSF_risk` are not features.

Training rows: 8000. Test rows: 2000. Test failures: 61.

Both forests have 100 trees, depth 10, and random state 42. `balanced` is the pipeline default (`class_weight='balanced'`). `unweighted` sets `class_weight=None`. Neither result replaces the other experiment.

Brier score is the mean squared error of the predicted probability. Lower is better. Natural-log loss is the mean negative log likelihood in nats. Lower is better. It is not the log10 likelihood score used in the logistic study. Calibration slope and intercept come from a logistic line, logit(chance) = intercept + slope × logit(predicted probability), fit on the test rows. A calibrated probability has slope near 1 and intercept near 0. The reliability table is the diagram: each row is a bin of predicted probability.

| Model | Brier | Natural-log loss | Calibration intercept | Calibration slope | Mean predicted | Test failure fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced, pipeline default | 0.0153 | 0.0588 | -1.380 | 1.503 | 0.0603 | 0.0305 |
| Unweighted | 0.0074 | 0.0341 | 0.124 | 1.133 | 0.0314 | 0.0305 |

On this test split the balanced forest's average predicted probability is 0.0603, against a failure fraction of 0.0305. In the middle bins its predicted probability sits above the fraction of runs that failed. The unweighted forest's average is 0.0314, next to that same failure fraction, and its Brier score is lower (0.0074 against 0.0153). That is a calibration difference on this forest and this split. It is not the logistic-regression result, and the two score scales are not the same.

## Reliability, balanced forest

| Predicted bin | Runs | Failures | Mean predicted | Failure fraction |
| --- | ---: | ---: | ---: | ---: |
| 0.0 to 0.1 | 1763 | 2 | 0.011 | 0.001 |
| 0.1 to 0.2 | 67 | 3 | 0.143 | 0.045 |
| 0.2 to 0.3 | 34 | 1 | 0.241 | 0.029 |
| 0.3 to 0.4 | 29 | 1 | 0.345 | 0.034 |
| 0.4 to 0.5 | 27 | 2 | 0.446 | 0.074 |
| 0.5 to 0.6 | 19 | 3 | 0.547 | 0.158 |
| 0.6 to 0.7 | 13 | 6 | 0.664 | 0.462 |
| 0.7 to 0.8 | 9 | 5 | 0.748 | 0.556 |
| 0.8 to 0.9 | 11 | 10 | 0.854 | 0.909 |
| 0.9 to 1.0 | 28 | 28 | 0.959 | 1.000 |

## Reliability, unweighted forest

| Predicted bin | Runs | Failures | Mean predicted | Failure fraction |
| --- | ---: | ---: | ---: | ---: |
| 0.0 to 0.1 | 1920 | 10 | 0.006 | 0.005 |
| 0.1 to 0.2 | 16 | 1 | 0.141 | 0.062 |
| 0.2 to 0.3 | 4 | 0 | 0.238 | 0.000 |
| 0.3 to 0.4 | 3 | 0 | 0.344 | 0.000 |
| 0.4 to 0.5 | 4 | 0 | 0.452 | 0.000 |
| 0.5 to 0.6 | 3 | 2 | 0.545 | 0.667 |
| 0.6 to 0.7 | 4 | 2 | 0.658 | 0.500 |
| 0.7 to 0.8 | 6 | 6 | 0.747 | 1.000 |
| 0.8 to 0.9 | 15 | 15 | 0.858 | 1.000 |
| 0.9 to 1.0 | 25 | 25 | 0.955 | 1.000 |

A bin with few runs can swing the fraction. Read the row count before reading the fraction.

Recompute with `python scripts/rf_calibration_check.py` from the repository root.
