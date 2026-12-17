"""Validation-only check: square of standardized power.

Fits one extra parameter on the training runs, then scores validation.
Does not read data/locked_test.csv, does not refit Model A or Model B,
and does not rewrite app/results.json. The published powerSquareValidation
block is already in that file. This script checks that the same fit
reproduces it.

Run from the project folder:

    python scripts/power_square_validation.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit_model import (  # noqa: E402
    DATA,
    RAW,
    UDI,
    calibration,
    design,
    fit_logistic,
    log10_score,
    parse_run,
    predict,
)

APP_JSON = ROOT / "app" / "results.json"
SPLIT = DATA / "split_udis.csv"
REPORT = DATA / "train_validation_report.json"


def load_split(name: str) -> list[tuple[float, float, float, str, int]]:
    wanted = set()
    with SPLIT.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == name:
                wanted.add(row["UDI"])
    runs = []
    with RAW.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row[UDI] in wanted:
                runs.append(parse_run(row))
    if len(runs) != len(wanted):
        raise SystemExit(f"{name} rows and the UDI list disagree.")
    return runs


def with_power_square(x_rows: list[list[float]]) -> list[list[float]]:
    """Insert the square of standardized power just after the linear power column."""
    squared = []
    for row in x_rows:
        z_power = row[2]
        squared.append(row[:3] + [z_power * z_power] + row[3:])
    return squared


def power_square_block() -> dict:
    """Train-only square term, scored on validation. Locked rows are not loaded."""
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    center = [float(report["standardization_train"][name]["mean"]) for name in ("temp_diff", "power", "wear_torque")]
    scale = [float(report["standardization_train"][name]["sd"]) for name in ("temp_diff", "power", "wear_torque")]
    train_runs = load_split("train")
    val_runs = load_split("validation")
    x_train, y_train = design(train_runs, center, scale)
    x_val, y_val = design(val_runs, center, scale)
    beta_square, _ = fit_logistic(with_power_square(x_train), y_train, [1.0] * len(y_train))
    x_val_square = with_power_square(x_val)
    probabilities = predict(x_val_square, beta_square)
    table = calibration(probabilities, y_val)

    beta_linear = [
        float(report["models"]["A_unweighted"]["parameters"][name])
        for name in ("intercept", "temp_diff", "power", "wear_torque", "type_L", "type_M")
    ]
    linear = predict(x_val, beta_linear)

    def mean_where(probs: list[float], low: bool) -> tuple[int, float]:
        chosen = []
        for run, prob, failed in zip(val_runs, probs, y_val):
            power = run[1]
            if not failed:
                continue
            if low and power < 3500:
                chosen.append(prob)
            if (not low) and power > 9000:
                chosen.append(prob)
        if not chosen:
            raise SystemExit("No validation failures in that power band.")
        return len(chosen), sum(chosen) / len(chosen)

    low_n, low_mean = mean_where(probabilities, True)
    high_n, high_mean = mean_where(probabilities, False)
    _, linear_low = mean_where(linear, True)
    _, linear_high = mean_where(linear, False)
    return {
        "score": round(log10_score(x_val_square, y_val, beta_square), 2),
        "averageGap": round(table["average_gap"], 4),
        "meanPredicted": round(table["mean_predicted"], 4),
        "power": round(beta_square[2], 4),
        "powerSquare": round(beta_square[3], 4),
        "lowPowerFailures": low_n,
        "lowPowerMeanPredicted": round(low_mean, 4),
        "highPowerFailures": high_n,
        "highPowerMeanPredicted": round(high_mean, 4),
        "linearLowPowerMeanPredicted": round(linear_low, 4),
        "linearHighPowerMeanPredicted": round(linear_high, 4),
    }


def main() -> None:
    if len(sys.argv) > 1:
        raise SystemExit("No arguments. This check does not open the locked test and does not write results.")
    fresh = power_square_block()
    published = json.loads(APP_JSON.read_text(encoding="utf-8"))["powerSquareValidation"]
    print("Recomputed validation-only square of standardized power:")
    for key in fresh:
        saved = published[key]
        print(f"  {key}: recomputed {fresh[key]}  published {saved}")
        if isinstance(saved, float):
            if abs(fresh[key] - saved) > 5e-4:
                raise SystemExit(f"{key} does not match the published block.")
        elif fresh[key] != saved:
            raise SystemExit(f"{key} does not match the published block.")
    print("Matches app/results.json. Nothing was written. The locked test was not read.")


if __name__ == "__main__":
    main()
