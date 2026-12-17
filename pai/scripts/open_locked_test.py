"""Open the locked test once. Parameters and standardization stay frozen.

This script does not call the fitter. It checks that the frozen parameters
reproduce the saved validation score, then reads data/locked_test.csv one time.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

from fit_model import (
    DATA,
    PARAM_NAMES,
    RAW,
    STRESS_NAMES,
    calibration,
    design,
    direction_word,
    log10_score,
    parse_run,
    predict,
)
from power_square_validation import power_square_block

ROOT = Path(__file__).resolve().parent.parent
REPORT = DATA / "train_validation_report.json"
SEAL = DATA / "locked_test_seal.json"
LOCKED = DATA / "locked_test.csv"
SPLIT = DATA / "split_udis.csv"
APP_JSON = ROOT / "app" / "results.json"


def beta_from(params: dict) -> list[float]:
    return [float(params[name]) for name in PARAM_NAMES]


def center_scale(report: dict) -> tuple[list[float], list[float]]:
    block = report["standardization_train"]
    center = [float(block[name]["mean"]) for name in STRESS_NAMES]
    scale = [float(block[name]["sd"]) for name in STRESS_NAMES]
    return center, scale


def validation_runs() -> list[tuple[float, float, float, str, int]]:
    val_ids = set()
    with SPLIT.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "validation":
                val_ids.add(row["UDI"])
    runs = []
    with RAW.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["UDI"] in val_ids:
                runs.append(parse_run(row))
    if len(runs) != len(val_ids):
        raise SystemExit("Validation rows and UDI list disagree. Locked test was not opened.")
    return runs


def score_pack(x_rows, y, beta) -> dict:
    probabilities = predict(x_rows, beta)
    table = calibration(probabilities, y)
    return {
        "probabilities": probabilities,
        "score": log10_score(x_rows, y, beta),
        "averageGap": table["average_gap"],
        "direction": direction_word(table),
        "meanPredicted": table["mean_predicted"],
        "failureFraction": table["failure_fraction"],
        "failures": sum(y),
        "runs": len(y),
        "bins": table["bins"],
    }


def thresholds(probabilities: list[float], y: list[int]) -> list[dict]:
    rows = []
    for step in range(1, 20):
        limit = step / 20
        stops = real = false_stops = missed = 0
        for p, yi in zip(probabilities, y):
            if p >= limit:
                stops += 1
                if yi == 1:
                    real += 1
                else:
                    false_stops += 1
            elif yi == 1:
                missed += 1
        rows.append(
            {
                "threshold": round(limit, 2),
                "stops": stops,
                "realFailures": real,
                "falseStops": false_stops,
                "missedFailures": missed,
            }
        )
    return rows


def slim_bins(bins: list[dict]) -> list[dict]:
    slim = []
    for b in bins:
        slim.append(
            {
                "bin": b["bin"],
                "n": b["n"],
                "failures": b["failures"],
                "predicted": round(b["predicted"], 4),
                "failedFraction": round(b["failed_fraction"], 4),
                "gap": round(b["gap"], 4),
                "reading": b["reading"],
                "rough": b["normal_approximation_rough"],
            }
        )
    return slim


def main() -> None:
    if len(sys.argv) > 1:
        raise SystemExit("No arguments. This script opens the locked test once.")
    seal = json.loads(SEAL.read_text(encoding="utf-8"))
    if seal.get("opened") or seal.get("scored"):
        raise SystemExit("The locked test was already opened. Refusing a second pass.")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    center, scale = center_scale(report)
    beta_a = beta_from(report["models"]["A_unweighted"]["parameters"])
    beta_b = beta_from(report["models"]["B_class_weighted"]["parameters"])

    val_runs = validation_runs()
    x_val, y_val = design(val_runs, center, scale)
    val_a = score_pack(x_val, y_val, beta_a)
    val_b = score_pack(x_val, y_val, beta_b)
    saved_a = report["models"]["A_unweighted"]["validation"]["score_log10"]
    saved_b = report["models"]["B_class_weighted"]["validation"]["score_log10"]
    if abs(val_a["score"] - saved_a) > 1e-6 or abs(val_b["score"] - saved_b) > 1e-6:
        raise SystemExit("Frozen parameters did not reproduce the validation score. Locked test was not opened.")

    digest = hashlib.sha256(LOCKED.read_bytes()).hexdigest()
    if digest != seal["sha256"]:
        raise SystemExit("locked_test.csv hash changed. Refusing to score it.")

    with LOCKED.open(newline="", encoding="utf-8") as handle:
        test_rows = list(csv.DictReader(handle))
    if len(test_rows) != seal["rows"]:
        raise SystemExit("Locked test row count changed. Refusing to score it.")

    test_runs = [parse_run(row) for row in test_rows]
    x_test, y_test = design(test_runs, center, scale)
    test_a = score_pack(x_test, y_test, beta_a)
    test_b = score_pack(x_test, y_test, beta_b)

    low = high = rnf = rnf_fail = 0
    low_p = []
    high_p = []
    probs_a = test_a["probabilities"]
    for row, run, p in zip(test_rows, test_runs, probs_a):
        power = run[1]
        failed = run[4]
        if failed and power < 3500:
            low += 1
            low_p.append(p)
        if failed and power > 9000:
            high += 1
            high_p.append(p)
        if int(row["RNF"]) == 1:
            rnf += 1
            if failed:
                rnf_fail += 1

    def pack_public(pack: dict, y: list[int]) -> dict:
        body = {
            "score": round(pack["score"], 2),
            "averageGap": round(pack["averageGap"], 4),
            "direction": pack["direction"],
            "meanPredicted": round(pack["meanPredicted"], 4),
            "failureFraction": round(pack["failureFraction"], 4),
            "failures": pack["failures"],
            "runs": pack["runs"],
            "bins": slim_bins(pack["bins"]),
            "thresholds": thresholds(pack["probabilities"], y),
        }
        return body

    above = sum(1 for p in val_a["probabilities"] if p >= 0.5)
    above_test = sum(1 for p in test_a["probabilities"] if p >= 0.5)

    results = {
        "validation": {
            "label": "Validation. These runs checked the fit. They are not the locked test.",
            "runs": val_a["runs"],
            "failures": val_a["failures"],
            "modelAAboveHalf": above,
            "A": pack_public(val_a, y_val),
            "B": pack_public(val_b, y_val),
        },
        "lockedTest": {
            "label": "Locked test. Opened once. Parameters were not refit.",
            "runs": test_a["runs"],
            "failures": test_a["failures"],
            "modelAAboveHalf": above_test,
            "A": pack_public(test_a, y_test),
            "B": pack_public(test_b, y_test),
        },
        "parameters": {
            "A": {name: round(value, 4) for name, value in zip(PARAM_NAMES, beta_a)},
            "B": {name: round(value, 4) for name, value in zip(PARAM_NAMES, beta_b)},
        },
        "standardization": {
            name: {"mean": round(mu, 4), "sd": round(sd, 4)} for name, mu, sd in zip(STRESS_NAMES, center, scale)
        },
        "limits": {
            "rnfRuns": rnf,
            "rnfAndFailure": rnf_fail,
            "lowPowerFailures": low,
            "lowPowerMeanPredictedA": round(sum(low_p) / len(low_p), 4) if low_p else None,
            "highPowerFailures": high,
            "highPowerMeanPredictedA": round(sum(high_p) / len(high_p), 4) if high_p else None,
        },
        # Train and validation only. This does not read the locked-test rows.
        "powerSquareValidation": power_square_block(),
    }
    APP_JSON.write_text(json.dumps(results), encoding="utf-8")
    (DATA / "locked_test_opened.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    seal["opened"] = True
    seal["scored"] = True
    seal["note"] = "Opened once. Parameters were not refit. Hash matched the seal."
    SEAL.write_text(json.dumps(seal, indent=2), encoding="utf-8")
    report["locked_test_seal"] = seal
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Validation A score check", round(val_a["score"], 4), "gap", round(val_a["averageGap"], 4))
    print("Validation B score check", round(val_b["score"], 4), "gap", round(val_b["averageGap"], 4))
    print("LOCKED TEST A", results["lockedTest"]["A"]["score"], results["lockedTest"]["A"]["averageGap"], results["lockedTest"]["A"]["direction"])
    print("LOCKED TEST B", results["lockedTest"]["B"]["score"], results["lockedTest"]["B"]["averageGap"], results["lockedTest"]["B"]["direction"])
    print("mean p A/B", results["lockedTest"]["A"]["meanPredicted"], results["lockedTest"]["B"]["meanPredicted"])
    print("failure fraction", results["lockedTest"]["A"]["failureFraction"], "failures", results["lockedTest"]["failures"])
    print("Model A p>=0.5 validation", above, "locked", above_test)
    print("limits", results["limits"])
    print("threshold 0.50 A", next(t for t in results["lockedTest"]["A"]["thresholds"] if t["threshold"] == 0.5))
    print("threshold 0.50 B", next(t for t in results["lockedTest"]["B"]["thresholds"] if t["threshold"] == 0.5))


if __name__ == "__main__":
    main()
