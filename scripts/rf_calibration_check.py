"""Calibration of this repository's Random Forest on its own split.

This is not the logistic-regression study. That study uses 6,000 train,
2,000 validation, and 2,000 locked test, with weights 15.08 and 0.52.
This script uses the pipeline's
GroupShuffleSplit: test_size 0.2, random_state 42, about 8,000 / 2,000.

It fits two forests with the same trees, depth, and seed. One uses
class_weight='balanced', which is the pipeline default. The other uses no
class weight. Scores are computed on the test rows only.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline import (  # noqa: E402
    SPLIT_RANDOM_STATE,
    SPLIT_TEST_SIZE,
    fit_train_preprocessors,
    grouped_train_test_split,
    load_and_preprocess_data,
    transform_with_preprocessors,
)

OUT_JSON = ROOT / "docs" / "rf_calibration.json"
OUT_MD = ROOT / "docs" / "RF_CALIBRATION.md"


def failure_probability(model, frame) -> np.ndarray:
    proba = model.predict_proba(frame)
    index = list(model.classes_).index(1)
    return proba[:, index]


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def natural_log_loss(p: np.ndarray, y: np.ndarray) -> float:
    pc = clip_prob(p)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def calibration_line(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Intercept and slope of a logistic line: logit(chance) = a + b * logit(p)."""
    z = np.log(clip_prob(p) / (1.0 - clip_prob(p)))
    a = 0.0
    b = 1.0
    for _ in range(60):
        eta = np.clip(a + b * z, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-eta))
        w = pr * (1.0 - pr)
        ga = float(np.sum(y - pr))
        gb = float(np.sum((y - pr) * z))
        haa = float(np.sum(w))
        hab = float(np.sum(w * z))
        hbb = float(np.sum(w * z * z))
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a += da
        b += db
        if max(abs(da), abs(db)) < 1e-10:
            break
    return a, b


def reliability(p: np.ndarray, y: np.ndarray) -> list[dict]:
    rows = []
    for i in range(10):
        lo = i / 10
        hi = (i + 1) / 10
        if i < 9:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        k = int(y[mask].sum())
        rows.append(
            {
                "bin": f"{lo:.1f} to {hi:.1f}",
                "n": n,
                "failures": k,
                "mean_predicted": float(p[mask].mean()),
                "failure_fraction": k / n,
            }
        )
    return rows


def fit_forest(x_train, y_train, class_weight):
    model = RandomForestClassifier(
        n_estimators=FOREST_CONFIG["n_estimators"],
        max_depth=FOREST_CONFIG["max_depth"],
        random_state=FOREST_CONFIG["random_state"],
        criterion=FOREST_CONFIG["criterion"],
        bootstrap=FOREST_CONFIG["bootstrap"],
        class_weight=class_weight,
    )
    model.fit(x_train, y_train)
    return model


def percentile_interval(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]


def _one_draw(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    return (
        brier(p, y),
        natural_log_loss(p, y),
        *calibration_line(p, y),
    )


def bootstrap_metrics(p: np.ndarray, y: np.ndarray, draws: int = 2000, seed: int = 42) -> dict:
    """Percentile interval on the test rows. The fitted forest stays fixed."""
    rng = np.random.default_rng(seed)
    n = len(y)
    briers, losses, intercepts, slopes = [], [], [], []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        score, loss, intercept, slope = _one_draw(p[idx], yb)
        briers.append(score)
        losses.append(loss)
        intercepts.append(intercept)
        slopes.append(slope)
    return {
        "draws": draws,
        "draws_used": len(briers),
        "seed": seed,
        "model_held_fixed": True,
        "brier_95": percentile_interval(briers),
        "natural_log_loss_95": percentile_interval(losses),
        "calibration_intercept_95": percentile_interval(intercepts),
        "calibration_slope_95": percentile_interval(slopes),
    }


def paired_bootstrap(p_balanced: np.ndarray, p_unweighted: np.ndarray, y: np.ndarray, draws: int = 2000, seed: int = 42) -> dict:
    """One resample of the test rows, scored on both forests.

    The forests stay fixed. The difference is balanced minus unweighted.
    Lower Brier and lower natural-log loss are better, so a positive
    difference means the balanced forest scored worse on that draw.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    left_b, left_l, left_a, left_s = [], [], [], []
    right_b, right_l, right_a, right_s = [], [], [], []
    diff_b, diff_l = [], []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        brier_b, loss_b, a_b, s_b = _one_draw(p_balanced[idx], yb)
        brier_u, loss_u, a_u, s_u = _one_draw(p_unweighted[idx], yb)
        left_b.append(brier_b)
        left_l.append(loss_b)
        left_a.append(a_b)
        left_s.append(s_b)
        right_b.append(brier_u)
        right_l.append(loss_u)
        right_a.append(a_u)
        right_s.append(s_u)
        diff_b.append(brier_b - brier_u)
        diff_l.append(loss_b - loss_u)

    def pack(briers, losses, intercepts, slopes) -> dict:
        return {
            "draws": draws,
            "draws_used": len(briers),
            "seed": seed,
            "model_held_fixed": True,
            "brier_95": percentile_interval(briers),
            "natural_log_loss_95": percentile_interval(losses),
            "calibration_intercept_95": percentile_interval(intercepts),
            "calibration_slope_95": percentile_interval(slopes),
        }

    return {
        "balanced": pack(left_b, left_l, left_a, left_s),
        "unweighted": pack(right_b, right_l, right_a, right_s),
        "difference": {
            "definition": "balanced_minus_unweighted",
            "lower_is_better": True,
            "draws": draws,
            "draws_used": len(diff_b),
            "seed": seed,
            "model_held_fixed": True,
            "brier_95": percentile_interval(diff_b),
            "natural_log_loss_95": percentile_interval(diff_l),
        },
    }


def pack_model(name: str, model, x_test, y_test) -> dict:
    p = failure_probability(model, x_test)
    intercept, slope = calibration_line(p, y_test)
    return {
        "name": name,
        "brier": brier(p, y_test),
        "natural_log_loss": natural_log_loss(p, y_test),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "mean_predicted": float(p.mean()),
        "failure_fraction": float(y_test.mean()),
        "reliability": reliability(p, y_test),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def worktree_status() -> str:
    """clean or dirty, ignoring the two files this script is about to write."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    pending = []
    for line in out.splitlines():
        path = line[3:].strip().replace("\\", "/")
        if " -> " in path:
            path = path.split(" -> ", 1)[1].strip()
        if path in {"docs/RF_CALIBRATION.md", "docs/rf_calibration.json"}:
            continue
        pending.append(path)
    return "clean" if not pending else "dirty"


def provenance() -> dict:
    script_path = Path(__file__).resolve()
    return {
        "dataset_path": "dataset/ai4i2020.csv",
        "dataset_sha256": file_sha256(ROOT / "dataset" / "ai4i2020.csv"),
        "script_path": "scripts/rf_calibration_check.py",
        "script_sha256": file_sha256(script_path),
        "git_sha": git_sha(),
        "worktree": worktree_status(),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "note": (
            "git_sha is HEAD when the script ran. "
            "worktree says whether other files were uncommitted, ignoring these two output files. "
            "script_sha256 is the hash of the script bytes that produced the numbers. "
            "Compare that hash with the script, because a dirty tree means HEAD alone is not the implementation."
        ),
    }


FOREST_CONFIG = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
    "criterion": "gini",
    "bootstrap": True,
}


def write_markdown(report: dict) -> None:
    balanced = report["balanced"]
    plain = report["unweighted"]
    lines = [
        "# Random Forest calibration on this repository's split",
        "",
        "This check measures the Random Forest in `ml_pipeline.py`. It does not measure the logistic-regression study, and it is not a contest against that study.",
        "",
        "The logistic study is the Stanford Probability for AI (PAI) page [When can a failure probability stop the line?](https://pai.stanford.edu/showcase). It fits two logistic models on 6,000 training runs, 2,000 validation runs, and 2,000 locked-test runs. Its weights are 15.08 on failures and 0.52 on survivals, and its score is log10 likelihood. The decision and the counts live in the README section \"Probability for AI (PAI)\". This forest uses `GroupShuffleSplit` by UDI, test size 0.2, random state 42: the same helper as the pipeline. Preprocessing is fit on the training rows only. Failure-mode flags, UDI, Product ID, and `OSF_risk` are not features.",
        "",
        f"Training rows: {report['train_rows']}. Test rows: {report['test_rows']}. Test failures: {report['test_failures']}.",
        "",
        "Both forests have 100 trees, depth 10, and random state 42. `balanced` is the pipeline default (`class_weight='balanced'`). `unweighted` sets `class_weight=None`. Neither result replaces the other experiment.",
        "",
        "Brier score is the mean squared error of the predicted probability. Lower is better. Natural-log loss is the mean negative log likelihood in nats. Lower is better. It is not the log10 likelihood score used in the logistic study. Calibration slope and intercept come from a logistic line, logit(chance) = intercept + slope × logit(predicted probability), fit on the test rows. A calibrated probability has slope near 1 and intercept near 0. The reliability table is the diagram: each row is a bin of predicted probability.",
        "",
        "| Model | Brier | Natural-log loss | Calibration intercept | Calibration slope | Mean predicted | Test failure fraction |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Balanced, pipeline default | {balanced['brier']:.4f} | {balanced['natural_log_loss']:.4f} | "
            f"{balanced['calibration_intercept']:.3f} | {balanced['calibration_slope']:.3f} | "
            f"{balanced['mean_predicted']:.4f} | {balanced['failure_fraction']:.4f} |"
        ),
        (
            f"| Unweighted | {plain['brier']:.4f} | {plain['natural_log_loss']:.4f} | "
            f"{plain['calibration_intercept']:.3f} | {plain['calibration_slope']:.3f} | "
            f"{plain['mean_predicted']:.4f} | {plain['failure_fraction']:.4f} |"
        ),
        "",
        (
            f"The intervals below are a {balanced['bootstrap_test_rows']['draws']}-draw bootstrap of the test rows. "
            "Both forests are held fixed. This is not the uncertainty from training them again."
        ),
        "",
        (
            f"Balanced Brier 95% interval: {balanced['bootstrap_test_rows']['brier_95'][0]:.4f} "
            f"to {balanced['bootstrap_test_rows']['brier_95'][1]:.4f}. "
            f"Slope: {balanced['bootstrap_test_rows']['calibration_slope_95'][0]:.3f} "
            f"to {balanced['bootstrap_test_rows']['calibration_slope_95'][1]:.3f}."
        ),
        (
            f"Unweighted Brier 95% interval: {plain['bootstrap_test_rows']['brier_95'][0]:.4f} "
            f"to {plain['bootstrap_test_rows']['brier_95'][1]:.4f}. "
            f"Slope: {plain['bootstrap_test_rows']['calibration_slope_95'][0]:.3f} "
            f"to {plain['bootstrap_test_rows']['calibration_slope_95'][1]:.3f}."
        ),
        "",
        (
            "Paired difference, balanced minus unweighted, on the same resampled rows. "
            "Lower is better, so a positive difference means the balanced forest scored worse on that draw. "
            f"Brier: {report['paired_difference']['brier_95'][0]:.4f} "
            f"to {report['paired_difference']['brier_95'][1]:.4f}. "
            f"Natural-log loss: {report['paired_difference']['natural_log_loss_95'][0]:.4f} "
            f"to {report['paired_difference']['natural_log_loss_95'][1]:.4f}."
        ),
        "A lower probability score is not, by itself, the better maintenance decision. That choice needs a cost and safety function.",
        "",
        (
            f"Provenance: dataset SHA-256 `{report['provenance']['dataset_sha256']}`, "
            f"script SHA-256 `{report['provenance']['script_sha256']}`, "
            f"git `{report['provenance']['git_sha']}`, "
            f"worktree {report['provenance']['worktree']}, "
            f"Python {report['provenance']['python']}, "
            f"scikit-learn {report['provenance']['scikit_learn']}."
        ),
        report["provenance"]["note"]
        + " The PAI name in the second paragraph was added after that fit. The tables were not refit for that sentence.",
        "",
        "## Reliability, balanced forest",
        "",
        "| Predicted bin | Runs | Failures | Mean predicted | Failure fraction |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in balanced["reliability"]:
        lines.append(
            f"| {row['bin']} | {row['n']} | {row['failures']} | {row['mean_predicted']:.3f} | {row['failure_fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Reliability, unweighted forest",
            "",
            "| Predicted bin | Runs | Failures | Mean predicted | Failure fraction |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in plain["reliability"]:
        lines.append(
            f"| {row['bin']} | {row['n']} | {row['failures']} | {row['mean_predicted']:.3f} | {row['failure_fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "A bin with few runs can swing the fraction. Read the row count before reading the fraction.",
            "",
            "Recompute with `python scripts/rf_calibration_check.py` from the repository root.",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    x_frame, y, df, _feature_cols, groups = load_and_preprocess_data()
    x_train, x_test, y_train, y_test, _df_train, _df_test = grouped_train_test_split(
        x_frame,
        y,
        groups,
        df,
        test_size=SPLIT_TEST_SIZE,
        random_state=SPLIT_RANDOM_STATE,
    )
    x_train, preprocessor = fit_train_preprocessors(x_train)
    x_test = transform_with_preprocessors(x_test, preprocessor)
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)

    balanced_model = fit_forest(x_train, y_train, "balanced")
    unweighted_model = fit_forest(x_train, y_train, None)
    balanced = pack_model("balanced", balanced_model, x_test, y_test)
    unweighted = pack_model("unweighted", unweighted_model, x_test, y_test)
    pair = paired_bootstrap(
        failure_probability(balanced_model, x_test),
        failure_probability(unweighted_model, x_test),
        y_test,
    )
    balanced["bootstrap_test_rows"] = pair["balanced"]
    unweighted["bootstrap_test_rows"] = pair["unweighted"]
    report = {
        "experiment": "random_forest_repository_split",
        "not_the_logistic_study": True,
        "split": {
            "method": "GroupShuffleSplit",
            "group_column": "UDI",
            "test_size": SPLIT_TEST_SIZE,
            "random_state": SPLIT_RANDOM_STATE,
            "preprocessors_fit": "train_only",
        },
        "forest": FOREST_CONFIG,
        "provenance": provenance(),
        "paired_difference": pair["difference"],
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "test_failures": int(y_test.sum()),
        "balanced": balanced,
        "unweighted": unweighted,
        "score_note": "natural_log_loss is in nats. It is not the log10 likelihood of the logistic study.",
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report)
    print(
        f"train {report['train_rows']} test {report['test_rows']} failures {report['test_failures']}"
    )
    print(
        "balanced brier",
        round(balanced["brier"], 4),
        "slope",
        round(balanced["calibration_slope"], 3),
        "intercept",
        round(balanced["calibration_intercept"], 3),
        "mean p",
        round(balanced["mean_predicted"], 4),
    )
    print(
        "unweighted brier",
        round(unweighted["brier"], 4),
        "slope",
        round(unweighted["calibration_slope"], 3),
        "intercept",
        round(unweighted["calibration_intercept"], 3),
        "mean p",
        round(unweighted["mean_predicted"], 4),
    )


if __name__ == "__main__":
    main()
