"""Unit tests for the Random Forest calibration helpers.

These tests do not fit a forest and do not read the AI4I table.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rf_calibration_check", ROOT / "scripts" / "rf_calibration_check.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_brier_is_zero_when_the_probability_matches_the_label():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    assert mod.brier(y, y) == 0.0


def test_natural_log_loss_is_small_for_a_confident_correct_probability():
    y = np.array([0.0, 1.0])
    p = np.array([0.01, 0.99])
    assert mod.natural_log_loss(p, y) < 0.02


def test_calibration_line_on_a_shared_probability():
    rng = np.random.default_rng(0)
    p = np.full(400, 0.25)
    y = (rng.random(400) < 0.25).astype(float)
    intercept, slope = mod.calibration_line(p, y)
    assert abs(intercept) < 0.6
    assert np.isfinite(slope)


def test_reliability_counts_every_row_once():
    p = np.array([0.05, 0.15, 0.95, 1.0])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    rows = mod.reliability(p, y)
    assert sum(row["n"] for row in rows) == 4
    assert rows[0]["bin"] == "0.0 to 0.1"
    assert rows[-1]["bin"] == "0.9 to 1.0"
    assert rows[-1]["n"] == 2


def test_bootstrap_holds_the_scores_fixed_and_returns_intervals():
    rng = np.random.default_rng(1)
    y = (rng.random(80) < 0.3).astype(float)
    p = np.clip(y * 0.7 + 0.15, 0.05, 0.95)
    out = mod.bootstrap_metrics(p, y, draws=40, seed=1)
    assert out["model_held_fixed"] is True
    low, high = out["brier_95"]
    assert low <= mod.brier(p, y) <= high


def test_markdown_and_json_round_trip(tmp_path, monkeypatch):
    json_path = tmp_path / "rf_calibration.json"
    md_path = tmp_path / "RF_CALIBRATION.md"
    monkeypatch.setattr(mod, "OUT_JSON", json_path)
    monkeypatch.setattr(mod, "OUT_MD", md_path)
    model = {
        "brier": 0.01,
        "natural_log_loss": 0.04,
        "calibration_intercept": 0.1,
        "calibration_slope": 1.1,
        "mean_predicted": 0.03,
        "failure_fraction": 0.03,
        "reliability": [
            {
                "bin": "0.0 to 0.1",
                "n": 10,
                "failures": 1,
                "mean_predicted": 0.04,
                "failure_fraction": 0.1,
            }
        ],
        "bootstrap_test_rows": {
            "draws": 40,
            "brier_95": [0.005, 0.02],
            "calibration_slope_95": [0.8, 1.4],
        },
    }
    report = {
        "train_rows": 8,
        "test_rows": 2,
        "test_failures": 1,
        "balanced": model,
        "unweighted": model,
        "paired_difference": {
            "brier_95": [0.001, 0.004],
            "natural_log_loss_95": [0.002, 0.006],
        },
        "provenance": {
            "dataset_sha256": "abc",
            "script_sha256": "123",
            "git_sha": "def",
            "worktree": "clean",
            "python": "3.12.0",
            "scikit_learn": "1.5.0",
            "note": "git_sha is HEAD when the script ran.",
        },
    }
    mod.write_markdown(report)
    json_path.write_text(json.dumps(report), encoding="utf-8")
    text = md_path.read_text(encoding="utf-8")
    assert "Brier" in text
    assert "0.0 to 0.1" in text
    assert "dataset SHA-256 `abc`" in text
    assert "script SHA-256 `123`" in text
    assert "balanced minus unweighted" in text
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["balanced"]["reliability"][0]["n"] == 10


def test_paired_difference_is_zero_when_the_probabilities_match():
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    p = np.array([0.2, 0.8, 0.2, 0.8, 0.3, 0.7])
    out = mod.paired_bootstrap(p, p, y, draws=30, seed=0)
    assert out["difference"]["definition"] == "balanced_minus_unweighted"
    assert out["difference"]["brier_95"] == [0.0, 0.0]
    assert out["balanced"]["model_held_fixed"] is True
