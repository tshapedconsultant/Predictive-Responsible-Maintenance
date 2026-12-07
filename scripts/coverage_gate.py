"""Coverage of the controls, not of the training script.

CI does not train the forest and does not recompute historical metrics.
``ml_pipeline.py`` therefore stays below a whole-file 85% gate: LIME, SHAP,
and ``main`` are printed and are not the threshold. The threshold is 90% of
the leakage, split, calibration, and evidence-pack functions.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

MINIMUM = 90.0
CONTROLS = {
    "ml_pipeline.py": (
        "assert_no_forbidden_features",
        "grouped_train_test_split",
        "fit_train_preprocessors",
        "transform_with_preprocessors",
        "holm_adjusted",
        "wilson_interval",
        "finite_fnr_ratio",
    ),
    "scripts/export_evidence_pack.py": (
        "build_pack",
        "encode_pack",
        "write_pack_files",
    ),
    "scripts/rf_calibration_check.py": (
        "clip_prob",
        "brier",
        "natural_log_loss",
        "calibration_line",
        "reliability",
        "bootstrap_metrics",
        "paired_bootstrap",
    ),
}


def _lines(path: Path, name: str) -> set[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    raise SystemExit(f"{name} is not a top-level function in {path}")


def _percent(info: dict, lines: set[int]) -> float:
    executed = set(info.get("executed_lines", [])) & lines
    missing = set(info.get("missing_lines", [])) & lines
    total = len(executed) + len(missing)
    if total == 0:
        return 100.0
    return 100.0 * len(executed) / total


def main() -> int:
    report = json.loads(Path("coverage.json").read_text(encoding="utf-8"))
    files = {name.replace("\\", "/"): info for name, info in report["files"].items()}
    failed = False
    covered = 0
    total = 0
    for suffix, names in CONTROLS.items():
        matches = [(name, info) for name, info in files.items() if name.endswith(suffix)]
        if len(matches) != 1:
            print(f"missing coverage entry for {suffix}")
            failed = True
            continue
        rel, info = matches[0]
        print(f"{rel} file: {float(info['summary']['percent_covered']):.2f}%")
        for name in names:
            lines = _lines(Path(suffix), name)
            percent = _percent(info, lines)
            executed = set(info.get("executed_lines", [])) & lines
            missing = set(info.get("missing_lines", [])) & lines
            covered += len(executed)
            total += len(executed) + len(missing)
            status = "ok" if percent + 1e-9 >= MINIMUM else "below minimum"
            print(f"  {name}: {percent:.2f}% (minimum {MINIMUM:.0f}%) {status}")
            if status != "ok":
                failed = True
    if total:
        combined = 100.0 * covered / total
        print(f"control functions: {combined:.2f}% (minimum {MINIMUM:.0f}%)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
