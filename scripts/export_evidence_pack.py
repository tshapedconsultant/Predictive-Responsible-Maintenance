"""
Export a deterministic JSON evidence pack + SHA-256 sidecar.

Intended for GitHub Actions upload-artifact and local audit snapshots.
Does not train a model and does not call any network API.

  python scripts/export_evidence_pack.py --out-dir artifacts

The JSON is canonical: UTF-8, sorted keys, trailing newline. The sidecar
line is "<sha256>  evidence-pack.json" so `sha256sum -c` can verify it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline import (  # noqa: E402
    ENGINEERED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    GROUP_COLUMN,
    RAW_FEATURE_COLUMNS,
    SPLIT_RANDOM_STATE,
    SPLIT_TEST_SIZE,
)

PACK_VERSION = "1.2"
PACK_FILENAME = "evidence-pack.json"
SIDECAR_FILENAME = "evidence-pack.sha256"


def _git_sha(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_sha = os.getenv("GITHUB_SHA")
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


def _load_metrics(metrics_path: Path | None) -> dict:
    if metrics_path is None:
        candidate = ROOT / "artifacts" / "model_metrics.json"
    else:
        candidate = metrics_path
    if not candidate.exists():
        return {}
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def build_pack(
    git_sha: str,
    generated_at: str,
    metrics: dict | None = None,
) -> dict:
    """Assemble the pack dict. Pure function — easy to unit test."""
    return {
        "pack_version": PACK_VERSION,
        "git_sha": git_sha,
        "generated_at": generated_at,
        "run_scope": {
            "trains_model": False,
            "ci_runs_full_pipeline": False,
            "model_metrics_embedded": bool(metrics),
            "note": (
                "The pack certifies repository controls, the split protocol, and the git SHA. "
                "Export does not train the model. Test scores are embedded only when "
                "model_metrics.json is already on the machine. artifacts/ is gitignored, "
                "so a GitHub Actions pack usually embeds no test scores. "
                "The SHA-256 shows that the pack bytes match the digest. "
                "It does not show who generated the file, and it does not stop someone from replacing the pack and the digest together."
            ),
        },
        "model_card": {
            "name": "Predictive Responsible Maintenance",
            "task": "binary classification — machine failure",
            "algorithm": "RandomForestClassifier",
            "dataset": "AI4I 2020 Predictive Maintenance",
            "raw_features": list(RAW_FEATURE_COLUMNS),
            "engineered_features": list(ENGINEERED_FEATURE_COLUMNS),
            "feature_columns": list(FEATURE_COLUMNS),
            "forbidden_features": list(FORBIDDEN_FEATURE_COLUMNS),
        },
        "split_protocol": {
            "method": "GroupShuffleSplit",
            "group_column": GROUP_COLUMN,
            "test_size": SPLIT_TEST_SIZE,
            "random_state": SPLIT_RANDOM_STATE,
            "preprocessors_fit": "train_only",
            "scaler": "StandardScaler",
            "imputer": "SimpleImputer(median)",
            "encoder": "LabelEncoder(Type)",
            "evaluation_set": "test_only",
        },
        "leakage_controls": {
            "no_future_failure_mode_flags": True,
            "no_row_identifiers_as_features": True,
            "osf_risk_excluded": True,
            "grouped_split_by_udi": True,
            "train_only_scaler_imputer_encoder": True,
        },
        "ai_act_alignment": {
            "role": "alignment_only",
            "not_a_conformity_assessment": True,
            "disclaimer": (
                "Not legal advice. This block maps leakage controls to EU AI Act "
                "articles for documentation; it does not certify the system or "
                "complete a conformity assessment."
            ),
            "applicability": (
                "Industrial predictive maintenance is treated as high-risk-adjacent "
                "(Annex III-style). Operators must assess whether the Act applies."
            ),
            "articles": [
                {
                    "id": "Art. 10",
                    "title": "Data and data governance",
                    "leakage_failure": (
                        "Leaky split (OSF_risk reconstructing the label, scaler fit "
                        "on full data, random split by row, metrics on train+test) "
                        "produces non-representative test performance."
                    ),
                    "control": (
                        "GroupShuffleSplit by UDI; train-only encoder/imputer/scaler; "
                        "drop identity and failure-mode columns."
                    ),
                },
                {
                    "id": "Art. 13",
                    "title": "Transparency",
                    "leakage_failure": (
                        "Reporting ~99% accuracy that is an artifact of leakage is misleading."
                    ),
                    "control": (
                        "evaluation_set/metrics_scope=test_only; hashed evidence pack; "
                        "docs show schema not a headline score."
                    ),
                },
                {
                    "id": "Art. 9",
                    "title": "Risk management",
                    "leakage_failure": (
                        "Inflated accuracy hides residual risk of missed failures."
                    ),
                    "control": (
                        "Honest test-set metrics; FNR-by-type fairness; drift detection."
                    ),
                },
                {
                    "id": "Art. 11",
                    "title": "Technical documentation (Annex IV)",
                    "leakage_failure": (
                        "No replayable record of split protocol or forbidden features."
                    ),
                    "control": (
                        "This evidence pack (split protocol, forbidden features, git SHA, "
                        "SHA-256) is a lightweight Annex IV-style artifact, not a full "
                        "technical file."
                    ),
                },
                {
                    "id": "Art. 15",
                    "title": "Accuracy, robustness, cybersecurity",
                    "leakage_failure": (
                        "Leakage-inflated accuracy is not a valid accuracy demonstration."
                    ),
                    "control": (
                        "Accuracy measured on the held-out grouped test split only."
                    ),
                },
            ],
        },
        "metrics": metrics or {},
    }


def encode_pack(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_pack_files(encoded: bytes, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_path = out_dir / PACK_FILENAME
    pack_path.write_bytes(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    (out_dir / SIDECAR_FILENAME).write_bytes(
        f"{digest}  {PACK_FILENAME}\n".encode("utf-8")
    )
    return pack_path


def export_pack(
    out_dir: Path,
    git_sha: str = "local",
    generated_at: str | None = None,
    metrics_path: Path | None = None,
) -> Path:
    timestamp = generated_at or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    payload = build_pack(
        git_sha=git_sha,
        generated_at=timestamp,
        metrics=_load_metrics(metrics_path),
    )
    return write_pack_files(encode_pack(payload), out_dir)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export evidence-pack JSON + SHA-256 sidecar."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts",
        help="Directory for evidence-pack.json and evidence-pack.sha256",
    )
    parser.add_argument(
        "--git-sha",
        default=os.getenv("GITHUB_SHA", ""),
        help="Git commit SHA recorded in the pack (defaults to GITHUB_SHA or HEAD)",
    )
    parser.add_argument(
        "--generated-at",
        default=os.getenv("EVIDENCE_PACK_TIMESTAMP", ""),
        help="ISO-8601 UTC timestamp; set for deterministic CI snapshots",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Optional model_metrics.json to embed (default: artifacts/model_metrics.json if present)",
    )
    args = parser.parse_args()
    sha = _git_sha(args.git_sha or None)
    generated_at = args.generated_at or None
    path = export_pack(
        args.out_dir.resolve(),
        git_sha=sha,
        generated_at=generated_at,
        metrics_path=args.metrics,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
