"""Evidence pack export used by CI artifact upload."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_evidence_pack import (
    PACK_FILENAME,
    SIDECAR_FILENAME,
    encode_pack,
    export_pack,
)


def test_export_evidence_pack_writes_json_and_sha256(tmp_path):
    out = tmp_path / "artifacts"
    pack_path = export_pack(
        out,
        git_sha="test-sha",
        generated_at="2026-09-02T00:00:00Z",
    )
    payload = json.loads(pack_path.read_text(encoding="utf-8"))
    assert payload["pack_version"] == "1.2"
    note = payload["run_scope"]["note"]
    assert "records repository controls" in note
    assert "certifies" not in note.lower()
    assert payload["run_scope"]["trains_model"] is False
    assert payload["run_scope"]["ci_runs_full_pipeline"] is False
    assert isinstance(payload["run_scope"]["model_metrics_embedded"], bool)
    assert payload["git_sha"] == "test-sha"
    assert payload["generated_at"] == "2026-09-02T00:00:00Z"
    assert payload["split_protocol"]["method"] == "GroupShuffleSplit"
    assert payload["split_protocol"]["preprocessors_fit"] == "train_only"
    assert payload["leakage_controls"]["osf_risk_excluded"] is True
    assert "OSF_risk" in payload["model_card"]["forbidden_features"]
    assert "UDI" in payload["model_card"]["forbidden_features"]
    alignment = payload["ai_act_alignment"]
    assert alignment["role"] == "alignment_only"
    assert alignment["not_a_conformity_assessment"] is True
    article_ids = {item["id"] for item in alignment["articles"]}
    assert {"Art. 9", "Art. 10", "Art. 11", "Art. 13", "Art. 15"} <= article_ids

    digest_line = (out / SIDECAR_FILENAME).read_text(encoding="utf-8").strip()
    expected = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    assert digest_line.startswith(expected)
    assert PACK_FILENAME in digest_line

    # Canonical encoding: re-dump must match bytes (sorted keys + newline).
    assert pack_path.read_bytes() == encode_pack(payload)
