"""The locked-test seal must survive a second call. This does not open the real file."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit_model import seal_locked_test


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        rows = [
            {"UDI": "1", "Type": "L"},
            {"UDI": "2", "Type": "M"},
        ]
        seal = seal_locked_test(["UDI", "Type"], rows, ["2"], directory)
        assert seal["opened"] is False
        assert seal["scored"] is False
        csv_bytes = (directory / "locked_test.csv").read_bytes()
        seal_bytes = (directory / "locked_test_seal.json").read_bytes()

        try:
            seal_locked_test(["UDI", "Type"], rows, ["1"], directory)
        except SystemExit as exc:
            assert "will not rewrite" in str(exc)
        else:
            raise SystemExit("A second seal call was allowed to run.")

        assert (directory / "locked_test.csv").read_bytes() == csv_bytes
        assert (directory / "locked_test_seal.json").read_bytes() == seal_bytes

        saved = json.loads(seal_bytes)
        saved["opened"] = True
        saved["scored"] = True
        (directory / "locked_test_seal.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
        try:
            seal_locked_test(["UDI", "Type"], rows, ["1"], directory)
        except SystemExit as exc:
            assert "opened=True" in str(exc)
        else:
            raise SystemExit("An opened seal was allowed to be replaced.")
        again = json.loads((directory / "locked_test_seal.json").read_text(encoding="utf-8"))
        assert again["opened"] is True
        assert again["scored"] is True
        assert (directory / "locked_test.csv").read_bytes() == csv_bytes
    print("seal refusal check passed")


if __name__ == "__main__":
    main()
