# Agent instructions — Predictive Responsible Maintenance

This file is the source of truth for agents. `.cursor/rules/00-project-guardrails.mdc` only points here.

## Purpose and architecture

Two experiments share this repository. They are not one leaderboard.

- Random Forest: grouped split in this repo, about 8,000 training runs and 2,000 test runs, with explainability, monitoring, and an evidence pack. Entry points: `run_pipeline.py`, `ml_pipeline.py`.
- Logistic regression: a study for the Stanford course [Probability for AI](https://pai.stanford.edu/). The showcase URL for this study is not published yet (`[link pending]` in the README). Its split is 6,000 / 2,000 / 2,000. It has four inputs, weights 15.08 and 0.52, and a log10 likelihood. The decision is that neither model should stop a line automatically at 0.50. State that study's counts only in the README section "Probability for AI (PAI)". Do not add them to the forest metric tables or to `docs/RF_CALIBRATION.md`.

The dataset is AI4I 2020. Leakage guards live in `tests/test_no_leakage.py`. The evidence pack (`scripts/export_evidence_pack.py`) records repository controls, the split protocol, and the git SHA. CI does not train the forest. `artifacts/` is gitignored, so a GitHub-hosted pack usually has no test scores embedded.

This is a research and evidence project, not a plant control system.

## Layout and entry points

| Path | Role |
| --- | --- |
| `run_pipeline.py` | Pipeline entry. |
| `ml_pipeline.py` | Model training and evaluation. |
| `dashboard.py` | Local dashboard. |
| `make_compliance_report.py` | Compliance report export. |
| `scripts/export_evidence_pack.py` | `evidence-pack.json` and `evidence-pack.sha256`. |
| `scripts/rf_calibration_check.py` | Calibration check for this forest only. |
| `pai/` | Logistic study. Page, scripts, and sealed split. |
| `pai/scripts/fit_model.py` | Fit and seal. Do not run it again. |
| `pai/scripts/open_locked_test.py` | Opened the locked test once. Do not run it again. |
| `pai/scripts/power_square_validation.py` | Squared-power check on validation only. It does not read the locked test. |
| `pai/scripts/test_seal.py` | Checks that a second open is refused, on a temporary seal. |
| `docs/TEST_METRICS.md` | Stored test snapshot. CI does not regenerate it. |
| `docs/RF_CALIBRATION.md` | Forest calibration on the 8,000 / 2,000 split. |
| `tests/` | pytest, including leakage, evidence-pack, and calibration-helper tests. |
| `.github/workflows/ci.yml` | Python 3.11 and 3.12, then the evidence-pack job. |

## Commands

```bash
python -m venv .venv
pip install -r requirements.txt
python -m pytest tests/ -q --tb=short
python scripts/export_evidence_pack.py --out-dir artifacts
```

There is no separate lint job in CI. Do not add a linter that is allowed to fail.

Training (`python run_pipeline.py` or `python ml_pipeline.py`) is local and slow. Do not start it from CI and do not replace published metrics with a fresh run unless the task is explicitly to recompute them and the method is recorded.

## Design rules

- Inspect `ml_pipeline.py` and the test that locks the behavior before editing.
- Do not retune class weights, thresholds, or split code to improve a number in the README.
- Do not mix the two experiments' metrics in one table.
- A leakage fix needs a regression in `tests/test_no_leakage.py`.
- The evidence-pack SHA-256 sidecar must still match the JSON. Do not hand-edit either file.
- Do not delete tests or weaken assertions that pin split membership.

## Security, privacy, and secrets

- No model-provider API keys. CI must stay keyless.
- `.env.example` is the template. Do not commit `.env`.
- The dataset is a public industrial table, not employee or customer data. Do not add personal data.
- Do not execute code proposed by a model against the dataset outside the existing pipeline functions.
- Logging must not dump full feature rows into a new artifact that then gets committed.

## Validation before accepting generated code

1. `python -m pytest tests/ -q --tb=short` passes.
2. If the pack script changes, regenerate is not enough: `sha256sum -c artifacts/evidence-pack.sha256` passes and the tests in `tests/test_export_evidence_pack.py` pass.
3. README claims match the code. Historical numbers stay traceable to the run that produced them.
4. Docs that say "CI trains the model" are wrong and must not be introduced.

## Known limits

- CI exports a pack without `model_metrics.json` unless that file is already on the runner.
- Python matrix is 3.11 and 3.12 on Ubuntu only.
- Dashboard and PDF report are local tools. They are not a production monitoring service.
