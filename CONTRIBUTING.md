# Contributing

Thanks for helping keep this pipeline honest. The interesting invariant here is **no data leakage**, not a high accuracy number.

## Workflow

1. Fork and branch from `main`.
2. Make a focused change (leakage controls, tests, docs, or dashboard — prefer one concern per PR).
3. Run tests:

   ```bash
   python -m pytest tests/ -q --tb=short
   ```

4. If you touch training, splitting, or features, `tests/test_no_leakage.py` must stay green.
5. Export the evidence pack if you change the split protocol or model card fields:

   ```bash
   python scripts/export_evidence_pack.py --out-dir artifacts
   ```

6. Open a pull request. GitHub Actions runs pytest on Python 3.11 and 3.12 and uploads `evidence-pack.json` + `evidence-pack.sha256`.

## Code style

- Follow PEP 8.
- Use meaningful names and docstrings on public functions.
- Do not add identity columns (`UDI`, `Product ID`), failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), or `OSF_risk` to the feature matrix.
- Fit encoder / imputer / scaler on **train only**.
- Evaluate fairness and accuracy on the **test** split only.
- Do not commit `.env`, API keys, or `artifacts/*.pkl`.

## License

Contributions are under **Apache-2.0**, same as the repository.
