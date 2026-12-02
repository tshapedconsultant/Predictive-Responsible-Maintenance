# Security

## Secrets

This project does not need API keys for tests or CI. There is no production secret store.

- Copy `.env.example` only if you add optional local overrides. **Never commit `.env`.**
- `.gitignore` already excludes `.env` and `.env.*` (except `.env.example`).
- Do not put credentials in `artifacts/`, notebooks, or the evidence pack.

If you find a committed secret, rotate it at the provider, remove it from the tree in a new commit, and open an issue. We do not rewrite git history unless a maintainer explicitly asks.

## Data leakage (ML)

Treat leakage as a security/integrity issue for this repo:

- Grouped split by `UDI`
- Train-only preprocessor fit
- No future failure-mode flags or `OSF_risk` in `X`

Regression net: `tests/test_no_leakage.py`.

## Reporting

Email **andreslage@tshapedconsultant.com** or open a private GitHub security advisory on [tshapedconsultant/Predictive-Responsible-Maintenance](https://github.com/tshapedconsultant/Predictive-Responsible-Maintenance).
