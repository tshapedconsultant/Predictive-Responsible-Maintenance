# Quick Start - Dashboard

## If Dashboard Won't Start Automatically

### Option 1: Run the Batch File
Double-click `scripts\start_dashboard.bat`. It starts from the project folder.

### Option 2: Manual Command
Open PowerShell or Command Prompt in this folder and run:
```bash
python -m streamlit run dashboard.py --server.port 8502
```

### Option 3: Try Different Ports
If port 8502 doesn't work, try:
```bash
python -m streamlit run dashboard.py --server.port 8503
```
or
```bash
python -m streamlit run dashboard.py --server.port 8504
```

### Troubleshooting

1. **Check if port is in use:**
   ```powershell
   netstat -ano | findstr :8502
   ```

2. **Stop the process that holds the port.** The last column of `netstat` is the PID. Stop that PID only:
   ```powershell
   taskkill /F /PID <pid>
   ```
   Closing the Streamlit window does the same thing. Leave other Python processes running.

3. **Check for errors:**
   Run the dashboard command directly (not in background) to see error messages.

4. **Verify dependencies:**
   ```bash
   pip install streamlit plotly pandas
   ```

### Access Dashboard
Once started, open your browser to:
- http://localhost:8502 (or whatever port you used)

### Tests and CI
The dashboard is local Streamlit. Automated checks run on GitHub Actions (`pytest` on Python 3.11/3.12 plus an evidence-pack artifact). From the repo root:

```bash
python -m pytest tests/ -q --tb=short
python scripts/export_evidence_pack.py --out-dir artifacts
```

See the README sections **Testing**, **Evidence pack**, and **No-leakage protocol**.

