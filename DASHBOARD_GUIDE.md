# Monitoring Dashboard Guide

## Overview

The dashboard is a Streamlit page that reads static files in `artifacts/`. It is not a live connection to plant telemetry. It displays model performance, the train-versus-holdout comparison, performance by product type, and whether those files are present.

## Quick Start

### 1. Install Dependencies

```bash
pip install streamlit plotly
```

Or install all requirements:
```bash
pip install -r requirements.txt
```

### 2. Generate Artifacts (if not already done)

The dashboard reads from the `artifacts/` directory. Fairness figures there are **test-set only** (grouped UDI split). Ensure you've run the ML pipeline first:

```bash
python run_pipeline.py
```

This generates:
- `model_metrics.json` - Model performance metrics
- `fairness_report.json` - Fairness analysis results
- `drift_report.csv` - Train-versus-holdout comparison. The filename is historical
- `lime_meta.json` - LIME explanations
- `shap_meta.json` - SHAP explanations

### 3. Launch Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`

## Dashboard Features

### 1. Model Performance Overview
- **Test Accuracy**: Overall model accuracy on test set
- **Precision**: Percentage of positive predictions that are correct
- **Recall**: Percentage of actual positives correctly identified
- **F1 Score**: Harmonic mean of precision and recall

### 2. Train versus holdout distributions
- **What the page reads**: `artifacts/drift_report.csv`, a comparison of the training split with the holdout
- **What it is not**: Live plant telemetry or longitudinal drift
- **Visualization**: Bar chart of p-values
- **Reload**: The checkbox waits 30 seconds, then reads the files again. The cache key includes each file's modification time

### 3. Performance by product type
- **Subgroup performance alert**: A heuristic flag, not a bias test
- **Cross-product-type predicted-positive-rate gap**: Difference in predicted-failure rates across product types L, M, and H
- **Performance by Type**: Metrics comparison for L/M/H machine types
- **FNR Analysis**: Critical false negative rate analysis
- **Visualizations**: Bar charts comparing accuracy and FNR across types

### 4. Feature Importance
- **Model Feature Importance**: Random Forest feature importance scores
- **SHAP Global Importance**: SHAP-based feature importance (if available)
- **Interactive Charts**: Horizontal bar charts sorted by importance

### 5. System Health Status
- **Model Availability**: Check if model file exists
- **Explainability Status**: LIME and SHAP availability
- **Train versus holdout**: Whether any feature is flagged after Holm
- **Product-type status**: Whether the heuristic subgroup alert is on

### 6. Model Metadata
- **Training Information**: Train/test sizes, dataset size, test accuracy (see `model_metrics.json`; do not reuse historical ~99% figures)
- **Product-type metrics**: Heuristic alert, cross-type predicted-positive-rate gap, timestamp

## Dashboard Sections

### Sidebar
- **Auto-refresh**: Toggle automatic refresh every 30 seconds
- **Data Sources**: Status of artifact files (✅ available, ❌ missing)
- **Last Updated**: Timestamp of last dashboard update

### Main Content
- **Performance Metrics**: Key metrics displayed as cards
- **Interactive Charts**: Plotly charts for visual analysis
- **Data Tables**: Expandable tables with detailed information
- **Status Indicators**: Color-coded health indicators

## Usage Tips

### Auto-Refresh
Enable auto-refresh in the sidebar to keep the dashboard updated automatically. This is useful for monitoring during model training or when artifacts are being updated.

### Data Availability
The dashboard gracefully handles missing artifacts:
- Missing files show "N/A" or "Not available" messages
- The dashboard remains functional with partial data
- Status indicators show which artifacts are available

### Interactivity
- **Hover**: Hover over charts to see detailed values
- **Zoom**: Click and drag to zoom into chart areas
- **Pan**: Use toolbar to pan across charts
- **Export**: Use Plotly toolbar to export charts as images

### Performance
- Data is cached using Streamlit's `@st.cache_data` decorator
- Dashboard loads quickly even with large datasets
- Charts render efficiently using Plotly

## Troubleshooting

### Dashboard Shows "No Artifacts Found"
**Solution**: Run the ML pipeline first:
```bash
python run_pipeline.py
```

### Charts Not Displaying
**Solution**: 
1. Check that Plotly is installed: `pip install plotly`
2. Verify artifact files are valid JSON/CSV
3. Check browser console for JavaScript errors

### Dashboard Not Loading
**Solution**:
1. Verify Streamlit is installed: `pip install streamlit`
2. Check Python version (3.8+ required)
3. Review error messages in terminal

### Port Already in Use
**Solution**: Use a different port:
```bash
streamlit run dashboard.py --server.port 8502
```

## Customization

### Modify Dashboard Layout
Edit `dashboard.py` to:
- Add new sections
- Change chart types
- Modify color schemes
- Add custom metrics

### Add New Visualizations
Use Plotly to create custom charts:
```python
import plotly.express as px
fig = px.bar(data, x='x', y='y')
st.plotly_chart(fig, use_container_width=True)
```

### Customize Styling
Modify the CSS in the `st.markdown()` section at the top of `dashboard.py`:
```python
st.markdown("""
    <style>
    .custom-class {
        /* Your custom styles */
    }
    </style>
""", unsafe_allow_html=True)
```

## Best Practices

1. **Run Pipeline First**: Always generate artifacts before viewing dashboard
2. **Regular Updates**: Refresh dashboard after model retraining
3. **Read the train-versus-holdout section**: It is the share of features flagged after Holm, not a production drift rate
4. **Read the product-type alert as a heuristic**: It is not a bias finding. Missed-failure rates for types with few failures need the Wilson interval
5. **Export Reports**: Use dashboard insights to supplement compliance reports

## What CI does

GitHub Actions runs pytest and then writes the evidence pack. It does not start Streamlit, and it does not train the forest. The dashboard is a local page at `http://localhost:8501` (or port 8502 from `scripts\start_dashboard.bat`).

## What this page leaves alone

It reads files that are already in `artifacts/`. It does not alert on plant drift, it does not log predictions, and it does not compare this forest with the PAI logistic study.

---

**Last Updated**: 2026

