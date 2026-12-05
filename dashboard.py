"""
Monitoring Dashboard for Predictive Maintenance ML Pipeline
===========================================================
A Streamlit page that reads static files from artifacts/.
It is not connected to live plant telemetry.

Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import sys

# Set page config
st.set_page_config(
    page_title="Predictive Maintenance - Monitoring Dashboard",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
BASE_DIR = Path(__file__).parent
ARTIFACTS = BASE_DIR / "artifacts"

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .status-good {
        color: #28a745;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


def file_mtime(path: Path) -> float:
    """Cache key. A newer file gets a new read."""
    try:
        return path.stat().st_mtime if path.exists() else 0.0
    except OSError:
        return 0.0


@st.cache_data
def load_json(file_path_str: str, file_mtime: float):
    """Load JSON. file_mtime is part of the cache key."""
    path = Path(file_path_str)
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        return {}
    except Exception as e:
        st.error(f"Error loading {path.name}: {e}")
        return {}


@st.cache_data
def load_csv(file_path_str: str, file_mtime: float):
    """Load CSV. file_mtime is part of the cache key."""
    path = Path(file_path_str)
    try:
        if path.exists():
            return pd.read_csv(path)
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading {path.name}: {e}")
        return pd.DataFrame()


def read_json(path: Path):
    return load_json(str(path), file_mtime(path))


def read_csv(path: Path):
    return load_csv(str(path), file_mtime(path))


def fnr_ratio_message(fnr_info: dict) -> str:
    """Text for the missed-failure ratio. None is not a number."""
    ratio = fnr_info.get("fnr_ratio") if fnr_info else None
    warning = (fnr_info or {}).get("warning", "")
    if ratio is None:
        text = (
            "FNR Ratio: undefined — "
            "at least one product type has zero missed failures."
        )
    else:
        text = f"FNR Ratio: {ratio:.2f}x"
    if warning and ratio is not None:
        return f"{text} - {warning}"
    return text


def subgroup_alert_label(fairness_data: dict) -> str:
    """Name the flag by the field that produced it.

    subgroup_performance_alert is the current heuristic.
    bias_detected is an older file and is not the same rule.
    """
    if not fairness_data:
        return "Product-type report unavailable"
    if "subgroup_performance_alert" in fairness_data:
        if fairness_data["subgroup_performance_alert"]:
            return "Heuristic subgroup performance alert"
        return "No heuristic alert"
    if fairness_data.get("bias_detected"):
        return "Legacy subgroup flag"
    if "bias_detected" in fairness_data:
        return "No legacy subgroup flag"
    return "No heuristic alert"


def drift_chart_columns(frame: pd.DataFrame) -> tuple[str, list[str]]:
    """Bar height uses the Holm p-value. The table keeps the raw value beside it."""
    y_col = "p_value_holm" if "p_value_holm" in frame.columns else "p_value"
    preferred = [
        "feature",
        "drift_detected",
        "p_value",
        "p_value_holm",
        "ks_statistic",
        "train_mean",
        "test_mean",
    ]
    return y_col, [name for name in preferred if name in frame.columns]


def render_file_status():
    """File checks and the clock. Inside the timed block so they refresh with the files."""
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 📁 Data Sources")
        st.info("Loading data from `artifacts/` directory")
        artifacts_status = {
            "Model Metrics": (ARTIFACTS / "model_metrics.json").exists(),
            "Fairness Report": (ARTIFACTS / "fairness_report.json").exists(),
            "Drift Report": (ARTIFACTS / "drift_report.csv").exists(),
            "LIME Metadata": (ARTIFACTS / "lime_meta.json").exists(),
            "SHAP Metadata": (ARTIFACTS / "shap_meta.json").exists(),
        }
        for artifact, available in artifacts_status.items():
            status = "✅" if available else "❌"
            st.text(f"{status} {artifact}")
        st.markdown("---")
        st.markdown(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def get_status_color(value, thresholds):
    """Get status color based on value and thresholds"""
    if value <= thresholds['good']:
        return 'status-good'
    elif value <= thresholds['warning']:
        return 'status-warning'
    else:
        return 'status-error'


def main():
    """Main dashboard function"""
    
    # Header
    st.markdown('<div class="main-header">🔧 Predictive Maintenance - Monitoring Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Dashboard Controls")
        st.markdown("---")
        
        auto_refresh = st.checkbox("Reload artifact files every 30 seconds", value=False)
        st.caption(
            "This page reads static files in artifacts/. "
            "It is not a live connection to plant telemetry. "
            "A checked box schedules another read every 30 seconds. "
            "The session is not frozen while it waits. "
            "A file that changes is read again on the next pass, because the cache key includes its modification time."
        )

    if auto_refresh:
        render_reports_every_30s()
    else:
        render_reports()


def render_reports():
    """Draw the artifact tables. Called on a timer only when the box is checked."""
    render_file_status()
    # Load data
    model_metrics = read_json(ARTIFACTS / "model_metrics.json")
    fairness_data = read_json(ARTIFACTS / "fairness_report.json")
    drift_df = read_csv(ARTIFACTS / "drift_report.csv")
    lime_meta = read_json(ARTIFACTS / "lime_meta.json")
    shap_meta = read_json(ARTIFACTS / "shap_meta.json")
    subgroup_label = subgroup_alert_label(fairness_data)
    
    # Check if data is available
    if not model_metrics and not fairness_data:
        st.warning("⚠️ No model artifacts found. Please run the ML pipeline first: `python run_pipeline.py`")
        st.info("The dashboard will display data once artifacts are generated.")
        return
    
    # ========================================================================
    # SECTION 1: MODEL PERFORMANCE OVERVIEW
    # ========================================================================
    st.header("📈 Model Performance Overview")
    
    col1, col2, col3, col4 = st.columns(4)

    recall = fairness_data.get('overall_recall', 0) if fairness_data else 0
    missed = (1.0 - recall) if fairness_data else None
    with col1:
        st.metric(
            label="Missed-failure rate",
            value=f"{missed:.2%}" if missed is not None else "N/A",
            delta=None
        )

    # Precision metric
    precision = fairness_data.get('overall_precision', 0) if fairness_data else 0
    with col2:
        st.metric(
            label="Precision",
            value=f"{precision:.2%}",
            delta=None
        )
    
    with col3:
        st.metric(
            label="Recall",
            value=f"{recall:.2%}",
            delta=None
        )
    
    # F1 Score metric
    f1 = fairness_data.get('overall_f1', 0) if fairness_data else 0
    with col4:
        st.metric(
            label="F1 Score",
            value=f"{f1:.2%}",
            delta=None
        )

    accuracy = model_metrics.get('accuracy', 0) if model_metrics else 0
    fnr = (fairness_data or {}).get("fnr_analysis", {}).get("fnr_by_type", {})
    if fnr:
        st.caption(
            "False-negative rate by type: "
            f"L {fnr.get('L', 0):.1%}, M {fnr.get('M', 0):.1%}, H {fnr.get('H', 0):.1%}. "
            f"Test accuracy is {accuracy:.2%}. Accuracy is not the headline, because most test runs do not fail. "
            "PR-AUC, Brier score, and calibration error are not in this evidence pack."
        )
    st.markdown("---")

    # ========================================================================
    # SECTION 2: DRIFT DETECTION
    # ========================================================================
    st.header("Train versus holdout distributions")
    st.caption(
        "The file drift_report.csv compares the training split with the holdout split. "
        "It is not longitudinal drift from plant telemetry. "
        "A new report flags a feature only after a Holm adjustment across features."
    )
    
    if not drift_df.empty and 'drift_detected' in drift_df.columns:
        # Drift summary
        drift_count = drift_df['drift_detected'].sum()
        total_features = len(drift_df)
        drift_rate = (drift_count / total_features * 100) if total_features > 0 else 0
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label="Features flagged after Holm",
                value=f"{drift_count}/{total_features}",
                delta=f"{drift_rate:.1f}%"
            )
        
        with col2:
            status_class = get_status_color(drift_rate, {'good': 10, 'warning': 30})
            st.markdown(
                f"**Flagged feature percentage:** <span class='{status_class}'>{drift_rate:.1f}%</span>",
                unsafe_allow_html=True,
            )
        
        y_col, table_cols = drift_chart_columns(drift_df)
        if y_col in drift_df.columns:
            st.subheader("Train versus holdout by feature")
            if y_col == "p_value_holm":
                st.caption(
                    "Bar height is the Holm-adjusted p-value. "
                    "The dashed line is 0.05, and that is the value that sets the flag. "
                    "The table also shows the raw p-value."
                )
                y_label = "Holm-adjusted p-value"
                title = "Train versus holdout (Holm-adjusted p-value)"
            else:
                st.caption(
                    "This file has no p_value_holm column, so the bars are the raw p-value. "
                    "Do not read the flag as a Holm decision."
                )
                y_label = "Raw p-value"
                title = "Train versus holdout (raw p-value; Holm column missing)"
            drift_plot_df = drift_df[["feature", "drift_detected", y_col]].copy()
            drift_plot_df["Status"] = drift_plot_df["drift_detected"].map(
                {True: "Flagged after Holm", False: "Not flagged"}
            )
            fig = px.bar(
                drift_plot_df,
                x="feature",
                y=y_col,
                color="Status",
                color_discrete_map={"Flagged after Holm": "#dc3545", "Not flagged": "#28a745"},
                labels={y_col: y_label, "feature": "Feature"},
                title=title,
            )
            fig.add_hline(
                y=0.05,
                line_dash="dash",
                line_color="orange",
                annotation_text="Holm threshold (0.05)" if y_col == "p_value_holm" else "0.05 line (raw p-value)",
            )
            fig.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("View the train-versus-holdout table"):
                st.dataframe(drift_df[table_cols], use_container_width=True)
        if drift_count == 0:
            st.success("No feature is flagged after the Holm adjustment.")
    else:
        st.info("Train/holdout report unavailable. Run the pipeline to write drift_report.csv.")
    
    st.markdown("---")
    
    # ========================================================================
    # SECTION 3: FAIRNESS ANALYSIS
    # ========================================================================
    st.header("Performance by product type")
    st.caption(
        "L, M, and H are product subgroups, not demographic groups. "
        "A gap across types is a difference in predictive performance, not a demographic-parity finding. "
        "Type M in the stored snapshot has only eight test failures, so its missed-failure rate is uncertain."
    )
    
    if fairness_data and 'by_type' in fairness_data:
        col1, col2 = st.columns(2)

        with col1:
            if subgroup_label == "Heuristic subgroup performance alert":
                st.error(subgroup_label)
            elif subgroup_label == "Legacy subgroup flag":
                st.warning(subgroup_label)
            else:
                st.success(subgroup_label)
            if subgroup_label.startswith("Legacy") or subgroup_label.startswith("No legacy"):
                st.caption(
                    "This file uses the old bias_detected field. "
                    "That flag is not the current heuristic."
                )
            else:
                st.caption(
                    "The alert uses fixed thresholds. It is not a bias test. "
                    "|FPR − FNR| compares two different rates. "
                    "A missed-failure rate above 8% is a performance alert."
                )

        with col2:
            rate_gap = fairness_data.get(
                "cross_type_predicted_positive_rate_gap",
                fairness_data.get("demographic_parity", 0),
            )
            st.metric("Gap in predicted-failure rate across types", f"{rate_gap:.4f}")
        
        # Performance by type
        st.subheader("Performance Metrics by Machine Type")
        
        by_type = fairness_data.get('by_type', {})
        if by_type:
            # Create comparison dataframe
            metrics_df = pd.DataFrame({
                'Type': [],
                'Accuracy': [],
                'Precision': [],
                'Recall': [],
                'F1 Score': [],
                'FNR': []
            })
            
            for machine_type, metrics in by_type.items():
                metrics_df = pd.concat([metrics_df, pd.DataFrame({
                    'Type': [machine_type],
                    'Accuracy': [metrics.get('accuracy', 0)],
                    'Precision': [metrics.get('precision', 0)],
                    'Recall': [metrics.get('recall', 0)],
                    'F1 Score': [metrics.get('f1_score', 0)],
                    'FNR': [metrics.get('false_negative_rate', 0)]
                })], ignore_index=True)
            
            # Display metrics table
            st.dataframe(metrics_df, use_container_width=True)
            
            # Visualization
            col1, col2 = st.columns(2)
            
            with col1:
                # Accuracy comparison
                fig = px.bar(
                    metrics_df,
                    x='Type',
                    y='Accuracy',
                    title="Accuracy by Machine Type",
                    color='Type',
                    color_discrete_map={'L': '#1f77b4', 'M': '#ff7f0e', 'H': '#2ca02c'}
                )
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # FNR comparison (critical for predictive maintenance)
                fig = px.bar(
                    metrics_df,
                    x='Type',
                    y='FNR',
                    title="False Negative Rate by Machine Type (Lower is Better)",
                    color='Type',
                    color_discrete_map={'L': '#1f77b4', 'M': '#ff7f0e', 'H': '#2ca02c'}
                )
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            # FNR Analysis (if available)
            if 'fnr_analysis' in fairness_data:
                st.subheader("⚠️ FNR Disparity Analysis")
                fnr_info = fairness_data['fnr_analysis']
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Min FNR", f"{fnr_info.get('min_fnr', 0):.2%}")
                with col2:
                    st.metric("Max FNR", f"{fnr_info.get('max_fnr', 0):.2%}")
                with col3:
                    st.metric("FNR Difference", f"{fnr_info.get('fnr_difference', 0):.2%}")
                
                st.warning(fnr_ratio_message(fnr_info))
    else:
        st.info("ℹ️ Fairness analysis data not available.")
    
    st.markdown("---")
    
    # ========================================================================
    # SECTION 4: FEATURE IMPORTANCE
    # ========================================================================
    st.header("🎯 Feature Importance")
    
    # Model feature importance
    if model_metrics and 'feature_importance' in model_metrics:
        st.subheader("Model Feature Importance")
        feature_importance = model_metrics['feature_importance']
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'Feature': list(feature_importance.keys()),
            'Importance': list(feature_importance.values())
        }).sort_values('Importance', ascending=False)
        
        # Visualization
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title="Top Features by Importance",
            labels={'Importance': 'Importance Score', 'Feature': 'Feature Name'}
        )
        fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Display table
        with st.expander("📋 View All Feature Importances"):
            st.dataframe(importance_df, use_container_width=True)
    
    # SHAP feature importance (if available)
    if shap_meta and shap_meta.get('global_importance'):
        st.subheader("SHAP Global Feature Importance")
        shap_importance = shap_meta['global_importance']
        
        # Create dataframe
        shap_df = pd.DataFrame({
            'Feature': list(shap_importance.keys()),
            'SHAP Importance': list(shap_importance.values())
        }).sort_values('SHAP Importance', ascending=False)
        
        # Visualization
        fig = px.bar(
            shap_df,
            x='SHAP Importance',
            y='Feature',
            orientation='h',
            title="SHAP Feature Importance",
            labels={'SHAP Importance': 'Mean |SHAP Value|', 'Feature': 'Feature Name'},
            color='SHAP Importance',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Graphviz Decision Tree Visualization (if available)
    graphviz_png_path = ARTIFACTS / "model_decision_tree.png"
    graphviz_dot_path = ARTIFACTS / "model_decision_tree.dot"
    
    if graphviz_png_path.exists() or graphviz_dot_path.exists():
        st.subheader("🌳 Decision Tree Visualization (Graphviz)")
        
        if graphviz_png_path.exists():
            st.image(str(graphviz_png_path), use_container_width=True)
            st.caption(
                "This decision tree visualization shows the decision paths and feature splits used by one "
                "of the trees in the Random Forest ensemble. Each node shows the feature condition, "
                "and the color intensity indicates the class distribution (blue for 'No Failure', "
                "orange for 'Failure'). The tree depth is limited to 5 levels for readability."
            )
        else:
            st.info(
                "Decision tree DOT file available. PNG rendering requires Graphviz system binary installation. "
                f"To generate PNG manually, run: dot -Tpng {graphviz_dot_path.name} -o model_decision_tree.png"
            )
    
    st.markdown("---")
    
    # ========================================================================
    # SECTION 5: SYSTEM HEALTH
    # ========================================================================
    st.header("💚 System Health Status")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Model status
    model_exists = (ARTIFACTS / "rf_model.pkl").exists()
    with col1:
        if model_exists:
            st.success("✅ Model Available")
        else:
            st.error("❌ Model Missing")
    
    # Explainability status
    lime_available = lime_meta and lime_meta.get('explanations')
    shap_available = shap_meta and shap_meta.get('shap_available', False)
    with col2:
        if lime_available and shap_available:
            st.success("✅ LIME + SHAP")
        elif lime_available or shap_available:
            st.warning("⚠️ Partial Explainability")
        else:
            st.error("❌ No Explainability")
    
    drift_available = not drift_df.empty
    with col3:
        if drift_available:
            if drift_count == 0:
                st.success("No features flagged")
            else:
                st.warning(f"{int(drift_count)} features flagged after Holm")
        else:
            st.info("Train/holdout report unavailable")

    fairness_available = bool(fairness_data)
    with col4:
        if fairness_available:
            if subgroup_label == "Heuristic subgroup performance alert":
                st.error(subgroup_label)
            elif subgroup_label == "Legacy subgroup flag":
                st.warning(subgroup_label)
            else:
                st.success(subgroup_label)
        else:
            st.info("Product-type report unavailable")
    
    st.markdown("---")
    
    # ========================================================================
    # SECTION 6: MODEL METADATA
    # ========================================================================
    with st.expander("📊 View Model Metadata"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Training Information")
            if model_metrics:
                st.json({
                    "Train Size": model_metrics.get('train_size', 'N/A'),
                    "Test Size": model_metrics.get('test_size', 'N/A'),
                    "Dataset Size": model_metrics.get('dataset_size', 'N/A'),
                    "Accuracy": f"{model_metrics.get('accuracy', 0):.4f}"
                })
        
        with col2:
            st.subheader("Fairness Metrics")
            if fairness_data:
                st.json({
                    "Subgroup flag": subgroup_alert_label(fairness_data),
                    "Metrics Scope": fairness_data.get('metrics_scope', 'test_only'),
                    "Overall Accuracy": f"{fairness_data.get('overall_accuracy', 0):.4f}",
                    "Cross-product-type predicted-positive-rate gap": (
                        f"{fairness_data.get('cross_type_predicted_positive_rate_gap', fairness_data.get('demographic_parity', 0)):.4f}"
                    ),
                    "Timestamp": fairness_data.get('timestamp', 'N/A')
                })


@st.fragment(run_every="30s")
def render_reports_every_30s():
    """Rerun only this block on a timer. The rest of the session keeps running."""
    render_reports()


if __name__ == "__main__":
    main()

