"""
make_compliance_report.py — v3.0
==================================
Generates a Responsible AI Compliance Report (PDF) with ML pipeline integration.
Uses Random Forest model, LIME explainability, drift detection, and cross-type performance equity analysis.

This script takes all the outputs from the ML pipeline and creates a professional
PDF report that can be shared with stakeholders, auditors, or regulatory bodies.

Author: Predictive Maintenance Team
Version: 3.0
"""

# Standard library imports
from pathlib import Path  # File path handling
import logging  # Logging system
import json  # JSON file reading
import datetime  # Date/time operations
from datetime import timezone  # UTC timezone support

# Data manipulation
import pandas as pd  # Data analysis library

# PDF generation library (ReportLab)
from reportlab.lib.pagesizes import A4  # Standard A4 page size
from reportlab.lib import colors  # Color definitions for PDF
from reportlab.lib.styles import getSampleStyleSheet  # Pre-defined text styles
from reportlab.platypus import (  # PDF content elements
    SimpleDocTemplate,  # Main PDF document template
    Paragraph,  # Text paragraphs
    Spacer,  # Empty space
    Table,  # Data tables
    TableStyle,  # Table formatting
    PageBreak,  # Page breaks
    Image  # Image insertion
)
from reportlab.pdfbase import pdfmetrics  # Font management
from reportlab.pdfbase.ttfonts import TTFont  # TrueType font support

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).parent  # Directory where script is located
ARTIFACTS = BASE_DIR / "artifacts"  # Folder containing ML pipeline outputs
LOG_PATH = BASE_DIR / "logs" / "alert_logs.csv"  # Human oversight logs
REPORT_PATH = BASE_DIR / "compliance_report.pdf"  # Output PDF file path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def safe_load_json(path):
    """
    Safely load a JSON file.
    
    This function handles errors gracefully - if a file doesn't exist or is corrupted,
    it returns an empty dictionary instead of crashing the program.
    
    Parameters:
        path: Path to the JSON file
    
    Returns:
        Dictionary with file contents, or empty dict if file not found/error
    """
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            logging.warning(f"File not found: {path.name}")
            return {}
    except Exception as e:
        logging.error(f"Error loading JSON {path.name}: {e}")
        return {}

def safe_load_csv(path):
    """
    Safely load a CSV file.
    
    Similar to safe_load_json, but for CSV files. Returns empty DataFrame if error.
    
    Parameters:
        path: Path to the CSV file
    
    Returns:
        pandas DataFrame with file contents, or empty DataFrame if error
    """
    try:
        if path.exists():
            return pd.read_csv(path)
        else:
            logging.warning(f"CSV not found: {path.name}")
            return pd.DataFrame()
    except Exception as e:
        logging.error(f"Error reading CSV {path.name}: {e}")
        return pd.DataFrame()

def build_table_from_df(df, max_rows=10):
    """
    Convert a pandas DataFrame into a formatted PDF table.
    
    This function takes data and creates a nicely formatted table for the PDF report.
    It limits the number of rows to keep tables readable.
    
    Parameters:
        df: pandas DataFrame to convert
        max_rows: Maximum number of rows to display (default: 10)
    
    Returns:
        ReportLab Table object ready to add to PDF
    """
    styles = getSampleStyleSheet()
    
    # Handle empty data
    if df.empty:
        return Paragraph("No data available.", styles["BodyText"])
    
    # Limit rows and format numbers
    df_display = df.head(max_rows).copy()
    
    # Format numeric columns to 4 decimal places
    for col in df_display.select_dtypes(include=['float64']).columns:
        df_display[col] = df_display[col].apply(
            lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"
        )
    
    # Convert DataFrame to list format (header + rows)
    data = [df_display.columns.tolist()] + df_display.astype(str).values.tolist()
    
    # Create table
    table = Table(data)
    
    # Apply styling: header row with dark background, alternating row colors
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),  # Header background
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),  # Header text color
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),  # Center all cells
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),  # Bold header
        ("FONTSIZE", (0, 0), (-1, 0), 10),  # Header font size
        ("BOTTOMPADDING", (0, 0), (-1, 0), 12),  # Header padding
        ("BACKGROUND", (0, 1), (-1, -1), colors.beige),  # Body background
        ("GRID", (0, 0), (-1, -1), 1, colors.grey),  # Grid lines
        ("FONTSIZE", (0, 1), (-1, -1), 9),  # Body font size
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8f9fa")]),  # Alternating rows
    ]))
    return table

def build_summary(drift_df, fairness_data, lime_meta, shap_meta, model_metrics):
    """
    Build executive summary from all ML artifacts.
    
    This function creates a high-level summary that appears at the top of the report.
    It extracts key metrics from all the different analyses.
    
    Parameters:
        drift_df: DataFrame with drift detection results
        fairness_data: Dictionary with cross-type performance equity analysis results
        lime_meta: Dictionary with LIME explanation metadata
        shap_meta: Dictionary with SHAP explanation metadata
        model_metrics: Dictionary with model performance metrics
    
    Returns:
        Dictionary with summary information formatted for display
    """
    # Calculate drift statistics
    try:
        if not drift_df.empty and 'drift_detected' in drift_df.columns:
            drift_rate = f"{(drift_df['drift_detected'].mean() * 100):.1f}%"
            drift_count = int(drift_df['drift_detected'].sum())
            total_features = len(drift_df)
        else:
            drift_rate = "N/A"
            drift_count = 0
            total_features = 0
    except Exception as e:
        logging.warning(f"Error calculating drift: {e}")
        drift_rate = "N/A"
        drift_count = 0
        total_features = 0

    # Determine fairness status
    if not fairness_data:
        fairness_flag = "N/A"
    elif fairness_data.get("subgroup_performance_alert", fairness_data.get("bias_detected")):
        fairness_flag = "Heuristic subgroup performance alert"
    else:
        fairness_flag = "No heuristic alert"
    
    # Check if explanations are available (LIME or SHAP)
    lime_available = lime_meta and lime_meta.get("explanations")
    # SHAP is available if shap_available flag is True, or if explanations exist, or if global_importance exists
    shap_available = (shap_meta and 
                     (shap_meta.get("shap_available", False) or 
                      bool(shap_meta.get("explanations")) or 
                      bool(shap_meta.get("global_importance"))))
    
    if lime_available and shap_available:
        explainability = "LIME + SHAP ✅"
    elif lime_available:
        explainability = "LIME only ✅"
    elif shap_available:
        explainability = "SHAP only ✅"
    else:
        explainability = "Missing ⚠️"
    
    # Extract model accuracy (test set)
    test_accuracy = (f"{model_metrics.get('accuracy', 0) * 100:.2f}%" 
                    if model_metrics else "N/A")
    
    # Fairness overall_* is computed on the held-out test set only.
    fairness_test_accuracy = (f"{fairness_data.get('overall_accuracy', 0) * 100:.2f}%" 
                            if fairness_data else "N/A")
    
    # Extract additional metrics from fairness report
    precision = (f"{fairness_data.get('overall_precision', 0) * 100:.2f}%" 
                if fairness_data else "N/A")
    recall = (f"{fairness_data.get('overall_recall', 0) * 100:.2f}%" 
             if fairness_data else "N/A")
    f1_score = (f"{fairness_data.get('overall_f1', 0) * 100:.2f}%" 
               if fairness_data else "N/A")
    
    # Extract demographic parity (cross-type performance equity metric)
    rate_gap_value = 0
    if fairness_data:
        rate_gap_value = fairness_data.get(
            "cross_type_predicted_positive_rate_gap",
            fairness_data.get("demographic_parity", 0),
        )
    demographic_parity = f"{rate_gap_value * 100:.2f}%" if fairness_data else "N/A"

    fnr_by_type = "N/A"
    if fairness_data and fairness_data.get("fnr_analysis"):
        rates = fairness_data["fnr_analysis"].get("fnr_by_type", {})
        parts = [f"{kind} {rates[kind]:.1%}" for kind in ("L", "M", "H") if kind in rates]
        if parts:
            fnr_by_type = ", ".join(parts)

    # Return summary dictionary (test-set metrics only — do not reintroduce train+test accuracy)
    return {
        "False negative rate by type": fnr_by_type,
        "Test Set Accuracy": test_accuracy,
        "Fairness Accuracy (test set)": fairness_test_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1_score,
        "Drift": f"{drift_rate} ({drift_count}/{total_features} features)",
        "Cross-Type Performance Equity": fairness_flag,
        "Cross-product-type predicted-positive-rate gap": demographic_parity,
        "Explainability": explainability,
        "Timestamp": datetime.datetime.now(timezone.utc).isoformat()
    }

def format_fairness_table(fairness_data):
    """
    Format cross-type performance equity data as a table for PDF display.
    
    Converts the cross-type performance equity analysis results into a readable table format.
    
    Parameters:
        fairness_data: Dictionary containing cross-type performance equity metrics by machine type
    
    Returns:
        List of lists representing table rows, or None if no data
    """
    if not fairness_data or "by_type" not in fairness_data:
        return None
    
    # Create header row
    rows = [["Type", "Accuracy", "Precision", "Recall", "F1", 
             "Actual FR", "Predicted FR", "FPR", "FNR"]]
    
    # Add data rows for each machine type (L, M, H)
    for machine_type in ['L', 'M', 'H']:  # Ensure consistent order
        if machine_type in fairness_data["by_type"]:
            metrics = fairness_data["by_type"][machine_type]
            rows.append([
                machine_type,
                f"{metrics['accuracy']:.2%}",  # Format as percentage
                f"{metrics['precision']:.2%}",
                f"{metrics['recall']:.2%}",
                f"{metrics['f1_score']:.2%}",
                f"{metrics['actual_failure_rate']:.2%}",
                f"{metrics['predicted_failure_rate']:.2%}",
                f"{metrics['false_positive_rate']:.2%}",
                f"{metrics['false_negative_rate']:.2%}"
            ])
    
    return rows

# ============================================================================
# MAIN REPORT GENERATION
# ============================================================================
def main():
    """
    Main function that generates the compliance report PDF.
    
    This function:
    1. Loads all artifacts from the ML pipeline
    2. Builds the PDF document section by section
    3. Saves the final report
    
    The report includes:
    - Executive Summary
    - Model Performance
    - Governance Overview
    - Drift Detection Results
    - Cross-Type Performance Equity Assessment
    - Explainability (LIME) - Section 5a
    - Explainability (SHAP) - Section 5b
    - Human Oversight Logs
    - Compliance Notes
    """
    # Initialize PDF document
    styles = getSampleStyleSheet()  # Get default styles
    doc = SimpleDocTemplate(str(REPORT_PATH), pagesize=A4)  # Create PDF document
    story = []  # List to hold all PDF content elements

    # ========================================================================
    # LOAD ARTIFACTS
    # ========================================================================
    logging.info("Loading ML artifacts...")
    lime_meta = safe_load_json(ARTIFACTS / "lime_meta.json")  # LIME explanations
    shap_meta = safe_load_json(ARTIFACTS / "shap_meta.json")  # SHAP explanations
    drift_df = safe_load_csv(ARTIFACTS / "drift_report.csv")  # Drift detection results
    fairness_data = safe_load_json(ARTIFACTS / "fairness_report.json")  # Cross-type performance equity analysis
    model_metrics = safe_load_json(ARTIFACTS / "model_metrics.json")  # Model performance
    logs_df = safe_load_csv(LOG_PATH)  # Human oversight logs (may not exist)

    # ========================================================================
    # BUILD PDF CONTENT
    # ========================================================================
    
    # Title Page
    story.append(Paragraph("<b>Responsible AI Compliance Report</b>", styles["Title"]))
    story.append(Paragraph("<i>Predictive Maintenance System</i>", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Executive Summary
    summary = build_summary(drift_df, fairness_data, lime_meta, shap_meta, model_metrics)
    story.append(Paragraph("<b>Executive Summary</b>", styles["Heading2"]))
    story.append(Paragraph(f"""
    <b>Report Date:</b> {summary['Timestamp']}<br/>
    <b>False negative rate by type (missed failures):</b> {summary['False negative rate by type']}<br/>
    <b>Recall:</b> {summary['Recall']}<br/>
    <b>Precision:</b> {summary['Precision']}<br/>
    <b>F1 Score:</b> {summary['F1 Score']}<br/>
    <b>Test set accuracy, not the headline:</b> {summary['Test Set Accuracy']}<br/>
    Failures are rare, so a model that always says the machine survives is already accurate on most runs. Read the missed-failure rate before the accuracy.<br/>
    PR-AUC, Brier score, and expected calibration error are not in this evidence pack, so this report does not quote them.<br/>
    <b>Train versus holdout differences:</b> {summary['Drift']}<br/>
    <b>Cross-Type Performance Equity:</b> {summary['Cross-Type Performance Equity']}<br/>
    <b>Cross-product-type predicted-positive-rate gap:</b> {summary['Cross-product-type predicted-positive-rate gap']}<br/>
    <b>Explainability:</b> {summary['Explainability']}<br/>
    """, styles["BodyText"]))
    story.append(Spacer(1, 12))

    # Model Performance Section
    story.append(Paragraph("<b>1. Model Performance</b>", styles["Heading3"]))
    if model_metrics:
        # Both model_metrics and fairness_report accuracy are from the held-out test set.
        story.append(Paragraph(f"""
        <b>Test Set Accuracy:</b> {model_metrics.get('accuracy', 0):.2%}<br/>
        <b>Training Samples:</b> {model_metrics.get('train_size', 'N/A')}<br/>
        <b>Test Samples:</b> {model_metrics.get('test_size', 'N/A')}<br/>
        <b>Dataset Note:</b> AI4I 2020 is a low-noise synthetic dataset with an imbalanced failure target, designed for academic benchmarking. The stored test split has 61 failures in 2,000 runs (3.05 percent). Report that leakage-safe figure, not a historical ~99% leakage artifact.<br/>
        <b>Note:</b> Overall accuracy in Section 4 (Cross-Type Performance Equity) is calculated on the same held-out test split (`metrics_scope=test_only`).<br/>
        """, styles["BodyText"]))
        
        # Feature importance (which features matter most)
        if "feature_importance" in model_metrics:
            story.append(Paragraph("<b>Top Feature Importances:</b>", styles["BodyText"]))
            importances = sorted(
                model_metrics["feature_importance"].items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]  # Top 5 features
            
            # Validate feature importances sum to ~1.0
            total_importance = sum(model_metrics["feature_importance"].values())
            if abs(total_importance - 1.0) > 0.01:
                logging.warning(f"Feature importances sum to {total_importance:.4f}, expected ~1.0")
            
            # Map feature names for readability
            feature_name_map = {
                "Type_encoded": "Type (L/M/H)",
                "Type": "Type (L/M/H)",
                "Air temperature [K]": "Air temperature [K]",
                "Process temperature [K]": "Process temperature [K]",
                "Temp_diff": "Temperature Difference",
                "Rotational speed [rpm]": "Rotational speed [rpm]",
                "Torque [Nm]": "Torque [Nm]",
                "Tool wear [min]": "Tool wear [min]",
                "Power [W]": "Power [W]",
                "Tool_wear_Torque": "Tool Wear × Torque",
            }
            
            importance_text = "<br/>".join([
                f"• {feature_name_map.get(feat, feat)}: {imp:.4f} ({imp*100:.2f}%)" 
                for feat, imp in importances
            ])
            story.append(Paragraph(importance_text, styles["BodyText"]))
            story.append(Paragraph(
                f"<i>Note: Feature importances sum to {total_importance:.4f} (expected ~1.0)</i>",
                styles["BodyText"]
            ))
    else:
        story.append(Paragraph("Model metrics not available.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    # Governance Overview Section
    story.append(Paragraph("<b>2. Governance Overview</b>", styles["Heading3"]))
    story.append(Paragraph("""
    The Predictive Maintenance AI system records what this repository actually runs. A later section repeats the same split between implemented and not implemented.
    • <b>Pre-development:</b> Cross-type performance equity and safety requirements are written down. The table is a synthetic, low-noise dataset with an imbalanced failure target. The stored test split has 61 failures in 2,000 runs, which is 3.05 percent. It is not a balanced dataset.<br/>
    • <b>Development:</b> Random Forest. LIME and SHAP run only if those libraries are installed, and only for sample rows. They are not attached to every prediction.<br/>
    • <b>Deployment:</b> No gate blocks a prediction until a person approves it. A file of example rows is not an audit log of real decisions.<br/>
    • <b>Post-deployment:</b> There is no continuous monitor of plant telemetry. The next section compares the training split with the holdout.<br/>
    • <b>Model Type:</b> Random Forest Classifier (100 trees, max depth 10)<br/>
    • <b>Features Used:</b> Type (L/M/H), Air Temperature, Process Temperature, Temperature Difference, Rotational Speed, Torque, Tool Wear, Power, Tool Wear×Torque. Identity columns (UDI, Product ID), failure-mode flags (TWF/HDF/PWF/OSF/RNF), and OSF_risk (label reconstruction) are excluded.<br/>
    • <b>Split protocol:</b> GroupShuffleSplit by UDI; encoder / imputer / scaler fit on train only; metrics reported on the test set.<br/>
    • <b>Domain Knowledge:</b> Features engineered from sensors (HDF/PWF/OSF physics) without copying the synthetic labeling thresholds<br/>
    • <b>Failure Modes:</b> TWF (120 cases), HDF (115), PWF (95), OSF (98), RNF (5)<br/>
    """, styles["BodyText"]))
    story.append(Spacer(1, 12))

    # Drift Detection Section
    story.append(Paragraph("<b>3. Train versus holdout distributions</b>", styles["Heading3"]))
    story.append(Paragraph(
        "This section compares the training split with the holdout split. "
        "It is not monitoring after deployment. "
        "A feature is flagged when p_value_holm is below 0.05. "
        "p_value is the raw Kolmogorov-Smirnov value and does not set the flag by itself.",
        styles["BodyText"]
    ))
    if not drift_df.empty:
        drift_detected_count = (drift_df['drift_detected'].sum()
                               if 'drift_detected' in drift_df.columns else 0)
        story.append(Paragraph(
            f"Compared features: {len(drift_df)} | Features flagged: {int(drift_detected_count)}",
            styles["BodyText"]
        ))
        columns = [name for name in ["feature", "drift_detected", "p_value", "p_value_holm"]
                   if name in drift_df.columns]
        if columns:
            story.append(build_table_from_df(drift_df[columns].copy(), max_rows=10))
        if "p_value_holm" not in drift_df.columns:
            story.append(Paragraph(
                "This file has no p_value_holm column, so its flag cannot be read as a Holm decision.",
                styles["BodyText"]
            ))
    else:
        story.append(Paragraph("No train-versus-holdout report found.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    # Cross-Type Performance Equity Assessment Section
    story.append(Paragraph("<b>4. Cross-Type Performance Equity Assessment</b>", styles["Heading3"]))
    story.append(Paragraph(
        "<b>Note:</b> Machine types (L/M/H) represent product classes, not protected attributes. "
        "This cross-type performance equity analysis measures performance equity across product variants.",
        styles["BodyText"]
    ))
    story.append(Spacer(1, 6))
    if fairness_data:
        story.append(Paragraph(
            f"<b>Overall Model Performance (test set):</b> Accuracy: {fairness_data.get('overall_accuracy', 0):.2%}, "
            f"Precision: {fairness_data.get('overall_precision', 0):.2%}, "
            f"Recall: {fairness_data.get('overall_recall', 0):.2%}, "
            f"F1: {fairness_data.get('overall_f1', 0):.2%}",
            styles["BodyText"]
        ))
        story.append(Paragraph(
            "<b>Note:</b> These fairness metrics are calculated on the held-out test set only "
            "(grouped split by UDI). They are not mixed with training rows.",
            styles["BodyText"]
        ))
        story.append(Paragraph(
            f"<b>Subgroup performance alert (heuristic):</b> "
            f"{'Yes' if fairness_data.get('subgroup_performance_alert', fairness_data.get('bias_detected')) else 'No'}. "
            "The thresholds are fixed rules, not a bias test. "
            "Comparing FPR with FNR uses different denominators. "
            "A missed-failure rate above 8% is a performance alert.",
            styles["BodyText"]
        ))
        story.append(Paragraph(
            f"<b>Cross-product-type predicted-positive-rate gap:</b> "
            f"{fairness_data.get('cross_type_predicted_positive_rate_gap', fairness_data.get('demographic_parity', 0)):.4f} "
            f"(difference in predicted-failure rates across product types L, M, and H, not demographic groups)",
            styles["BodyText"]
        ))
        story.append(Paragraph(
            "<b>Note:</b> Expected type distribution: L (50%), M (30%), H (20%)",
            styles["BodyText"]
        ))
        story.append(Spacer(1, 6))
        
        # CRITICAL: Check for FNR (False Negative Rate) disparities
        # FNR is the costliest error in predictive maintenance (missed failures)
        if fairness_data.get("fnr_analysis"):
            fnr_info = fairness_data["fnr_analysis"]
            story.append(Spacer(1, 6))
            story.append(Paragraph(
                "<b>⚠️ CRITICAL: False Negative Rate (FNR) Disparity Detected</b>",
                styles["Heading4"]
            ))
            story.append(Paragraph(
                "False Negative Rate (FNR) measures missed failures—the costliest error in predictive maintenance. "
                "Missed failures can lead to equipment damage, safety risks, and unexpected downtime.",
                styles["BodyText"]
            ))
            story.append(Spacer(1, 6))
            
            # Display FNR metrics
            fnr_by_type = fnr_info.get("fnr_by_type", {})
            by_type = fairness_data.get("by_type", {})
            fnr_text = "<b>FNR by product type:</b><br/>"
            for machine_type in ['L', 'M', 'H']:
                if machine_type in fnr_by_type:
                    fnr_val = fnr_by_type[machine_type]
                    detail = by_type.get(machine_type, {})
                    wilson = detail.get("false_negative_rate_wilson_95")
                    failures = detail.get("failure_count")
                    wilson_text = ""
                    if isinstance(wilson, list) and len(wilson) == 2:
                        wilson_text = f", Wilson 95% {wilson[0]:.1%} to {wilson[1]:.1%}"
                    count_text = f", {failures} failures" if failures is not None else ""
                    fnr_text += (
                        f"• Type {machine_type}: {fnr_val:.2%} missed failures"
                        f"{count_text}{wilson_text}<br/>"
                    )
            
            story.append(Paragraph(fnr_text, styles["BodyText"]))
            story.append(Spacer(1, 6))
            
            # Display disparity metrics
            ratio = fnr_info.get("fnr_ratio")
            if ratio is None:
                ratio_line = "undefined, because a product type has a missed-failure rate of zero"
            else:
                ratio_line = f"{ratio:.2f} times the lowest"
            story.append(Paragraph(
                f"<b>FNR comparison:</b><br/>"
                f"• Range: {fnr_info.get('min_fnr', 0):.2%} - {fnr_info.get('max_fnr', 0):.2%}<br/>"
                f"• Difference: {fnr_info.get('fnr_difference', 0):.2%} "
                f"({fnr_info.get('fnr_difference', 0)*100:.2f} percentage points)<br/>"
                f"• Ratio: {ratio_line}<br/>"
                "These cutoffs are heuristics. A wide Wilson interval means the rate is unstable.",
                styles["BodyText"]
            ))
            story.append(Spacer(1, 6))
            
            story.append(Paragraph(
                "L, M, and H are product subgroups, not demographic groups. "
                "A difference in missed-failure rate is a performance gap. "
                "A small failure count, especially for Type M and Type H in the stored snapshot, makes the rate unstable. "
                "Scarcity is a hypothesis. This report does not treat it as the demonstrated cause, "
                "and it does not set a minimum of 50–100 Type H failures. That figure was not derived from a power calculation.",
                styles["BodyText"]
            ))
            story.append(Spacer(1, 12))
        
        # Cross-type performance equity table by machine type
        fairness_table_data = format_fairness_table(fairness_data)
        if fairness_table_data:
            fairness_table = Table(fairness_table_data)
            fairness_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                ("GRID", (0, 0), (-1, -1), 1, colors.grey),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
            ]))
            story.append(fairness_table)
    else:
        story.append(Paragraph("No cross-type performance equity data available.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    # Explainability Section (LIME)
    story.append(Paragraph("<b>5a. Explainability (LIME)</b>", styles["Heading3"]))
    if lime_meta and lime_meta.get("explanations"):
        story.append(Paragraph(
            f"<b>Features Analyzed:</b> {len(lime_meta.get('feature_names', []))}",
            styles["BodyText"]
        ))
        story.append(Paragraph(
            f"<b>Model Classes:</b> {', '.join(lime_meta.get('class_names', []))}",
            styles["BodyText"]
        ))
        
        # Show explanations for each sample type (failure and non-failure)
        for exp_data in lime_meta["explanations"]:
            sample_type = exp_data.get("sample_type", "unknown")
            story.append(Paragraph(f"<b>Sample Type: {sample_type.upper()}</b>", styles["BodyText"]))
            
            # Show top contributing features
            explanations = sorted(
                exp_data.get("explanations", []),
                key=lambda x: abs(x["importance"]),
                reverse=True
            )[:5]  # Top 5 features
            exp_text = "<br/>".join([
                f"• {exp['feature']}: {exp['importance']:.4f}" 
                for exp in explanations
            ])
            story.append(Paragraph(exp_text, styles["BodyText"]))
            
            # Show prediction probabilities
            pred = exp_data.get("prediction", {})
            story.append(Paragraph(
                f"<b>Prediction:</b> No Failure: {pred.get('no_failure_prob', 0):.2%}, "
                f"Failure: {pred.get('failure_prob', 0):.2%}",
                styles["BodyText"]
            ))
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("LIME metadata not available.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    # SHAP Explainability Section
    story.append(Paragraph("<b>5b. Explainability (SHAP)</b>", styles["Heading3"]))
    # Check if SHAP is available (via flag, explanations, or global_importance)
    if shap_meta and (shap_meta.get("shap_available", False) or 
                      shap_meta.get("explanations") or 
                      shap_meta.get("global_importance")):
        story.append(Paragraph(
            f"<b>Features Analyzed:</b> {len(shap_meta.get('feature_names', []))}",
            styles["BodyText"]
        ))
        
        explanations_count = len(shap_meta.get("explanations", []))
        if explanations_count > 0:
            story.append(Paragraph(
                f"<b>Explanations Generated:</b> {explanations_count}",
                styles["BodyText"]
            ))
        else:
            story.append(Paragraph(
                "<b>Note:</b> Global feature importance available. Individual sample explanations not generated.",
                styles["BodyText"]
            ))
        
        # Show global importance (always show if available)
        if shap_meta.get("global_importance"):
            story.append(Paragraph("<b>Global Feature Importance (SHAP):</b>", styles["BodyText"]))
            global_imp = shap_meta["global_importance"]
            sorted_features = sorted(global_imp.items(), key=lambda x: x[1], reverse=True)[:5]
            for feat, imp in sorted_features:
                story.append(Paragraph(
                    f"  • {feat}: {imp:.4f}",
                    styles["BodyText"]
                ))
            story.append(Spacer(1, 6))
        
        # Insert SHAP visualization images
        shap_feature_importance_path = ARTIFACTS / "shap_feature_importance.png"
        shap_summary_plot_path = ARTIFACTS / "shap_summary_plot_custom.png"
        
        # Add SHAP Feature Importance bar chart
        if shap_feature_importance_path.exists():
            try:
                story.append(Paragraph("<b>SHAP Feature Importance Visualization:</b>", styles["BodyText"]))
                story.append(Spacer(1, 6))
                # Create image with appropriate size for A4 page (width ~18cm max, maintain aspect ratio)
                # A4 width: 21cm, leave margins: use 18cm max width
                img_width = 18 * 28.35  # 18cm in points (1cm = 28.35 points)
                img_height = 10.8 * 28.35  # Maintain 5:3 aspect ratio
                shap_img1 = Image(str(shap_feature_importance_path), width=img_width, height=img_height)
                shap_img1.hAlign = 'CENTER'  # Center the image
                story.append(shap_img1)
                story.append(Spacer(1, 12))
                logging.info("✓ SHAP feature importance image added to report")
            except Exception as e:
                logging.warning(f"Could not add SHAP feature importance image: {e}")
                story.append(Paragraph(
                    "<i>Note: SHAP feature importance chart available but could not be embedded.</i>",
                    styles["BodyText"]
                ))
        
        # Add SHAP Summary Plot
        if shap_summary_plot_path.exists():
            try:
                story.append(Paragraph("<b>SHAP Summary Plot (All Features):</b>", styles["BodyText"]))
                story.append(Spacer(1, 6))
                # Create image with appropriate size for A4 page (width ~18cm max, maintain aspect ratio)
                # A4 width: 21cm, leave margins: use 18cm max width
                img_width = 18 * 28.35  # 18cm in points
                img_height = 15.4 * 28.35  # Maintain aspect ratio (slightly taller for summary plot)
                shap_img2 = Image(str(shap_summary_plot_path), width=img_width, height=img_height)
                shap_img2.hAlign = 'CENTER'  # Center the image
                story.append(shap_img2)
                story.append(Spacer(1, 12))
                logging.info("✓ SHAP summary plot image added to report")
            except Exception as e:
                logging.warning(f"Could not add SHAP summary plot image: {e}")
                story.append(Paragraph(
                    "<i>Note: SHAP summary plot available but could not be embedded.</i>",
                    styles["BodyText"]
                ))
        
        # Show sample explanations (only if they exist)
        explanations = shap_meta.get("explanations", [])
        if explanations:
            for exp in explanations[:2]:
                story.append(Spacer(1, 6))
                story.append(Paragraph(
                    f"<b>Sample ({exp.get('sample_type', 'unknown')}):</b>",
                    styles["BodyText"]
                ))
                # Handle base_value which might be float, list, or array
                base_val = exp.get('base_value', 'N/A')
                if isinstance(base_val, (list, tuple)):
                    base_val = base_val[1] if len(base_val) > 1 else (base_val[0] if len(base_val) > 0 else 'N/A')
                if isinstance(base_val, (int, float)):
                    base_val_str = f"{base_val:.4f}"
                else:
                    base_val_str = str(base_val)
                
                story.append(Paragraph(
                    f"Base Value: {base_val_str}, "
                    f"Prediction: {exp.get('prediction', {}).get('failure_prob', 0):.2%} failure probability",
                    styles["BodyText"]
                ))
                
                # Top contributing features
                contributions = exp.get("feature_contributions", [])
                sorted_contrib = sorted(contributions, key=lambda x: abs(x.get("shap_value", 0)), reverse=True)[:5]
                story.append(Paragraph("<b>Top Contributing Features:</b>", styles["BodyText"]))
                for contrib in sorted_contrib:
                    shap_val = contrib.get("shap_value", 0)
                    feat_name = contrib.get("feature", "Unknown")
                    story.append(Paragraph(
                        f"  • {feat_name}: {shap_val:+.4f}",
                        styles["BodyText"]
                    ))
                story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("SHAP metadata not available.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    # Graphviz Decision Tree Visualization Section
    story.append(Paragraph("<b>5c. Decision Tree Visualization (Graphviz)</b>", styles["Heading3"]))
    graphviz_png_path = ARTIFACTS / "model_decision_tree.png"
    graphviz_dot_path = ARTIFACTS / "model_decision_tree.dot"
    
    if graphviz_png_path.exists():
        try:
            # Add decision tree image
            img = Image(str(graphviz_png_path), width=6*72, height=4*72)  # 6x4 inches
            story.append(img)
            story.append(Spacer(1, 6))
            story.append(Paragraph(
                "This decision tree visualization shows the decision paths and feature splits used by one "
                "of the trees in the Random Forest ensemble. Each node shows the feature condition, "
                "and the color intensity indicates the class distribution (blue for 'No Failure', "
                "orange for 'Failure'). The tree depth is limited to 5 levels for readability.",
                styles["BodyText"]
            ))
        except Exception as e:
            logging.warning(f"Could not add Graphviz PNG to report: {e}")
            story.append(Paragraph(
                f"Decision tree PNG visualization available at: {graphviz_png_path.name}",
                styles["BodyText"]
            ))
    elif graphviz_dot_path.exists():
        story.append(Paragraph(
            "Decision tree DOT file available. PNG rendering requires Graphviz system binary installation. "
            f"DOT file location: {graphviz_dot_path.name}",
            styles["BodyText"]
        ))
        story.append(Paragraph(
            "To generate PNG manually, run: dot -Tpng model_decision_tree.dot -o model_decision_tree.png",
            styles["BodyText"]
        ))
    else:
        story.append(Paragraph(
            "Decision tree visualization not available. Graphviz export may not have been generated during model training.",
            styles["BodyText"]
        ))
    story.append(Spacer(1, 12))

    # Human Oversight Logs Section
    story.append(Paragraph("<b>6. Human Oversight Logs</b>", styles["Heading3"]))
    if not logs_df.empty:
        story.append(Paragraph(
            "<i>These rows are an example. They are not a record of real decisions, "
            "and this repository does not require a person to approve a prediction.</i>",
            styles["BodyText"]
        ))
        story.append(Spacer(1, 6))
        story.append(Paragraph(f"Total logged decisions: {len(logs_df)}", styles["BodyText"]))
        # Show all entries (limited to fit on PDF)
        max_log_rows = min(3, len(logs_df))  # Show max 3 entries to fit on PDF
        story.append(build_table_from_df(logs_df.head(max_log_rows)))
    else:
        story.append(Paragraph(
            "No rows in the log file. That shows no decision was recorded there. "
            "It does not show that no intervention happened.", 
            styles["BodyText"]
        ))
    story.append(Spacer(1, 12))

    # Compliance Notes Section
    story.append(Paragraph("<b>7. Compliance Notes</b>", styles["Heading3"]))
    story.append(Paragraph(
        "<b>Status of each statement.</b> Implemented means the repository runs it. "
        "Not implemented means the sentence is not a control in this code.",
        styles["BodyText"]
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph("""
    • <b>Implemented:</b> Grouped split by UDI, train-only encoder / imputer / scaler, and exclusion of identity and failure-mode columns.<br/>
    • <b>Implemented, with a limit:</b> Kolmogorov-Smirnov comparison of the training split with the holdout, with a Holm adjustment across features. This is not plant telemetry and it does not retrain the model.<br/>
    • <b>Optional and partial:</b> LIME and SHAP run only if those libraries are installed, and only for sample rows. They are not attached to every prediction.<br/>
    • <b>Not implemented:</b> A gate that blocks a critical prediction until a person approves it.<br/>
    • <b>Not implemented:</b> A 15-year retention mechanism. No such scheduler or archive exists in this repository.<br/>
    • <b>Not implemented:</b> Quarterly retraining, or retraining when a drift rate passes 30 percent.<br/>
    • <b>Illustrative:</b> Rows in the human-oversight log, when the file is an example rather than a record of real decisions.<br/>
    """, styles["BodyText"]))

    # End of report
    story.append(PageBreak())
    story.append(Paragraph("<i>End of Compliance Report</i>", styles["Normal"]))
    story.append(Paragraph(
        f"Generated: {datetime.datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}", 
        styles["Normal"]
    ))

    # ========================================================================
    # GENERATE PDF
    # ========================================================================
    try:
        doc.build(story)  # Build and save the PDF
        logging.info(f"✅ Compliance report generated successfully: {REPORT_PATH.name}")
        logging.info(f"📄 Report location: {REPORT_PATH.absolute()}")
    except Exception as e:
        logging.error(f"❌ Critical error building report: {e}")
        raise

# ============================================================================
# SCRIPT ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    # Ensure directories exist
    ARTIFACTS.mkdir(exist_ok=True)
    (BASE_DIR / "logs").mkdir(exist_ok=True)
    main()

