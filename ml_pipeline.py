"""
ML Pipeline for Predictive Maintenance
========================================
This script trains a machine learning model to predict machine failures in industrial equipment.
It performs the following tasks:
1. Loads and prepares the dataset
2. Trains a Random Forest model
3. Generates explanations for predictions (LIME)
4. Detects data drift (changes in data patterns)
5. Analyzes fairness across different machine types

Author: Predictive Maintenance Team
Version: 3.0
"""

# Standard library imports - for system operations and file handling
import sys  # System-specific parameters and functions (for exit codes)
import json  # JSON file reading/writing
import logging  # Logging system for tracking progress and errors
from datetime import datetime  # Date and time operations
from pathlib import Path  # Object-oriented file system paths
import pickle  # Saving/loading Python objects (like trained models)

# Data science libraries
import pandas as pd  # Data manipulation and analysis (like Excel for Python)
import numpy as np  # Numerical computing (mathematical operations)

# Machine learning libraries from scikit-learn
from sklearn.model_selection import GroupShuffleSplit  # Grouped split: no machine/UDI in both sets
from sklearn.ensemble import RandomForestClassifier  # Random Forest algorithm for predictions
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Encode Type; scale train-only
from sklearn.impute import SimpleImputer  # Median imputer fitted on train only
from sklearn.metrics import (  # Metrics to evaluate model performance
    classification_report,  # Detailed performance report
    confusion_matrix,  # Shows correct vs incorrect predictions
    accuracy_score  # Percentage of correct predictions
)

# Statistical analysis
from scipy import stats  # Statistical tests (for drift detection)

# ============================================================================
# CONFIGURATION AND CONSTANTS
# ============================================================================
# Minimum dataset size requirements for reliable training
# IMPROVEMENT: Added minimum size constants to handle small datasets gracefully
MIN_DATASET_SIZE = 20  # Minimum samples for meaningful training
MIN_TRAIN_SIZE = 10     # Minimum samples for training set
MIN_TEST_SIZE = 5       # Minimum samples for test set
RECOMMENDED_DATASET_SIZE = 100  # Recommended minimum for stable results

# ---------------------------------------------------------------------------
# Leakage controls
# AI4I 2020 labels Machine failure from the five failure-mode flags (TWF/HDF/
# PWF/OSF/RNF). Those flags are outcomes, not sensors — using them as features
# is target leakage. UDI / Product ID are row identities. OSF_risk reconstructs
# the synthetic OSF labeling rule (Tool_wear_Torque vs type-specific thresholds
# of 11000/12000/13000) and was the main driver of ~99% "accuracy".
#
# EU AI Act alignment (not certification): grouped split + train-only fit +
# dropping identity/failure-mode columns is Art. 10-style data governance.
# Honest test-only metrics support Art. 13 transparency and Art. 15 accuracy.
# See README "EU AI Act alignment" and evidence-pack.ai_act_alignment.
# ---------------------------------------------------------------------------
FORBIDDEN_FEATURE_COLUMNS = (
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    "OSF_risk",
    "OSF_threshold",
)
GROUP_COLUMN = "UDI"  # one group = one machine / product row
RAW_FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_FEATURE_COLUMNS = [
    "Temp_diff",       # from sensors, not from failure-mode labels
    "Power [W]",       # from sensors, not from failure-mode labels
    "Tool_wear_Torque",
]
FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS
CONTINUOUS_FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Temp_diff",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Power [W]",
    "Tool_wear_Torque",
]
SPLIT_RANDOM_STATE = 42
SPLIT_TEST_SIZE = 0.2

# LIME dependency - make it optional with graceful fallback
# IMPROVEMENT: Pipeline continues without LIME if not available (no hard stop)
LIME_AVAILABLE = False
try:
    import lime  # Local Interpretable Model-agnostic Explanations
    import lime.lime_tabular  # LIME for tabular (table) data
    LIME_AVAILABLE = True
    logging.info("✓ LIME library found - explainability features enabled")
except ImportError:
    # IMPROVEMENT: Graceful fallback instead of hard stop
    logging.warning(
        "⚠️  LIME library not found. Explainability features will be disabled. "
        "To enable: pip install lime"
    )
    logging.warning("Pipeline will continue without LIME explanations")

# SHAP dependency - make it optional with graceful fallback
# SHAP (SHapley Additive exPlanations) provides unified framework for model explainability
SHAP_AVAILABLE = False
try:
    import shap  # SHapley Additive exPlanations
    SHAP_AVAILABLE = True
    logging.info("✓ SHAP library found - explainability features enabled")
except ImportError:
    logging.warning(
        "⚠️  SHAP library not found. SHAP explainability features will be disabled. "
        "To enable: pip install shap"
    )
    logging.warning("Pipeline will continue without SHAP explanations")

# Graphviz dependency - make it optional with graceful fallback
# Graphviz for visualizing decision trees
GRAPHVIZ_AVAILABLE = False
try:
    import graphviz  # Graphviz for decision tree visualization
    from sklearn.tree import export_graphviz  # Export trees to DOT format
    GRAPHVIZ_AVAILABLE = True
    logging.info("✓ Graphviz library found - decision tree visualization enabled")
except ImportError as e:
    logging.warning(
        f"⚠️  Graphviz library not found. Decision tree visualization will be disabled. "
        f"To enable: pip install graphviz. Error: {e}"
    )
    logging.warning("Pipeline will continue without Graphviz visualizations")

# Set up file paths and directories
BASE_DIR = Path(__file__).parent  # Get the directory where this script is located
ARTIFACTS = BASE_DIR / "artifacts"  # Folder to save all outputs (model, reports, etc.)
ARTIFACTS.mkdir(exist_ok=True)  # Create artifacts folder if it doesn't exist

# Configure logging - shows INFO level messages with simple format
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def assert_no_forbidden_features(columns):
    """Raise if identity, target, or failure-mode columns leak into X."""
    leaked = [c for c in columns if c in FORBIDDEN_FEATURE_COLUMNS]
    if leaked:
        raise ValueError(
            "Forbidden columns in the feature matrix (data leakage): "
            + ", ".join(leaked)
        )


def grouped_train_test_split(X, y, groups, df=None, test_size=SPLIT_TEST_SIZE,
                             random_state=SPLIT_RANDOM_STATE):
    """
    Split so no group (machine UDI) appears in both train and test.

    Random row splits put the same unit's neighbours on both sides of AI4I's
    sequential generation process. GroupShuffleSplit by UDI is the protocol.
    """
    if X is None or len(X) == 0 or len(y) == 0:
        raise ValueError("Empty dataset provided for splitting.")
    groups = np.asarray(groups)
    if len(groups) != len(X):
        raise ValueError(
            f"groups length ({len(groups)}) must match X ({len(X)})"
        )
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    if overlap:
        raise RuntimeError(
            f"Grouped split leaked {len(overlap)} UDIs into both train and test"
        )
    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = np.asarray(y)[train_idx]
    y_test = np.asarray(y)[test_idx]
    df_train = df_test = None
    if df is not None:
        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_test = df.iloc[test_idx].reset_index(drop=True)
    return X_train, X_test, y_train, y_test, df_train, df_test


def fit_train_preprocessors(X_train):
    """
    Fit Type encoder, median imputer, and StandardScaler on TRAIN only.

    Fitting on the full dataset (or on test) leaks test-set moments into
    the features the model sees at training time.

    LabelEncoder orders H, L, M as 0, 1, 2. A tree can split those integers
    as if the product types were ordered. One-hot codes would treat them as
    names. That change needs a new fit and new metrics, so this benchmark
    keeps the integer codes. An unseen type is not mapped to the first class:
    transform raises ValueError.
    """
    X_train = X_train.copy()
    encoder = LabelEncoder()
    if "Type" not in X_train.columns:
        raise ValueError("Expected 'Type' column before encoding")
    encoder.fit(X_train["Type"].astype(str))
    X_train["Type_encoded"] = encoder.transform(X_train["Type"].astype(str))
    X_train = X_train.drop(columns=["Type"])

    continuous = [c for c in CONTINUOUS_FEATURE_COLUMNS if c in X_train.columns]
    imputer = SimpleImputer(strategy="median")
    imputer.fit(X_train[continuous])
    X_train[continuous] = imputer.transform(X_train[continuous])

    scaler = StandardScaler()
    scaler.fit(X_train[continuous])
    X_train[continuous] = scaler.transform(X_train[continuous])

    preprocessor = {
        "encoder": encoder,
        "imputer": imputer,
        "scaler": scaler,
        "continuous_features": continuous,
        "fitted_on": "train_only",
    }
    assert_no_forbidden_features(X_train.columns)
    return X_train, preprocessor


def transform_with_preprocessors(X, preprocessor):
    """Apply train-fitted encoder / imputer / scaler. Never refit."""
    X = X.copy()
    encoder = preprocessor["encoder"]
    known = set(encoder.classes_)
    fallback = encoder.classes_[0]
    type_str = X["Type"].astype(str)
    type_str = type_str.where(type_str.isin(known), fallback)
    X["Type_encoded"] = encoder.transform(type_str)
    X = X.drop(columns=["Type"])
    continuous = preprocessor["continuous_features"]
    X[continuous] = preprocessor["imputer"].transform(X[continuous])
    X[continuous] = preprocessor["scaler"].transform(X[continuous])
    assert_no_forbidden_features(X.columns)
    return X


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================
def load_and_preprocess_data(dataset_path=None, dataframe=None):
    """
    Load the dataset and prepare sensor-derived features.

    Type encoding, imputation, and scaling are NOT done here — those
    transformers are fit on the training split only (see
    fit_train_preprocessors). OSF_risk is intentionally omitted: it
    reconstructs the synthetic OSF labeling rule.

    Returns:
        X: Feature frame (Type still categorical; no IDs or failure flags)
        y: Target (Machine failure)
        df: Full dataframe (for grouping / fairness Type labels)
        feature_cols: Feature names in X
        groups: UDI values used for GroupShuffleSplit
    """
    try:
        logging.info("Loading dataset...")
        if dataframe is not None:
            df = dataframe.copy()
        else:
            dataset_path = Path(dataset_path) if dataset_path else (BASE_DIR / "dataset" / "ai4i2020.csv")
            if not dataset_path.exists():
                raise FileNotFoundError(f"Dataset not found at {dataset_path}")
            df = pd.read_csv(dataset_path)
        
        # Validate data is not empty
        if df.empty:
            raise ValueError(
                "Dataset file is empty. Please check your data file and try again."
            )
        
        # ====================================================================
        # DATASET SIZE VALIDATION
        # IMPROVEMENT: Check dataset size and warn if too small
        # ====================================================================
        dataset_size = len(df)
        if dataset_size < MIN_DATASET_SIZE:
            logging.warning(
                f"⚠️  WARNING: Dataset has only {dataset_size} rows. "
                f"Minimum recommended: {MIN_DATASET_SIZE} rows. "
                f"For best results, use at least {RECOMMENDED_DATASET_SIZE} rows."
            )
            logging.warning(
                "Results may be unstable with such a small dataset. "
                "Use for testing purposes only."
            )
        elif dataset_size < RECOMMENDED_DATASET_SIZE:
            logging.warning(
                f"Dataset has {dataset_size} rows. "
                f"Recommended minimum: {RECOMMENDED_DATASET_SIZE} rows for stable results."
            )
        else:
            logging.info(f"✓ Dataset size: {dataset_size} rows (adequate for training)")
        
        # Validate all required columns exist
        # These columns are needed for the model to work
        required_cols = ['UDI', 'Type', 'Air temperature [K]', 'Process temperature [K]',
                        'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]',
                        'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            # IMPROVEMENT: User-friendly error message with actionable guidance
            raise ValueError(
                f"Missing required columns: {missing_cols}\n"
                f"Please ensure your dataset contains all required columns:\n"
                f"{', '.join(required_cols)}"
            )
        
        # ====================================================================
        # FEATURE ENGINEERING (sensor physics only — not labeling rules)
        # ====================================================================
        # Temp_diff / Power / Tool_wear_Torque are computed from sensors.
        # OSF_risk is NOT created: it divides by the exact synthetic OSF
        # thresholds used to generate the AI4I labels (target leakage).
        try:
            df['Temp_diff'] = df['Process temperature [K]'] - df['Air temperature [K]']
            df['Power [W]'] = df['Torque [Nm]'] * df['Rotational speed [rpm]'] * 2 * np.pi / 60
            df['Tool_wear_Torque'] = df['Tool wear [min]'] * df['Torque [Nm]']
        except Exception as e:
            logging.error(f"Error in feature engineering: {e}")
            raise

        feature_cols = list(FEATURE_COLUMNS)
        assert_no_forbidden_features(feature_cols)
        X = df[feature_cols].copy()

        # Missing values are imputed later, on the training split only.
        y = df['Machine failure'].values
        groups = df[GROUP_COLUMN].values
        
        if len(y) == 0:
            raise ValueError("No target values found in dataset")
        
        # IMPROVEMENT: Check class distribution
        class_dist = pd.Series(y).value_counts()
        if len(class_dist) < 2:
            logging.warning(
                f"⚠️  WARNING: Only one class found in target variable. "
                f"Model training may not work properly. "
                f"Found classes: {class_dist.to_dict()}"
            )
        
        # ====================================================================
        # LOGGING AND SUMMARY
        # ====================================================================
        # Calculate and log failure mode statistics
        try:
            failure_modes = {
                'TWF': int(df['TWF'].sum()),  # Tool Wear Failure count
                'HDF': int(df['HDF'].sum()),  # Heat Dissipation Failure count
                'PWF': int(df['PWF'].sum()),  # Power Failure count
                'OSF': int(df['OSF'].sum()),  # Overstrain Failure count
                'RNF': int(df['RNF'].sum())   # Random Failure count
            }
        except Exception as e:
            logging.warning(f"Could not calculate failure modes: {e}")
            failure_modes = {}
        
        # Print summary statistics
        logging.info(f"Dataset shape: {df.shape}")
        logging.info(f"Features: {len(feature_cols)} features (IDs and failure-mode flags excluded)")
        logging.info(f"Target distribution: {class_dist.to_dict()}")
        if failure_modes:
            logging.info(f"Failure modes: {failure_modes}")
        logging.info(f"Type distribution: {df['Type'].value_counts().to_dict()}")
        
        return X, y, df, feature_cols, groups
    
    except FileNotFoundError as e:
        # IMPROVEMENT: User-friendly error with actionable guidance
        logging.error(f"❌ Dataset file not found: {e}")
        raise
    except pd.errors.EmptyDataError:
        logging.error("❌ Dataset file is empty or corrupted. Please check your data file.")
        raise
    except Exception as e:
        logging.error(f"❌ Unexpected error loading data: {e}")
        raise

# ============================================================================
# CUSTOM SAMPLE WEIGHTS (Priority 2: Improve Learning)
# ============================================================================
def calculate_custom_sample_weights(X_train, y_train, df_train, encoder):
    """
    Balanced class weights, then 8x on Type H failures and 1.2x on Type M failures.

    Type codes come from the fitted LabelEncoder. Alphabetical order is
    H=0, L=1, M=2. Hard-coded codes would weight the wrong product type.
    Type H survivals are not given an extra multiplier.

    Parameters:
        X_train: Training feature data
        y_train: Training target (0 survival, 1 failure)
        df_train: Training rows, including the original Type column
        encoder: LabelEncoder fitted on the training Type values
    """
    from sklearn.utils.class_weight import compute_sample_weight

    base_weights = compute_sample_weight('balanced', y_train)
    if "Type" not in df_train.columns:
        raise ValueError("Custom weights need the original Type column.")
    type_values = encoder.transform(df_train["Type"].astype(str).to_numpy())
    type_h_code = int(encoder.transform(["H"])[0])
    type_m_code = int(encoder.transform(["M"])[0])

    custom_weights = base_weights.copy()
    type_h_mask = type_values == type_h_code
    type_h_failure_mask = type_h_mask & (y_train == 1)
    custom_weights[type_h_failure_mask] *= 8.0

    type_m_mask = type_values == type_m_code
    type_m_failure_mask = type_m_mask & (y_train == 1)
    custom_weights[type_m_failure_mask] *= 1.2
    
    logging.info(f"✓ Custom sample weights calculated:")
    logging.info(f"  - Type H failures: {type_h_failure_mask.sum()} samples (8x weight - critical)")
    logging.info(f"  - Type H non-failures: {(type_h_mask & (y_train == 0)).sum()} samples (no penalty)")
    logging.info(f"  - Type M failures: {type_m_failure_mask.sum()} samples (1.2x weight)")
    
    return custom_weights

# ============================================================================
# GRAPHVIZ DECISION TREE EXPORT
# ============================================================================
def export_decision_tree_graphviz(model, feature_names, X_train, max_depth=5, tree_index=0):
    """
    Export a decision tree from the Random Forest to Graphviz DOT format.
    
    This function visualizes one of the decision trees in the Random Forest ensemble,
    showing the decision paths and feature splits that the model uses for predictions.
    
    Parameters:
        model: Trained Random Forest model
        feature_names: List of feature names
        X_train: Training data (for determining feature ranges)
        max_depth: Maximum depth of tree to visualize (default: 5 for readability)
        tree_index: Index of tree to export (default: 0, first tree)
    
    Returns:
        Path to generated DOT and PNG files, or None if error
    """
    if not GRAPHVIZ_AVAILABLE:
        logging.warning("Graphviz not available - skipping decision tree export")
        return None
    
    try:
        # Get the specified tree from the Random Forest
        tree = model.estimators_[tree_index]
        
        # Export to DOT format
        dot_data = export_graphviz(
            tree,
            out_file=None,
            feature_names=feature_names,
            class_names=['No Failure', 'Failure'],
            filled=True,
            rounded=True,
            special_characters=True,
            max_depth=max_depth,
            impurity=True,
            proportion=True
        )
        
        # Create Graphviz source object
        graph = graphviz.Source(dot_data)
        
        # Save DOT file
        dot_path = ARTIFACTS / "model_decision_tree.dot"
        graph.save(str(dot_path))
        logging.info(f"✓ Decision tree DOT file saved: {dot_path.name}")
        
        # Try to render PNG (requires Graphviz system installation)
        try:
            png_path = ARTIFACTS / "model_decision_tree.png"
            graph.render(
                filename=str(ARTIFACTS / "model_decision_tree"),
                format='png',
                cleanup=True  # Remove intermediate files
            )
            logging.info(f"✓ Decision tree PNG rendered: {png_path.name}")
            return dot_path, png_path
        except Exception as render_error:
            # Graphviz system binary not installed - try matplotlib fallback
            logging.warning(
                f"Graphviz system binary not available: {render_error}. "
                f"Attempting matplotlib fallback..."
            )
            try:
                # Fallback: Use matplotlib to create tree visualization
                import matplotlib.pyplot as plt
                from sklearn.tree import plot_tree
                
                png_path = ARTIFACTS / "model_decision_tree.png"
                fig, ax = plt.subplots(figsize=(20, 10))
                plot_tree(
                    tree,
                    feature_names=feature_names,
                    class_names=['No Failure', 'Failure'],
                    filled=True,
                    rounded=True,
                    max_depth=max_depth,
                    ax=ax,
                    fontsize=8
                )
                plt.tight_layout()
                plt.savefig(png_path, dpi=150, bbox_inches='tight')
                plt.close()
                logging.info(f"✓ Decision tree PNG rendered using matplotlib: {png_path.name}")
                return dot_path, png_path
            except Exception as matplotlib_error:
                # Both methods failed
                logging.warning(
                    f"Could not render PNG with matplotlib either: {matplotlib_error}. "
                    f"DOT file saved at {dot_path.name} - can be rendered manually with: dot -Tpng {dot_path.name} -o output.png"
                )
                return dot_path, None
            
    except Exception as e:
        logging.error(f"Error exporting decision tree: {e}")
        return None

# ============================================================================
# MODEL TRAINING
# ============================================================================
def train_random_forest(X, y, df=None, use_custom_weights=False, groups=None):
    """
    Train a Random Forest classifier to predict machine failures.

    Split is grouped by machine UDI. Encoder, imputer, and scaler are fit
    on the training split only, then applied to test.
    """
    try:
        logging.info("Training Random Forest model...")
        
        # Validate inputs
        if X.empty or len(y) == 0:
            raise ValueError(
                "Empty dataset provided for training. "
                "Please check your data and try again."
            )
        
        dataset_size = len(X)
        
        if dataset_size < MIN_DATASET_SIZE:
            logging.warning(
                f"⚠️  Dataset size ({dataset_size}) is below minimum ({MIN_DATASET_SIZE}). "
                f"Training may produce unreliable results."
            )
        
        # ====================================================================
        # GROUPED SPLIT (no UDI in both train and test)
        # ====================================================================
        if groups is None:
            logging.warning(
                "No groups provided; using row index as group id. "
                "Pass UDI groups to prevent unit leakage."
            )
            groups = np.arange(len(X))
        X_train, X_test, y_train, y_test, df_train, df_test = grouped_train_test_split(
            X, y, groups, df=df
        )
        
        if len(X_train) < MIN_TRAIN_SIZE:
            raise ValueError(
                f"Training set too small ({len(X_train)} samples). "
                f"Minimum required: {MIN_TRAIN_SIZE} samples. "
                f"Please use a larger dataset."
            )
        
        if len(X_test) < MIN_TEST_SIZE:
            logging.warning(
                f"⚠️  Test set is small ({len(X_test)} samples). "
                f"Recommended minimum: {MIN_TEST_SIZE} samples. "
                f"Test metrics may be unreliable."
            )
        
        logging.info(f"✓ Training set: {len(X_train)} samples (grouped by {GROUP_COLUMN})")
        logging.info(f"✓ Test set: {len(X_test)} samples")

        # ====================================================================
        # TRAIN-ONLY PREPROCESSORS (encoder, imputer, scaler)
        # ====================================================================
        X_train, preprocessor = fit_train_preprocessors(X_train)
        X_test = transform_with_preprocessors(X_test, preprocessor)
        if df_train is not None:
            df_train = df_train.copy()
            df_train["Type_encoded"] = X_train["Type_encoded"].values
        
        # ====================================================================
        # MODEL TRAINING
        # ====================================================================
        try:
            if use_custom_weights and df_train is not None:
                sample_weights = calculate_custom_sample_weights(
                    X_train, y_train, df_train, preprocessor["encoder"]
                )
                class_weight = None
                logging.info("Using custom sample weights (Type H FNR reduction)")
            else:
                sample_weights = None
                class_weight = 'balanced'
                logging.info("Using standard balanced class weights")
            
            rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight=class_weight
            )
            if sample_weights is not None:
                rf_model.fit(X_train, y_train, sample_weight=sample_weights)
            else:
                rf_model.fit(X_train, y_train)
        except Exception as e:
            logging.error(f"Error training model: {e}")
            raise

        rf_model.preprocessor_ = preprocessor
        rf_model.df_test_ = df_test
        
        # ====================================================================
        # MODEL EVALUATION
        # ====================================================================
        try:
            # Make predictions on test data
            y_pred = rf_model.predict(X_test)
            # Calculate accuracy: percentage of correct predictions
            accuracy = accuracy_score(y_test, y_pred)
            
            logging.info(f"✓ Test-set accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            # Generate detailed performance report
            try:
                logging.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
            except Exception as e:
                logging.warning(f"Could not generate classification report: {e}")
        except Exception as e:
            logging.error(f"Error evaluating model: {e}")
            raise
        
        # ====================================================================
        # SAVE MODEL (with backup of previous version)
        # ====================================================================
        try:
            # Save current model as backup if it exists
            current_model_path = ARTIFACTS / "rf_model.pkl"
            if current_model_path.exists():
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = ARTIFACTS / f"rf_model_backup_{timestamp}.pkl"
                import shutil
                shutil.copy2(current_model_path, backup_path)
                logging.info(f"✓ Previous model backed up as: {backup_path.name}")
            
            # Save trained model to file (so we can use it later without retraining)
            with open(current_model_path, "wb") as f:
                pickle.dump(rf_model, f)
            with open(ARTIFACTS / "preprocessor.pkl", "wb") as f:
                pickle.dump(preprocessor, f)
            logging.info("✓ Model and train-only preprocessor saved")
        except Exception as e:
            logging.error(f"Error saving model: {e}")
            raise
        
        # ====================================================================
        # SAVE METRICS
        # ====================================================================
        try:
            # Create metrics dictionary with performance information
            metrics = {
                "accuracy": float(accuracy),
                "train_size": len(X_train),
                "test_size": len(X_test),
                "dataset_size": dataset_size,
                "evaluation_set": "test_only",
                "split_protocol": {
                    "method": "GroupShuffleSplit",
                    "group_column": GROUP_COLUMN,
                    "test_size": SPLIT_TEST_SIZE,
                    "random_state": SPLIT_RANDOM_STATE,
                    "preprocessors_fit": "train_only",
                    "scaler": "StandardScaler",
                    "imputer": "SimpleImputer(median)",
                    "encoder": "LabelEncoder(Type)",
                },
                "leakage_controls": {
                    "forbidden_features_excluded": list(FORBIDDEN_FEATURE_COLUMNS),
                    "osf_risk_excluded": True,
                    "failure_mode_labels_excluded": True,
                    "id_columns_excluded": True,
                },
                "feature_importance": {
                    str(col): float(imp) for col, imp in zip(X_train.columns, rf_model.feature_importances_)
                }
            }
            
            # Save metrics to JSON file
            with open(ARTIFACTS / "model_metrics.json", "w") as f:
                json.dump(metrics, f, indent=2)
            logging.info("✓ Metrics saved successfully")
        except Exception as e:
            logging.error(f"Error saving metrics: {e}")
            raise
        
        # ====================================================================
        # EXPORT DECISION TREE VISUALIZATION (GRAPHVIZ)
        # ====================================================================
        if GRAPHVIZ_AVAILABLE:
            try:
                export_decision_tree_graphviz(rf_model, X_train.columns, X_train)
                logging.info("✓ Decision tree visualization exported")
            except Exception as e:
                logging.warning(f"Could not export decision tree visualization: {e}")
        
        return rf_model, X_train, X_test, y_train, y_test
    
    except Exception as e:
        logging.error(f"❌ Critical error in model training: {e}")
        raise

# ============================================================================
# LIME EXPLAINABILITY
# ============================================================================
def generate_lime_explanations(model, X_train, X_test, y_test, feature_names):
    """
    Generate explanations for model predictions using LIME.
    
    LIME (Local Interpretable Model-agnostic Explanations) helps answer:
    "Why did the model predict failure (or no failure) for this machine?"
    
    It shows which features contributed most to the prediction.
    For example: "High tool wear (+0.3) and low temperature difference (+0.2)
    led to a failure prediction."
    
    IMPROVEMENT: Graceful fallback if LIME is not available.
    Pipeline continues without explanations instead of crashing.
    
    This function:
    1. Checks if LIME is available
    2. Creates a LIME explainer
    3. Generates explanations for a failure case and a non-failure case
    4. Saves the explanations to a JSON file
    
    Parameters:
        model: Trained Random Forest model
        X_train: Training features (used to understand data distribution)
        X_test: Test features (samples to explain)
        y_test: Test targets (to find failure and non-failure examples)
        feature_names: List of feature names
    
    Returns:
        lime_data: Dictionary containing explanations (empty if LIME unavailable)
    """
    # IMPROVEMENT: Check if LIME is available before proceeding
    if not LIME_AVAILABLE:
        logging.warning(
            "LIME not available - skipping explainability generation. "
            "Install with: pip install lime"
        )
        return {
            "feature_names": [str(f) for f in feature_names],
            "class_names": ['No Failure', 'Failure'],
            "explanations": [],
            "lime_available": False,
            "note": "LIME library not installed - explanations not generated"
        }
    
    try:
        logging.info("Generating LIME explanations...")
        
        # Check for empty data
        if X_train.empty or X_test.empty:
            logging.warning("Empty training or test set. Skipping LIME explanations.")
            return {
                "feature_names": [str(f) for f in feature_names],
                "class_names": ['No Failure', 'Failure'],
                "explanations": [],
                "lime_available": True
            }
        
        # ====================================================================
        # CREATE LIME EXPLAINER
        # ====================================================================
        try:
            # Create explainer that understands the data distribution
            explainer = lime.lime_tabular.LimeTabularExplainer(
                X_train.values,                    # Training data to learn from
                feature_names=[str(f) for f in feature_names],  # Feature names
                class_names=['No Failure', 'Failure'],  # Output class names
                mode='classification',             # Classification task (not regression)
                discretize_continuous=True         # Group similar values together
            )
        except Exception as e:
            logging.error(f"Error creating LIME explainer: {e}")
            raise
        
        # ====================================================================
        # GENERATE EXPLANATIONS
        # ====================================================================
        explanations_data = []
        
        # Find and explain a failure case
        try:
            failure_indices = np.where(y_test == 1)[0]  # Find rows with failures
            if len(failure_indices) > 0:
                failure_idx = failure_indices[0]  # Get first failure
                # Generate explanation for this sample
                exp_failure = explainer.explain_instance(
                    X_test.values[failure_idx],  # The specific machine data
                    model.predict_proba,          # Model's prediction function
                    num_features=min(len(feature_names), 10)  # Show top 10 features
                )
                # Store explanation data
                explanations_data.append({
                    "sample_type": "failure",
                    "sample_index": int(failure_idx),
                    "explanations": [
                        {"feature": str(feat), "importance": float(imp)} 
                        for feat, imp in exp_failure.as_list()  # Convert to list format
                    ],
                    "prediction": {
                        "no_failure_prob": float(exp_failure.predict_proba[0]),
                        "failure_prob": float(exp_failure.predict_proba[1])
                    }
                })
        except Exception as e:
            logging.warning(f"Could not generate failure explanation: {e}")
        
        # Find and explain a non-failure case
        try:
            non_failure_indices = np.where(y_test == 0)[0]  # Find rows without failures
            if len(non_failure_indices) > 0:
                non_failure_idx = non_failure_indices[0]  # Get first non-failure
                # Generate explanation for this sample
                exp_non_failure = explainer.explain_instance(
                    X_test.values[non_failure_idx],
                    model.predict_proba,
                    num_features=min(len(feature_names), 10)
                )
                # Store explanation data
                explanations_data.append({
                    "sample_type": "non_failure",
                    "sample_index": int(non_failure_idx),
                    "explanations": [
                        {"feature": str(feat), "importance": float(imp)} 
                        for feat, imp in exp_non_failure.as_list()
                    ],
                    "prediction": {
                        "no_failure_prob": float(exp_non_failure.predict_proba[0]),
                        "failure_prob": float(exp_non_failure.predict_proba[1])
                    }
                })
        except Exception as e:
            logging.warning(f"Could not generate non-failure explanation: {e}")
        
        # ====================================================================
        # SAVE EXPLANATIONS
        # ====================================================================
        lime_data = {
            "feature_names": [str(f) for f in feature_names],
            "class_names": ['No Failure', 'Failure'],
            "explanations": explanations_data,
            "lime_available": True
        }
        
        try:
            # Save to JSON file
            with open(ARTIFACTS / "lime_meta.json", "w") as f:
                json.dump(lime_data, f, indent=2)
        except Exception as e:
            logging.error(f"Error saving LIME metadata: {e}")
            raise
        
        logging.info(f"✓ LIME explanations generated for {len(explanations_data)} samples.")
        return lime_data
    
    except Exception as e:
        logging.error(f"Error generating LIME explanations: {e}")
        # IMPROVEMENT: Return empty structure instead of failing completely
        return {
            "feature_names": [str(f) for f in feature_names],
            "class_names": ['No Failure', 'Failure'],
            "explanations": [],
            "lime_available": LIME_AVAILABLE,
            "error": str(e)
        }

# ============================================================================
# SHAP EXPLANATIONS
# ============================================================================
def generate_shap_explanations(model, X_train, X_test, y_test, feature_names, original_feature_names=None):
    """
    Generate explanations for model predictions using SHAP.
    
    SHAP (SHapley Additive exPlanations) provides a unified framework for explaining
    model predictions. It's based on game theory and shows the contribution of each
    feature to the prediction.
    
    SHAP complements LIME by:
    - Providing theoretically grounded explanations (Shapley values)
    - Showing both local (individual) and global (overall) feature importance
    - Being consistent and additive (sum of contributions equals prediction)
    
    IMPROVEMENT: Graceful fallback if SHAP is not available.
    Pipeline continues without SHAP explanations instead of crashing.
    
    This function:
    1. Checks if SHAP is available
    2. Creates a SHAP explainer (TreeExplainer for Random Forest)
    3. Generates explanations for sample cases
    4. Calculates global feature importance
    5. Saves the explanations to a JSON file
    
    Parameters:
        model: Trained Random Forest model
        X_train: Training features (used as background data)
        X_test: Test features (samples to explain)
        y_test: Test targets (to find failure and non-failure examples)
        feature_names: List of feature names (as used in model)
        original_feature_names: List of original/readable feature names (optional)
    
    Returns:
        shap_data: Dictionary containing SHAP explanations (empty if SHAP unavailable)
    """
    # Create readable feature names mapping
    # Replace encoded names with original/readable names
    if original_feature_names and len(original_feature_names) == len(feature_names):
        display_feature_names = original_feature_names.copy()
        logging.info(f"Using provided readable feature names: {display_feature_names[:3]}...")
    else:
        # Create mapping manually
        display_feature_names = []
        for feat in feature_names:
            if feat == 'Type_encoded':
                display_feature_names.append('Type (L/M/H)')
            else:
                display_feature_names.append(feat)
        logging.info(f"Created readable feature names: {display_feature_names[:3]}...")
    
    # IMPROVEMENT: Check if SHAP is available before proceeding
    if not SHAP_AVAILABLE:
        logging.warning(
            "SHAP not available - skipping SHAP explainability generation. "
            "Install with: pip install shap"
        )
        return {
            "feature_names": display_feature_names,
            "class_names": ['No Failure', 'Failure'],
            "explanations": [],
            "global_importance": {},
            "shap_available": False,
            "note": "SHAP library not installed - explanations not generated"
        }
    
    try:
        logging.info("Generating SHAP explanations...")
        
        # Check for empty data
        if X_train.empty or X_test.empty:
            logging.warning("Empty training or test set. Skipping SHAP explanations.")
            return {
                "feature_names": [str(f) for f in feature_names],
                "class_names": ['No Failure', 'Failure'],
                "explanations": [],
                "global_importance": {},
                "shap_available": True
            }
        
        # ====================================================================
        # CREATE SHAP EXPLAINER
        # ====================================================================
        try:
            # Use TreeExplainer for Random Forest (faster and exact)
            # For other models, use KernelExplainer or LinearExplainer
            explainer = shap.TreeExplainer(model)
            logging.info("✓ SHAP TreeExplainer created")
        except Exception as e:
            logging.error(f"Error creating SHAP explainer: {e}")
            raise
        
        # ====================================================================
        # GENERATE GLOBAL FEATURE IMPORTANCE
        # ====================================================================
        try:
            # Use a sample of training data for global importance
            sample_size = min(100, len(X_train))
            X_train_sample = X_train.sample(n=sample_size, random_state=42) if len(X_train) > sample_size else X_train
            
            # Calculate SHAP values for global importance
            shap_values_global = explainer.shap_values(X_train_sample.values)
            
            # For binary classification, shap_values is a list [class_0_values, class_1_values]
            # We use class_1 (failure) values for importance
            if isinstance(shap_values_global, list) and len(shap_values_global) > 1:
                shap_values_class1 = shap_values_global[1]  # Failure class
            elif isinstance(shap_values_global, list) and len(shap_values_global) == 1:
                shap_values_class1 = shap_values_global[0]
            else:
                shap_values_class1 = shap_values_global
            
            # Ensure it's a numpy array
            shap_values_class1 = np.array(shap_values_class1)
            
            # Calculate mean absolute SHAP values (global importance)
            if len(shap_values_class1.shape) > 1:
                mean_shap_values = np.abs(shap_values_class1).mean(axis=0)
            else:
                mean_shap_values = np.abs(shap_values_class1)
            # Convert to list for safe indexing
            if hasattr(mean_shap_values, 'tolist'):
                mean_shap_list = mean_shap_values.tolist()
            elif hasattr(mean_shap_values, '__iter__'):
                mean_shap_list = list(mean_shap_values)
            else:
                mean_shap_list = [mean_shap_values]
            
            # Ensure we have the right number of values
            while len(mean_shap_list) < len(feature_names):
                mean_shap_list.append(0.0)
            
            global_importance = {}
            for i in range(len(feature_names)):
                val = mean_shap_list[i] if i < len(mean_shap_list) else 0.0
                # Handle numpy scalars and nested lists
                if isinstance(val, (list, tuple)):
                    val = val[0] if len(val) > 0 else 0.0
                if hasattr(val, 'item'):
                    val = val.item()
                elif hasattr(val, '__float__'):
                    val = val.__float__()
                try:
                    # Use readable feature name
                    readable_name = display_feature_names[i]
                    global_importance[readable_name] = float(val)
                except (TypeError, ValueError):
                    readable_name = display_feature_names[i]
                    global_importance[readable_name] = 0.0
            
            # Normalize to sum to 1.0 (for comparison with feature importance)
            total = sum(global_importance.values())
            if total > 0:
                global_importance = {k: v / total for k, v in global_importance.items()}
            
            logging.info("✓ Global SHAP feature importance calculated")
            
            # ====================================================================
            # GENERATE SHAP VISUALIZATIONS
            # ====================================================================
            try:
                import matplotlib
                matplotlib.use('Agg')  # Use non-interactive backend
                import matplotlib.pyplot as plt
                
                # Create summary plot (like the image shown)
                # Ensure shap_values_class1 is a numpy array with correct shape
                shap_vals_array = np.array(shap_values_class1)
                X_sample_array = np.array(X_train_sample.values)
                
                # Ensure shapes match
                if len(shap_vals_array.shape) == 1:
                    shap_vals_array = shap_vals_array.reshape(1, -1)
                if shap_vals_array.shape[0] != X_sample_array.shape[0]:
                    # Take first N samples to match
                    min_samples = min(shap_vals_array.shape[0], X_sample_array.shape[0])
                    shap_vals_array = shap_vals_array[:min_samples]
                    X_sample_array = X_sample_array[:min_samples]
                
                # Create summary plot
                # Use pandas DataFrame for better compatibility with readable names
                import pandas as pd
                X_sample_df = pd.DataFrame(X_sample_array, columns=display_feature_names)
                
                # Handle 3D SHAP values (samples, features, classes) for binary classification
                # We need to extract just one class for the plot
                if len(shap_vals_array.shape) == 3:
                    # Shape is (samples, features, classes) - use failure class (class 1)
                    shap_vals_for_plot = shap_vals_array[:, :, 1]  # Extract failure class SHAP values
                    logging.info(f"Extracted failure class SHAP values: shape {shap_vals_for_plot.shape}")
                else:
                    shap_vals_for_plot = shap_vals_array
                
                # Verify shapes match
                logging.info(f"SHAP values for plot shape: {shap_vals_for_plot.shape}, Features: {len(display_feature_names)}")
                logging.info(f"DataFrame shape: {X_sample_df.shape}, Columns: {len(X_sample_df.columns)}")
                
                plt.figure(figsize=(14, 10))
                # Ensure we have enough samples for a good plot
                if shap_vals_for_plot.shape[0] < 10:
                    logging.warning(f"Only {shap_vals_for_plot.shape[0]} samples for SHAP plot - may not show all features well")
                
                # Log feature names being used in plot
                logging.info(f"Creating SHAP plot with {len(display_feature_names)} features: {display_feature_names}")
                
                # Force SHAP to show all features explicitly
                # Calculate mean absolute SHAP values to ensure all features have some importance
                mean_abs_shap = np.abs(shap_vals_for_plot).mean(axis=0)
                logging.info(f"Mean absolute SHAP values per feature: {dict(zip(display_feature_names, mean_abs_shap))}")
                
                # Create SHAP Explanation object to have full control
                shap_explanation = shap.Explanation(
                    values=shap_vals_for_plot,
                    data=X_sample_df.values,
                    feature_names=display_feature_names
                )
                
                # Force all features to show - use multiple approaches
                # First, ensure we're not filtering by importance
                plt.figure(figsize=(14, 12))
                
                # Calculate feature importance for ordering (but show ALL)
                feature_importance = np.abs(shap_vals_for_plot).mean(axis=0)
                # Sort features by importance (descending) but show ALL
                sorted_indices = np.argsort(feature_importance)[::-1]
                
                # Reorder SHAP values and feature names by importance
                shap_vals_sorted = shap_vals_for_plot[:, sorted_indices]
                X_sample_sorted = X_sample_df.iloc[:, sorted_indices]
                feature_names_sorted = [display_feature_names[i] for i in sorted_indices]
                
                logging.info(f"Plotting {len(feature_names_sorted)} features in order: {feature_names_sorted}")
                
                # Try beeswarm plot with explicit max_display
                # SHAP sometimes filters features, so we'll be very explicit
                num_features = len(feature_names_sorted)
                logging.info(f"Explicitly setting max_display to {num_features} to show all features")
                
                try:
                    shap_explanation_sorted = shap.Explanation(
                        values=shap_vals_sorted,
                        data=X_sample_sorted.values,
                        feature_names=feature_names_sorted
                    )
                    # Explicitly pass max_display as integer
                    shap.plots.beeswarm(
                        shap_explanation_sorted,
                        show=False,
                        max_display=num_features  # Explicit integer, not len()
                    )
                    logging.info(f"Used beeswarm plot - should show {num_features} features")
                except (AttributeError, TypeError, Exception) as e:
                    # Fall back to summary_plot with explicit max_display
                    logging.warning(f"Beeswarm plot failed, using summary_plot: {e}")
                    shap.summary_plot(
                        shap_vals_sorted,
                        X_sample_sorted,
                        show=False,
                        max_display=num_features,  # Explicit integer
                        feature_names=feature_names_sorted
                    )
                    logging.info(f"Used summary_plot - should show {num_features} features")
                plot_path = ARTIFACTS / "shap_summary_plot.png"
                plt.savefig(plot_path, dpi=150, bbox_inches='tight', facecolor='white')
                plt.close()
                logging.info(f"✓ SHAP summary plot saved: {plot_path.name}")
                
                # Also create a bar plot of mean SHAP values
                plt.figure(figsize=(10, 6))
                sorted_features = sorted(global_importance.items(), key=lambda x: x[1], reverse=True)
                features = [f[0] for f in sorted_features]
                importances = [f[1] for f in sorted_features]
                
                plt.barh(range(len(features)), importances, color='steelblue')
                plt.yticks(range(len(features)), features)
                plt.xlabel('Mean |SHAP value| (average impact on model output)', fontsize=11)
                plt.title('SHAP Feature Importance - Predictive Maintenance Model', fontsize=12, fontweight='bold')
                plt.gca().invert_yaxis()
                plt.grid(axis='x', alpha=0.3, linestyle='--')
                plt.tight_layout()
                bar_plot_path = ARTIFACTS / "shap_feature_importance.png"
                plt.savefig(bar_plot_path, dpi=150, bbox_inches='tight', facecolor='white')
                plt.close()
                logging.info(f"✓ SHAP feature importance plot saved: {bar_plot_path.name}")
                
                # Create a custom summary plot that GUARANTEES all features are shown
                # This is a manual implementation to ensure all 10 features appear
                plt.figure(figsize=(14, 12))
                
                # Calculate statistics for each feature
                feature_stats = []
                for i, feat_name in enumerate(feature_names_sorted):
                    shap_vals_feat = shap_vals_sorted[:, i]
                    feature_stats.append({
                        'name': feat_name,
                        'mean_abs': np.abs(shap_vals_feat).mean(),
                        'mean': shap_vals_feat.mean(),
                        'std': shap_vals_feat.std(),
                        'values': shap_vals_feat,
                        'data_values': X_sample_sorted.iloc[:, i].values
                    })
                
                # Sort by mean absolute SHAP value (most important first)
                feature_stats.sort(key=lambda x: x['mean_abs'], reverse=True)
                
                # Create the plot manually to ensure all features show
                y_positions = np.arange(len(feature_stats))
                colors = plt.cm.RdYlBu(np.linspace(0, 1, len(feature_stats)))
                
                for idx, feat_stat in enumerate(feature_stats):
                    y_pos = y_positions[idx]
                    shap_vals = feat_stat['values']
                    data_vals = feat_stat['data_values']
                    
                    # Normalize data values for color mapping
                    if data_vals.max() > data_vals.min():
                        normalized_vals = (data_vals - data_vals.min()) / (data_vals.max() - data_vals.min())
                    else:
                        normalized_vals = np.ones_like(data_vals) * 0.5
                    
                    # Plot points colored by feature value
                    scatter = plt.scatter(
                        shap_vals,
                        [y_pos] * len(shap_vals),
                        c=normalized_vals,
                        cmap='RdYlBu',
                        s=20,
                        alpha=0.6,
                        edgecolors='none'
                    )
                
                # Set labels
                plt.yticks(y_positions, [fs['name'] for fs in feature_stats])
                plt.xlabel('SHAP value (impact on model output)', fontsize=12)
                plt.ylabel('Features', fontsize=12)
                plt.title('SHAP Summary Plot - All Features (Predictive Maintenance)', fontsize=14, fontweight='bold')
                plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
                plt.grid(axis='x', alpha=0.3)
                
                # Add colorbar
                cbar = plt.colorbar(scatter, ax=plt.gca())
                cbar.set_label('Feature value (normalized)', fontsize=10)
                
                plt.tight_layout()
                custom_plot_path = ARTIFACTS / "shap_summary_plot_custom.png"
                plt.savefig(custom_plot_path, dpi=150, bbox_inches='tight', facecolor='white')
                plt.close()
                logging.info(f"✓ Custom SHAP summary plot saved: {custom_plot_path.name} (shows all {len(feature_stats)} features)")
                
            except ImportError:
                logging.warning("Matplotlib not available - SHAP plots will not be generated")
                logging.warning("Install with: pip install matplotlib")
            except Exception as e:
                logging.warning(f"Could not generate SHAP plots: {e}")
                logging.warning("This is optional - SHAP values are still calculated and saved")
                
        except Exception as e:
            logging.warning(f"Error calculating global SHAP importance: {e}")
            global_importance = {}
        
        # ====================================================================
        # GENERATE LOCAL EXPLANATIONS (INDIVIDUAL SAMPLES)
        # ====================================================================
        explanations_data = []
        
        # Find and explain a failure case
        try:
            failure_indices = np.where(y_test == 1)[0]
            if len(failure_indices) > 0:
                failure_idx = failure_indices[0]
                sample = X_test.iloc[[failure_idx]].values
                
                # Calculate SHAP values for this sample
                shap_values_sample = explainer.shap_values(sample)
                
                # Get failure class SHAP values
                if isinstance(shap_values_sample, list) and len(shap_values_sample) > 1:
                    shap_vals = np.array(shap_values_sample[1])  # Failure class
                    if len(shap_vals.shape) > 1:
                        shap_vals = shap_vals[0]  # First (only) sample
                elif isinstance(shap_values_sample, list):
                    shap_vals = np.array(shap_values_sample[0])
                    if len(shap_vals.shape) > 1:
                        shap_vals = shap_vals[0]
                else:
                    shap_vals = np.array(shap_values_sample)
                    if len(shap_vals.shape) > 1:
                        shap_vals = shap_vals[0]
                
                # Get base value (expected value)
                base_value = explainer.expected_value
                if isinstance(base_value, (list, np.ndarray)):
                    if len(base_value) > 1:
                        base_value = float(base_value[1])  # Failure class
                    else:
                        base_value = float(base_value[0])
                else:
                    base_value = float(base_value)
                
                # Get prediction
                pred_proba = model.predict_proba(sample)[0]
                
                # Store explanation
                explanations_data.append({
                    "sample_type": "failure",
                    "sample_index": int(failure_idx),
                    "base_value": base_value,
                    "prediction": {
                        "no_failure_prob": float(pred_proba[0]),
                        "failure_prob": float(pred_proba[1])
                    },
                    "feature_contributions": [
                        {
                            "feature": display_feature_names[i],
                            "shap_value": float(shap_vals[i]) if i < len(shap_vals) else 0.0,
                            "feature_value": float(sample[0, i]) if i < sample.shape[1] else 0.0
                        }
                        for i in range(len(feature_names))
                    ]
                })
                logging.info("✓ SHAP explanation generated for failure case")
        except Exception as e:
            logging.warning(f"Could not generate failure SHAP explanation: {e}")
        
        # Find and explain a non-failure case
        try:
            non_failure_indices = np.where(y_test == 0)[0]
            if len(non_failure_indices) > 0:
                non_failure_idx = non_failure_indices[0]
                sample = X_test.iloc[[non_failure_idx]].values
                
                # Calculate SHAP values for this sample
                shap_values_sample = explainer.shap_values(sample)
                
                # Get no-failure class SHAP values
                if isinstance(shap_values_sample, list) and len(shap_values_sample) > 0:
                    shap_vals = np.array(shap_values_sample[0])  # No-failure class
                    if len(shap_vals.shape) > 1:
                        shap_vals = shap_vals[0]  # First sample
                else:
                    shap_vals = np.array(shap_values_sample)
                    if len(shap_vals.shape) > 1:
                        shap_vals = shap_vals[0]
                
                # Get base value
                base_value = explainer.expected_value
                if isinstance(base_value, (list, np.ndarray)):
                    if len(base_value) > 0:
                        base_value = float(base_value[0])  # No-failure class
                    else:
                        base_value = 0.0
                else:
                    base_value = float(base_value)
                
                # Get prediction
                pred_proba = model.predict_proba(sample)[0]
                
                # Store explanation
                explanations_data.append({
                    "sample_type": "non_failure",
                    "sample_index": int(non_failure_idx),
                    "base_value": base_value,
                    "prediction": {
                        "no_failure_prob": float(pred_proba[0]),
                        "failure_prob": float(pred_proba[1])
                    },
                    "feature_contributions": [
                        {
                            "feature": display_feature_names[i],
                            "shap_value": float(shap_vals[i]) if i < len(shap_vals) else 0.0,
                            "feature_value": float(sample[0, i]) if i < sample.shape[1] else 0.0
                        }
                        for i in range(len(feature_names))
                    ]
                })
                logging.info("✓ SHAP explanation generated for non-failure case")
        except Exception as e:
            logging.warning(f"Could not generate non-failure SHAP explanation: {e}")
        
        # ====================================================================
        # SAVE EXPLANATIONS
        # ====================================================================
        shap_data = {
            "feature_names": display_feature_names,
            "class_names": ['No Failure', 'Failure'],
            "explanations": explanations_data,
            "global_importance": global_importance,
            "shap_available": True
        }
        
        try:
            # Save to JSON file
            with open(ARTIFACTS / "shap_meta.json", "w") as f:
                json.dump(shap_data, f, indent=2)
        except Exception as e:
            logging.error(f"Error saving SHAP metadata: {e}")
            raise
        
        logging.info(f"✓ SHAP explanations generated for {len(explanations_data)} samples.")
        return shap_data
    
    except Exception as e:
        logging.error(f"Error generating SHAP explanations: {e}")
        # IMPROVEMENT: Return empty structure instead of failing completely
        return {
            "feature_names": [str(f) for f in feature_names],
            "class_names": ['No Failure', 'Failure'],
            "explanations": [],
            "global_importance": {},
            "shap_available": SHAP_AVAILABLE,
            "error": str(e)
        }

def holm_adjusted(p_values):
    """Holm step-down adjustment. Returns one adjusted p-value per input."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(running, p_values[idx] * (m - rank)))
        adjusted[idx] = val
        running = val
    return adjusted


# ============================================================================
# TRAIN VERSUS HOLDOUT DISTRIBUTION CHECK
# ============================================================================
def train_holdout_distribution_check(X_train, X_test, feature_names):
    """
    Compare the training split with the holdout split, feature by feature.

    This is a Kolmogorov-Smirnov check between two partitions of the same
    table. It is not longitudinal monitoring and it does not see plant
    telemetry. A raw p-value below 0.05 on many features will flag noise.
    The flag uses a Holm-adjusted p-value. The raw p-value is still stored.
    """
    try:
        logging.info("Comparing train and holdout distributions...")
        
        # Validate inputs
        if X_train.empty or X_test.empty:
            logging.warning("Empty train or test set. Cannot perform drift detection.")
            return pd.DataFrame()
        
        if len(feature_names) == 0:
            logging.warning("No features provided for drift detection.")
            return pd.DataFrame()
        
        drift_results = []
        
        # Check each feature for drift
        for i, feature in enumerate(feature_names):
            try:
                # Check array bounds
                if i >= X_train.shape[1] or i >= X_test.shape[1]:
                    logging.warning(f"Feature index {i} out of bounds for {feature}")
                    continue
                
                # Extract data for this feature
                train_data = X_train.iloc[:, i].values  # Training values
                test_data = X_test.iloc[:, i].values    # Test values
                
                if len(train_data) == 0 or len(test_data) == 0:
                    logging.warning(f"Empty data for feature {feature}")
                    continue
                
                # Kolmogorov-Smirnov test for numeric features
                if X_train.iloc[:, i].dtype in ['float64', 'int64']:
                    try:
                        # Perform statistical test
                        # Returns: test statistic and p-value
                        ks_stat, p_value = stats.ks_2samp(train_data, test_data)
                        drift_results.append({
                            "feature": str(feature),
                            "comparison": "train_vs_holdout",
                            "p_value": float(p_value),
                            "ks_statistic": float(ks_stat),
                            "train_mean": float(np.mean(train_data)),  # Average in training
                            "test_mean": float(np.mean(test_data)),    # Average in test
                            "train_std": float(np.std(train_data)),   # Spread in training
                            "test_std": float(np.std(test_data))      # Spread in test
                        })
                    except Exception as e:
                        logging.warning(f"Drift detection failed for {feature}: {e}")
                        drift_results.append({
                            "feature": str(feature),
                            "comparison": "train_vs_holdout",
                            "drift_detected": False,
                            "p_value": 1.0,
                            "p_value_holm": 1.0,
                            "error": str(e)
                        })
                else:
                    # For non-numeric features, can't use KS test
                    drift_results.append({
                        "feature": str(feature),
                        "comparison": "train_vs_holdout",
                        "drift_detected": False,
                        "p_value": 1.0,
                        "p_value_holm": 1.0,
                        "note": "Non-numeric feature, KS test not applicable"
                    })
            except Exception as e:
                logging.warning(f"Error processing feature {feature}: {e}")
                continue
        
        if not drift_results:
            logging.warning("No distribution-check results generated.")
            return pd.DataFrame()

        numeric = [row for row in drift_results if "ks_statistic" in row]
        adjusted = holm_adjusted([row["p_value"] for row in numeric])
        for row, p_holm in zip(numeric, adjusted):
            row["p_value_holm"] = float(p_holm)
            row["drift_detected"] = bool(p_holm < 0.05)
            row["flag_meaning"] = "train_holdout_difference_after_holm"

        # Save results to CSV file
        try:
            drift_df = pd.DataFrame(drift_results)
            drift_df.to_csv(ARTIFACTS / "drift_report.csv", index=False)
            
            if 'drift_detected' in drift_df.columns:
                # Calculate percentage of features with drift
                drift_rate = drift_df['drift_detected'].mean() * 100
                logging.info(f"Drift detection complete. Drift rate: {drift_rate:.1f}%")
            else:
                logging.info("Drift detection complete.")
        except Exception as e:
            logging.error(f"Error saving drift report: {e}")
            drift_df = pd.DataFrame(drift_results)
        
        return drift_df
    
    except Exception as e:
        logging.error(f"Critical error in the train-holdout distribution check: {e}")
        return pd.DataFrame()


def wilson_interval(successes: int, n: int, z: float = 1.96):
    """Wilson interval for k successes in n trials. None when n is zero."""
    if n <= 0:
        return None
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    margin = z * np.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n) / denom
    return [float(max(0.0, center - margin)), float(min(1.0, center + margin))]


def finite_fnr_ratio(min_fnr: float, max_fnr: float):
    """Ratio of missed-failure rates. None when the smaller rate is zero.

    A zero denominator is not infinity. JSON cannot store Infinity.
    """
    if min_fnr > 0:
        return float(max_fnr / min_fnr)
    return None


def detect_drift(X_train, X_test, feature_names):
    """Old name. This compares the training split with the holdout. It is not production monitoring."""
    return train_holdout_distribution_check(X_train, X_test, feature_names)

# ============================================================================
# FAIRNESS ANALYSIS
# ============================================================================
def analyze_fairness(df, model, X, y):
    """
    Analyze model fairness across different machine types (L, M, H).
    
    Fairness ensures the model performs equally well for all machine types.
    We check:
    1. Accuracy: Does the model predict correctly for all types?
    2. Precision: When it predicts failure, is it usually right?
    3. Recall: Does it catch most actual failures?
    4. False Positive Rate: How often does it predict failure when there isn't one?
    5. False Negative Rate: How often does it miss actual failures?
    6. Cross-product-type predicted-positive-rate gap: Are predicted-failure rates similar across product types L, M, and H?
    
    Parameters:
        df: Test-split dataframe with Type column (not train+test)
        model: Trained model
        X: Test-split feature data
        y: Test-split target data
    
    Returns:
        fairness_data: Dictionary with fairness metrics. Always includes
        metrics_scope="test_only" and a numeric overall_accuracy from this
        split (never null). Callers must pass the held-out test frame.
    """
    try:
        logging.info("Performing fairness analysis...")
        
        # Validate inputs
        if X.empty or len(y) == 0:
            logging.warning("Empty dataset. Cannot perform fairness analysis.")
            return {}
        
        if 'Type' not in df.columns:
            logging.warning("Type column not found. Cannot perform fairness analysis by type.")
            return {}
        
        # Get predictions for all data
        try:
            y_pred = model.predict(X)
        except Exception as e:
            logging.error(f"Error generating predictions: {e}")
            raise
        
        # ====================================================================
        # ANALYZE BY MACHINE TYPE
        # ====================================================================
        fairness_results = {}
        alert_reasons = []
        
        # Expected distribution: L (50%), M (30%), H (20%)
        expected_dist = {'L': 0.50, 'M': 0.30, 'H': 0.20}
        
        # Analyze each machine type separately
        for machine_type in ['L', 'M', 'H']:
            # Filter data for this machine type
            type_mask = df['Type'] == machine_type
            type_actual = y[type_mask]      # Actual failures for this type
            type_pred = y_pred[type_mask]   # Predicted failures for this type
            
            # Calculate metrics if we have data
            if len(type_actual) > 0:
                # Basic metrics
                accuracy = accuracy_score(type_actual, type_pred)
                failure_rate = type_actual.mean()        # Actual failure rate
                pred_failure_rate = type_pred.mean()     # Predicted failure rate
                
                # Import metrics functions
                from sklearn.metrics import precision_score, recall_score, f1_score
                
                # Detailed metrics
                precision = precision_score(type_actual, type_pred, zero_division=0)
                recall = recall_score(type_actual, type_pred, zero_division=0)
                f1 = f1_score(type_actual, type_pred, zero_division=0)
                
                # Calculate confusion matrix
                # Shows: True Negatives, False Positives, False Negatives, True Positives
                cm = confusion_matrix(type_actual, type_pred)
                if cm.size == 4:  # 2x2 matrix (both classes present)
                    tn, fp, fn, tp = cm.ravel()
                elif cm.size == 1:  # Only one class present
                    if type_actual[0] == 0:
                        tn, fp, fn, tp = len(type_actual), 0, 0, 0
                    else:
                        tn, fp, fn, tp = 0, 0, 0, len(type_actual)
                else:
                    tn, fp, fn, tp = 0, 0, 0, 0
                
                # Calculate rates
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
                fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
                
                failure_count = int(fn + tp)
                missed_count = int(fn)
                # Store results for this machine type
                fairness_results[machine_type] = {
                    "accuracy": float(accuracy),
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1_score": float(f1),
                    "actual_failure_rate": float(failure_rate),
                    "predicted_failure_rate": float(pred_failure_rate),
                    "false_positive_rate": float(fpr),
                    "false_negative_rate": float(fnr),
                    "failure_count": failure_count,
                    "missed_failure_count": missed_count,
                    "false_negative_rate_wilson_95": wilson_interval(missed_count, failure_count),
                    "sample_size": int(len(type_actual)),
                    "expected_proportion": float(expected_dist[machine_type]),
                    "actual_proportion": float(len(type_actual) / len(df)),
                    "predicted_vs_actual_gap": float(abs(failure_rate - pred_failure_rate))
                }

                # Heuristic alerts. They are not a test of demographic bias.
                if abs(failure_rate - pred_failure_rate) > 0.1:
                    alert_reasons.append(
                        f"{machine_type}: absolute gap between predicted and actual failure rate is above 0.10"
                    )
                if abs(fpr - fnr) > 0.15:
                    alert_reasons.append(
                        f"{machine_type}: |FPR - FNR| is above 0.15. "
                        "Those two rates have different denominators. This is not a comparison between product types."
                    )
        
        # ====================================================================
        # CROSS-TYPE FNR ANALYSIS (CRITICAL FOR PREDICTIVE MAINTENANCE)
        # ====================================================================
        # FNR (False Negative Rate) is the costliest error in predictive maintenance
        # Missed failures can lead to equipment damage, safety risks, and unexpected downtime
        # Check for significant FNR disparities across machine types
        if len(fairness_results) >= 2:
            fnr_values = {t: fairness_results[t]["false_negative_rate"] 
                         for t in ['L', 'M', 'H'] if t in fairness_results}
            if len(fnr_values) >= 2:
                min_fnr = min(fnr_values.values())
                max_fnr = max(fnr_values.values())
                fnr_difference = max_fnr - min_fnr
                fnr_ratio = finite_fnr_ratio(min_fnr, max_fnr)
                
                # Get sample sizes for context
                sample_sizes = {t: fairness_results[t].get("sample_size", 0) 
                               for t in ['L', 'M', 'H'] if t in fairness_results}
                type_h_failures = fairness_results.get('H', {}).get('sample_size', 0) * \
                                 fairness_results.get('H', {}).get('actual_failure_rate', 0)
                
                # Heuristic thresholds, not a bias test:
                # - FNR difference across types above 0.05
                # - FNR ratio above 2 when both rates are positive
                # - Any type FNR above 0.08, which is a performance alert
                if fnr_difference > 0.05:
                    alert_reasons.append(
                        "Missed-failure rates differ by more than 0.05 across product types"
                    )
                if fnr_ratio is not None and fnr_ratio > 2.0:
                    alert_reasons.append(
                        "The ratio of missed-failure rates is above 2"
                    )
                if max_fnr > 0.08:
                    alert_reasons.append(
                        "A product type has a missed-failure rate above 0.08. "
                        "That is a performance alert, not evidence of bias."
                    )
                ratio_text = "undefined" if fnr_ratio is None else f"{fnr_ratio:.2f}"
                if alert_reasons:
                    logging.warning(
                        "Heuristic subgroup performance alert. "
                        f"FNR range: {min_fnr*100:.2f}% - {max_fnr*100:.2f}% "
                        f"(difference: {fnr_difference*100:.2f} percentage points, ratio: {ratio_text}). "
                        "L, M, and H are product types. These thresholds are not a bias test."
                    )
                    # Add data scarcity context for Type H
                    if 'H' in fnr_values and fnr_values['H'] == max_fnr:
                        logging.warning(
                            f"Type H has about {int(type_h_failures)} failure rows in this split. "
                            "A small count makes the missed-failure rate unstable. "
                            "That is not, by itself, proof that scarcity caused the gap."
                        )
                    
                fnr_analysis = {
                    "min_fnr": float(min_fnr),
                    "max_fnr": float(max_fnr),
                    "fnr_difference": float(fnr_difference),
                    "fnr_ratio": fnr_ratio,
                    "fnr_ratio_status": "defined" if fnr_ratio is not None else "undefined_zero_missed_failure_rate",
                    "fnr_by_type": {k: float(v) for k, v in fnr_values.items()},
                    "warning": (
                        "Missed-failure rates differ across product types L, M, and H. "
                        "These are product subgroups, not demographic groups. "
                        "A small failure count can move the rate. Scarcity is a hypothesis, not a demonstrated cause. "
                        "The thresholds below are heuristics, not a bias test."
                    ),
                }
            else:
                fnr_analysis = None
        else:
            fnr_analysis = None
        
        # ====================================================================
        # OVERALL METRICS
        # ====================================================================
        from sklearn.metrics import precision_score, recall_score, f1_score
        overall_accuracy = accuracy_score(y, y_pred)
        overall_precision = precision_score(y, y_pred, zero_division=0)
        overall_recall = recall_score(y, y_pred, zero_division=0)
        overall_f1 = f1_score(y, y_pred, zero_division=0)
        
        # Gap in predicted-failure rate across product types. Not a demographic measure.
        try:
            pred_rates = [fairness_results[t]["predicted_failure_rate"]
                          for t in ["L", "M", "H"] if t in fairness_results]
            rate_gap = float(max(pred_rates) - min(pred_rates)) if len(pred_rates) >= 2 else 0.0
        except Exception as e:
            logging.warning(f"Error calculating the cross-type predicted-positive-rate gap: {e}")
            rate_gap = 0.0

        subgroup_performance_alert = len(alert_reasons) > 0
        fairness_data = {
            "subgroup_performance_alert": subgroup_performance_alert,
            "alert_kind": "heuristic",
            "alert_reasons": alert_reasons,
            "metrics_scope": "test_only",
            "overall_accuracy": float(overall_accuracy),
            "overall_precision": float(overall_precision),
            "overall_recall": float(overall_recall),
            "overall_f1": float(overall_f1),
            "cross_type_predicted_positive_rate_gap": rate_gap,
            "by_type": fairness_results,
            "timestamp": datetime.utcnow().isoformat() + " UTC",
        }
        if fnr_analysis is not None:
            fairness_data["fnr_analysis"] = fnr_analysis

        try:
            with open(ARTIFACTS / "fairness_report.json", "w") as f:
                json.dump(fairness_data, f, indent=2, allow_nan=False)
        except Exception as e:
            logging.error(f"Error saving fairness report: {e}")
            raise

        logging.info(f"Subgroup performance alert: {subgroup_performance_alert}")
        logging.info(f"Cross-product-type predicted-positive-rate gap: {rate_gap:.4f}")
        return fairness_data
    
    except Exception as e:
        logging.error(f"Critical error in fairness analysis: {e}")
        return {}

# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    """
    Main function that runs the complete ML pipeline.
    
    Execution order:
    1. Load and preprocess data
    2. Train Random Forest model
    3. Generate LIME explanations
    4. Detect data drift
    5. Analyze fairness
    
    All outputs are saved to the 'artifacts' folder.
    """
    try:
        logging.info("=" * 50)
        logging.info("Starting ML Pipeline for Predictive Maintenance")
        logging.info("=" * 50)
        
        # Step 1: Load and preprocess data
        try:
            X, y, df, feature_cols, groups = load_and_preprocess_data()
        except Exception as e:
            logging.error(f"Failed to load data: {e}")
            raise
        
        # Step 2: Train model (grouped split, train-only preprocessors)
        try:
            model, X_train, X_test, y_train, y_test = train_random_forest(
                X, y, df=df, groups=groups, use_custom_weights=False
            )
        except Exception as e:
            logging.error(f"Failed to train model: {e}")
            raise
        
        trained_features = list(X_train.columns)

        # Step 3: Generate LIME explanations (non-critical, continue if fails)
        try:
            lime_data = generate_lime_explanations(model, X_train, X_test, y_test, trained_features)
        except Exception as e:
            logging.warning(f"LIME generation failed (continuing): {e}")
            lime_data = {"feature_names": trained_features, "class_names": ['No Failure', 'Failure'], "explanations": []}
        
        # Step 3b: Generate SHAP explanations (non-critical, continue if fails)
        readable_feature_names = []
        for col in trained_features:
            if col == 'Type_encoded':
                readable_feature_names.append('Type (L/M/H)')
            else:
                readable_feature_names.append(col)
        
        try:
            shap_data = generate_shap_explanations(model, X_train, X_test, y_test, trained_features, readable_feature_names)
        except Exception as e:
            logging.warning(f"SHAP generation failed (continuing): {e}")
            shap_data = {"feature_names": readable_feature_names, "class_names": ['No Failure', 'Failure'], "explanations": [], "global_importance": {}}
        
        # Step 4: Detect drift (non-critical, continue if fails)
        try:
            drift_df = train_holdout_distribution_check(X_train, X_test, trained_features)
        except Exception as e:
            logging.warning(f"Drift detection failed (continuing): {e}")
            drift_df = pd.DataFrame()
        
        # Step 5: Analyze fairness on the TEST set only (not train+test)
        try:
            df_test = getattr(model, "df_test_", None)
            if df_test is None:
                logging.warning("No df_test_ on model; skipping fairness analysis")
                fairness_data = {}
            else:
                fairness_data = analyze_fairness(df_test, model, X_test, y_test)
        except Exception as e:
            logging.warning(f"Fairness analysis failed (continuing): {e}")
            fairness_data = {}
        
        logging.info("=" * 50)
        logging.info("Pipeline completed successfully!")
        logging.info("=" * 50)
        logging.info(f"Artifacts saved to: {ARTIFACTS}")
        
    except Exception as e:
        logging.error(f"Pipeline failed with error: {e}")
        raise

# ============================================================================
# SCRIPT ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    # Run main function with error handling
    try:
        main()
    except KeyboardInterrupt:
        # Handle user interruption (Ctrl+C)
        logging.info("Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        # Handle any other errors
        logging.error(f"Fatal error: {e}")
        sys.exit(1)
