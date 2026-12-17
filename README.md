# Predictive-Responsible-Maintenance

An evidence-driven project for industrial AI decisions.

From leakage-safe prediction to a decision about intervention.

An end-to-end machine learning project on how data leakage, class weights, probability miscalibration, and small failure counts can undermine an industrial decision.

Two complementary experiments sit side by side. They are not one leaderboard. The Random Forest uses this repository's grouped split, about 8,000 training runs and 2,000 test runs, with explainability, monitoring, and an evidence pack. The logistic regression is a separate study written for Stanford's course [Probability for AI](https://pai.stanford.edu/). Stanford showcase for this study: `[link pending]`. It uses a 6,000 / 2,000 / 2,000 split and asks when a failure probability should stop a line and when it should go to a person. Its counts stay in the PAI section below.

[![CI](https://github.com/tshapedconsultant/Predictive-Responsible-Maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/tshapedconsultant/Predictive-Responsible-Maintenance/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)

GitHub: [tshapedconsultant/Predictive-Responsible-Maintenance](https://github.com/tshapedconsultant/Predictive-Responsible-Maintenance)

## 📋 Table of Contents

- [Overview](#overview)
- [Probability for AI (PAI)](#probability-for-ai-pai)
- [Test metrics without running code](docs/TEST_METRICS.md#what-to-read-first)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Compliance Reporting](#compliance-reporting)
- [Output Artifacts](#output-artifacts)
- [Testing](#testing)
- [Evidence pack](#evidence-pack)
- [No-leakage protocol](#no-leakage-protocol)
- [EU AI Act alignment](#eu-ai-act-alignment-not-certification)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements an end-to-end machine learning pipeline for predicting machine failures in industrial equipment. The system includes:

- **ML Model Training**: Random Forest classifier with engineered features
- **Explainability**: LIME and SHAP explanations for model interpretability
- **Train versus holdout check**: Kolmogorov-Smirnov comparison of the two splits, with a Holm adjustment. Not live plant drift
- **Product-type performance**: L, M, and H are product subgroups, not demographic groups
- **Compliance Reporting**: Automated PDF generation for Responsible AI governance

The pipeline is designed with Responsible AI principles in mind: transparency, fairness, and **documented alignment** with regulatory themes — not a certification or conformity assessment. Training uses a **grouped split by machine UDI**, **train-only** encoder/imputer/scaler, and **no failure-mode or identity columns** as features. Headline ~99% accuracy on this dataset was a leakage artifact (see [No-leakage protocol](#no-leakage-protocol) and [EU AI Act alignment](#eu-ai-act-alignment-not-certification)). Accuracy is still a weak headline: on the current test split, 61 of 2,000 runs failed, so a model that never predicts failure is already 96.95% accurate. The numbers a reader can check without running code are in [docs/TEST_METRICS.md](docs/TEST_METRICS.md). They lead with false-negative rate by machine type. PR-AUC, Brier score, and calibration error are not in that pack.

## Probability for AI (PAI)

[Probability for AI](https://pai.stanford.edu/) (PAI) is Stanford University's course. This logistic study was written for that course.

Stanford showcase for this study: `[link pending]`.

The page is in [`pai/app/`](pai/app/). The scripts are in [`pai/scripts/`](pai/scripts/): `fit_model.py` fits and seals the split, `open_locked_test.py` opened the locked test once, `power_square_validation.py` scores validation only, and `test_seal.py` checks that a second open is refused. Do not run `fit_model.py` or `open_locked_test.py` again. The locked test is already sealed and scored, and those scripts refuse a second pass. `power_square_validation.py` does not read the locked test.

The question is when a failure probability should stop a line on its own, and when it should go to a person. Each run fails or survives. Two logistic models estimate the failure probability as a logistic function of a weighted sum. The inputs are three stress features, standardized in training standard-deviation units, plus machine type:

- Temperature gap [K]: process temperature minus air temperature.
- Mechanical power [W].
- Tool wear × torque [min·Nm].
- Machine type: Type L and Type M, each against Type H.

That is four inputs. This repository's forest uses nine, including the five raw sensor readings, and it stores type as an integer code. The logistic split is 6,000 training runs, 2,000 validation runs, and 2,000 locked-test runs. The forest split is the grouped 8,000 / 2,000 split in [docs/TEST_METRICS.md](docs/TEST_METRICS.md) and [docs/RF_CALIBRATION.md](docs/RF_CALIBRATION.md).

Model A maximizes ordinary log-likelihood. Every training run has weight 1. Model B gives weight 15.08 to each failure and weight 0.52 to each survival, so a failure weighs about 29 times a survival. Those weights are the logistic study's. They are not `class_weight='balanced'` on this forest. Both logistic models are scored with ordinary log10 likelihood, where closer to zero is better, and with the average gap between predicted risk and the observed failure rate. The forest's natural-log loss is in nats, so the two scores do not share a scale.

Runs inside one probability bin do not share a single failure chance, so the failure count in a bin is Poisson-binomial. A Wilson interval on that bin is a binomial approximation of the observed fraction.

The study uses the synthetic UCI AI4I 2020 Predictive Maintenance Dataset (CC BY 4.0). The figures describe calibration and the governance choice on that benchmark. They are not field-validated failure probabilities, and they are not a reason to stop live equipment.

### Decision, written before the locked test

Neither model justifies an automatic stop at 0.50.

On validation, 73 of 2,000 runs failed (3.65%). Model B's average gap is 0.3417 and its log10 likelihood is -452.97. Its mean predicted probability is 37.8%. At average stress it predicts 24.1% for Type H and 41.5% for Type L. Model A's average gap is 0.0078 and its log10 likelihood is -116.08. Its mean predicted probability is 3.3%. At average stress it predicts 1.0% for Type H and 1.8% for Type L. Only 4 validation runs reach 0.50. Model A is the score to put in front of a person. Model B is not a switch for the line.

Simulated stops at 0.50 on validation:

| Outcome | Model A | Model B |
| --- | ---: | ---: |
| Stops | 4 | 538 |
| Failures caught | 4 | 51 |
| Stops on a run that survived | 0 | 487 |
| Failures left below 0.50 | 69 | 22 |

### Locked test

The locked test was opened once. The parameters and the training standardization stayed fixed. 67 of 2,000 runs failed (3.4%).

| | Model A | Model B |
| --- | ---: | ---: |
| Mean predicted probability | 3.4% | 38.5% |
| log10 likelihood (closer to 0 is better) | -91.53 | -455.71 |
| Average calibration gap | 0.0109 | 0.3515 |

Simulated stops at 0.50 on the locked test:

| Outcome | Model A | Model B |
| --- | ---: | ---: |
| Stops | 3 | 559 |
| Failures caught | 3 | 55 |
| Stops on a run that survived | 0 | 504 |
| Failures left below 0.50 | 64 | 12 |

Model A caught the 3 runs it flagged and left 64 failures below the cutoff. Model B stopped 504 runs that survived. A Model B score of 0.50 is not a 50% chance of failure.

### The cutoff is a cost

If an unnecessary stop costs `C_stop` and a missed failure costs `C_miss`, the break-even threshold is:

```
t* = C_stop / (C_stop + C_miss)
```

A threshold of 0.10 says a missed failure costs 9 times an unnecessary stop. A threshold of 0.15 says it costs about 5.7 times as much. Those cutoffs are policy choices. On the locked test, Model A at 0.10 catches 40 of 67 failures and stops 119 runs that survived. At 0.15 it catches 29 of 67 and stops 61 runs that survived. Model B at 0.50 catches 55 of 67 and stops 504 runs that survived.

Counted on validation, separately: Model A catches 33 of 73 failures at 0.10, with 123 stops on runs that survived, and 27 of 73 at 0.15, with 58 such stops. Model B at 0.50 catches 51 of 73, with 487 such stops.

### What the fit does not support

The weight ratio moves more than the intercept. `ln(15.08 / 0.52) = 3.37`. Model B's intercept sits 3.49 log-odds above Model A's, and the mechanical-power coefficient falls from 0.7142 to 0.2035. Model B is not Model A shifted upward.

Model A exceeds 0.50 on 4 validation runs and 3 locked-test runs. That tail is too small to justify an unsupervised shutdown.

On the locked test, two mid-range bins of Model A sit below the observed rate: 0.3 to 0.4 (15 runs, mean prediction 0.34, 9 failures) and 0.4 to 0.5 (4 runs, mean prediction 0.46, 4 failures).

Random failures (RNF) are not visible in the three stress sensors. The locked test includes 3 runs flagged RNF, and 1 of those failed. The flag stays out of the inputs. Using it would leak the label.

Model A's power slope is a single positive number, 0.7142, so predicted risk rises with power and the low-power side stays quiet. On the locked test, 18 failures were above 9,000 W (mean Model A probability 0.24) and 2 were below 3,500 W (mean probability 0.0007). A squared power term, fit on the validation rows only, has quadratic coefficient 0.7793 and a linear coefficient of 0.0942. Validation log10 likelihood moves from -116.08 to -98.74, and the average gap is 0.0095. Across the 7 validation failures below 3,500 W the mean prediction moves from 0.0012 to 0.72. Across the 8 validation failures above 9,000 W it moves from 0.18 to 0.62. That check never used the locked test, and it does not replace Model A.

Parameters are log-odds. Stress coefficients are per training standard deviation. Type H is the baseline. A negative temperature-gap slope means risk rises as the gap gets smaller. At training-average stress, Model A is 1.0% for Type H, 1.2% for Type M, and 1.8% for Type L. Model B is 24.1%, 32.0%, and 41.5%.

| Parameter | Model A | Model B |
| --- | ---: | ---: |
| Intercept, Type H at average stress | -4.6365 | -1.1463 |
| Temperature gap | -0.6163 | -0.5585 |
| Mechanical power | 0.7142 | 0.2035 |
| Wear × torque | 0.6931 | 0.5631 |
| Type L versus Type H | 0.6138 | 0.8037 |
| Type M versus Type H | 0.2167 | 0.3947 |

Source: UCI AI4I 2020 Predictive Maintenance Dataset, CC BY 4.0, UCI Machine Learning Repository. Course: [Probability for AI](https://pai.stanford.edu/), Stanford University. Stanford showcase for this study: `[link pending]`. The page also has the slider and the hypothetical run. Those controls use the frozen parameters above. They do not refit the models, and they do not operate equipment.

## ✨ Features

### Core ML Pipeline
- **Random Forest Model**: Predicts machine failures using 9 sensor-derived features (Type + 5 sensors + 3 engineered)
- **Feature Engineering**: Domain-specific features from sensors (not from failure-mode labels)
  - Temperature difference (Heat Dissipation Failure physics)
  - Power calculation (Power Failure physics)
  - Tool wear × Torque (Overstrain Failure physics)
- **No-leakage split**: GroupShuffleSplit by `UDI`; encoder / imputer / `StandardScaler` fit on train only
- **Type codes**: `LabelEncoder` on the training rows orders H, L, M as 0, 1, 2. A tree can split those integers as if the types were ordered. One-hot codes would treat them as names. An unseen type is not mapped to the first class: `transform` raises `ValueError`. Changing the encoding is a later experiment, because it needs a new fit and new metrics
- **Metrics**: Always read the current test-set numbers from `artifacts/model_metrics.json` — do not reuse historical ~99% figures

### Explainability
- **LIME (Local Interpretable Model-agnostic Explanations)**: Local explanations for individual predictions
- **SHAP (SHapley Additive exPlanations)**: Global and local feature importance
  - Summary plots showing feature contributions
  - Feature importance visualizations
  - Individual sample explanations

### Monitoring & Analysis
- **Train versus holdout check**: Kolmogorov-Smirnov tests between the training split and the holdout, with a Holm adjustment. This is not live plant drift.
- **Performance by product type**: L, M, and H are product subgroups, not demographic groups
  - Accuracy, precision, recall, and F1 by type
  - False positive rate and false negative rate by type
  - The gap in predicted-failure rate across types is a subgroup comparison, not a demographic-parity finding
  - Type M in the stored test snapshot has only eight failures, so its missed-failure rate needs an uncertainty interval ([docs/TEST_METRICS.md](docs/TEST_METRICS.md))

### Compliance & Governance
- **Automated Compliance Reports**: Professional PDF reports for stakeholders and auditors
- **Human oversight log**: An example CSV, when present. An empty file means nothing was recorded. It is not proof that no intervention happened, and it is not an approval gate
- **Model Documentation**: Model documentation with feature importance
- **Saved artifacts**: Local files from a run. Saving them is not a regulatory retention control

### Monitoring Dashboard
- **Artifact dashboard**: A Streamlit page that reads static files in `artifacts/`. It is not a live connection to plant telemetry
- **Performance Metrics**: Visual display of accuracy, precision, recall, F1 score
- **Train/holdout comparison visualization**: Interactive charts of the Holm-adjusted comparison between the training split and the holdout
- **Product-type page**: Visual comparison of performance across machine types L, M, and H
- **Feature Importance**: Interactive charts for model and SHAP feature importance
- **File status**: Whether the artifact files are present on disk

## 🚀 Installation

### Prerequisites
- Python 3.11 or higher (CI runs 3.11 and 3.12). NumPy 2.5, SciPy 1.18, and SHAP 0.52 need Python 3.12, so the 3.11 job installs NumPy 2.4.6, SciPy 1.17.1, and SHAP 0.51.0. The calibration file was produced on Python 3.12.
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/tshapedconsultant/Predictive-Responsible-Maintenance.git
cd Predictive-Responsible-Maintenance
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Verify Dataset
Ensure the dataset file is located at:
```
dataset/ai4i2020.csv
```

The dataset should contain the following required columns:
- `Type` (L/M/H)
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`
- `Machine failure`
- `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (failure mode indicators)

## 🏃 Quick Start

### Run Complete Pipeline
Execute the full pipeline (training + compliance report):
```bash
python run_pipeline.py
```

This will:
1. Load and preprocess the dataset
2. Train the Random Forest model
3. Generate LIME and SHAP explanations when those libraries are installed, for sample rows
4. Compare training and holdout distributions
5. Analyze fairness across machine types
6. Generate compliance report PDF

### Run Individual Components

**Train Model Only:**
```bash
python ml_pipeline.py
```

**Generate Compliance Report Only:**
```bash
python make_compliance_report.py
```

**Launch Monitoring Dashboard:**
```bash
# Option 1: Default port (8501)
streamlit run dashboard.py

# Option 2: Alternative port (if 8501 is busy)
streamlit run dashboard.py --server.port 8502

# Option 3: Use the batch file (Windows)
scripts\start_dashboard.bat
```

The dashboard reads static files in `artifacts/`. It does not monitor a live plant. It shows:
- Model performance metrics
- The train-versus-holdout comparison
- Performance by product type
- Feature importance visualizations
- System health status
- Graphviz decision tree visualization

**Access the dashboard at:** `http://localhost:8501` (or the port you specified)

**Troubleshooting:** If the dashboard won't start, see `QUICK_START_DASHBOARD.md` for solutions.

## 📁 Project Structure

Tracked files. A local run writes models, metrics, plots, and `evidence-pack.json` under `artifacts/`. Those generated files are gitignored, as are `logs/*.csv` and `coverage.json`. The PDF from `make_compliance_report.py` is `compliance_report.pdf` in the repository root, and that file is gitignored too.

```
Predictive-Responsible-Maintenance/
│
├── ml_pipeline.py              # Random Forest training and evaluation
├── make_compliance_report.py   # Local PDF from artifacts
├── run_pipeline.py             # Train, then write the PDF
├── dashboard.py                # Local Streamlit page over artifacts/
├── requirements.txt
├── pytest.ini
├── README.md
├── AGENTS.md                   # Limits for agents working in this repo
├── CONTRIBUTING.md
├── SECURITY.md
├── COMPLIANCE_REPORTING.md
├── DASHBOARD_GUIDE.md
├── DASHBOARD_TROUBLESHOOTING.md
├── QUICK_START_DASHBOARD.md
├── LICENSE
├── .env.example                # No secrets. CI does not read it
├── .gitignore
│
├── .cursor/rules/
│   └── 00-project-guardrails.mdc  # Points agents at AGENTS.md
├── .github/workflows/
│   └── ci.yml                  # pytest on 3.11 and 3.12, then the evidence pack
│
├── scripts/
│   ├── export_evidence_pack.py # evidence-pack.json and SHA-256 sidecar
│   ├── rf_calibration_check.py # This forest only, 8,000/2,000 split
│   ├── start_dashboard.bat     # Windows launcher, port 8502
│   ├── run_dashboard.bat       # Windows launcher, Streamlit default port 8501
│   └── __init__.py
│
├── pai/                        # Logistic study. Not this forest's leaderboard
│   ├── app/                    # Page. Its counts stay in the PAI section
│   ├── scripts/
│   │   ├── fit_model.py        # Fit and seal. Do not run again
│   │   ├── open_locked_test.py # Opened the locked test once. Do not run again
│   │   ├── power_square_validation.py # Train fit, validation score only
│   │   └── test_seal.py        # Refusal check on a temporary seal
│   ├── data/                   # Sealed split and the saved scores
│   ├── raw_data/ai4i2020.csv
│   └── README.md
│
├── dataset/
│   └── ai4i2020.csv
│
├── tests/
│   ├── test_ml_pipeline.py
│   ├── test_no_leakage.py      # Grouped split, train-only fit, forbidden features
│   ├── test_export_evidence_pack.py
│   ├── test_compliance_report.py
│   ├── test_rf_calibration.py
│   └── __init__.py
│
├── docs/
│   ├── TEST_METRICS.md         # Stored test snapshot. CI does not regenerate it
│   ├── RF_CALIBRATION.md       # This forest only, 8,000/2,000 split
│   ├── rf_calibration.json
│   ├── Predictive_Maintenance_System_Guide.docx          # Historical guide
│   └── Responsible AI for Predictive Maintenance_ A Compl... .pdf  # Historical. Moved in 571b0a3
│
├── artifacts/.gitkeep          # Keeps the directory. Generated files stay gitignored
└── logs/.gitkeep               # Keeps the directory. CSV and log files stay gitignored
```

## 📖 Usage

### Basic Usage

**1. Run the complete pipeline:**
```bash
python run_pipeline.py
```

**2. Check outputs:**
- Model artifacts: `artifacts/`
- Compliance report: `compliance_report.pdf`

### Advanced Usage

#### Custom Model Training
Modify `ml_pipeline.py` to adjust:
- Model hyperparameters (n_estimators, max_depth)
- Feature engineering
- Sample weights
- Train/test split ratio

#### Custom Compliance Report
Modify `make_compliance_report.py` to:
- Add custom sections
- Change report styling
- Include additional metrics

## 📊 Dataset

### AI4I 2020 Predictive Maintenance Dataset

**Source**: [Kaggle - AI4I 2020 Predictive Maintenance Dataset](https://www.kaggle.com/datasets/inIT-OWL/predictive-maintenance-dataset-ai4i-2020)

**Characteristics:**
- **Size**: 10,000 samples
- **Columns**: 14 original columns in the UCI file. The model uses 9 inputs: Type, 5 sensor readings, and 3 engineered features (`Temp_diff`, `Power [W]`, `Tool_wear_Torque`). `OSF_risk` was removed because it leaked the OSF label. `OSF_threshold` is on the same forbidden list.
- **Target**: Binary classification (Machine failure: 0/1)
- **Machine Types**: L (Low quality), M (Medium), H (High quality)
- **Failure Modes**: TWF, HDF, PWF, OSF, RNF

**Expected Distribution:**
- Type L: ~50% of samples
- Type M: ~30% of samples
- Type H: ~20% of samples

**Failure Rate**: ~3.4% overall (imbalanced classification problem)

## 🏗️ Model Architecture

### Algorithm
- **Type**: Random Forest Classifier
- **Trees**: 100 estimators
- **Max Depth**: 10 (prevents overfitting)
- **Class Weight**: Balanced (handles class imbalance)

**Calibration note.** Reading a weighted score as a probability is a methodological risk. This forest's check of `class_weight='balanced'` against an unweighted forest, on this repository's split only, is [docs/RF_CALIBRATION.md](docs/RF_CALIBRATION.md). The PAI logistic study uses other weights, 15.08 on each failure and 0.52 on each survival, and it reports log10 likelihood. That decision is in [Probability for AI (PAI)](#probability-for-ai-pai).

- **Random State**: 42 (reproducibility)

### Features (9 total)
1. `Type` — machine quality type (encoded to `Type_encoded` **after** the grouped split, encoder fit on train only)
2. `Air temperature [K]` - Ambient temperature
3. `Process temperature [K]` - Operating temperature
4. `Temp_diff` - Temperature difference (engineered from sensors)
5. `Rotational speed [rpm]` - Machine rotation speed
6. `Torque [Nm]` - Rotational force
7. `Tool wear [min]` - Cumulative tool usage time
8. `Power [W]` - Calculated power (engineered from sensors)
9. `Tool_wear_Torque` - Combined stress metric (engineered from sensors)

**Never used as features:** `UDI`, `Product ID`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `OSF_risk`, and `OSF_threshold`. `OSF_risk` reconstructed the synthetic OSF labeling thresholds. `tests/test_no_leakage.py` rejects both `OSF_risk` and `OSF_threshold`.

### Feature Engineering Details

**Temperature Difference:**
```
Temp_diff = Process_temp - Air_temp
```
- Critical for detecting Heat Dissipation Failure (HDF)
- HDF occurs when Temp_diff < 8.6K AND Rotational_speed < 1380 rpm

**Power Calculation:**
```
Power [W] = Torque [Nm] × Rotational_speed [rpm] × (2π / 60)
```
- Critical for detecting Power Failure (PWF)
- PWF occurs when Power < 3500W OR Power > 9000W

**Tool Wear × Torque:**
```
Tool_wear_Torque = Tool_wear [min] × Torque [Nm]
```
- Critical for detecting Overstrain Failure (OSF)
- OSF thresholds: L=11,000, M=12,000, H=13,000 min·Nm

**OSF labeling rule (dataset generation — not a model feature):**
AI4I marks overstrain failure when `Tool_wear_Torque` exceeds type-specific thresholds (L=11,000, M=12,000, H=13,000 min·Nm). That ratio used to be stored as `OSF_risk` and fed to the model; it is **excluded** because it copies the label generator.

### Physics-Based Feature Explanations

The engineered features in this model are grounded in fundamental mechanical and thermal physics principles that govern industrial machinery behavior:

**Temperature Difference (Heat Transfer Physics):**
The temperature difference (`Temp_diff = Process_temp - Air_temp`) represents the thermal gradient driving heat dissipation from the machine to its environment. According to Newton's law of cooling, the rate of heat transfer is proportional to this temperature difference. When `Temp_diff < 8.6K` combined with low rotational speed, the machine cannot effectively dissipate heat through forced convection (airflow), leading to Heat Dissipation Failure (HDF). This follows the heat transfer equation: `Q = h·A·ΔT`, where heat flux (Q) depends on the temperature difference (ΔT), surface area (A), and heat transfer coefficient (h), which is reduced at low rotational speeds.

**Power Calculation (Rotational Dynamics):**
The power feature (`Power = Torque × Rotational_speed × 2π/60`) derives from fundamental rotational mechanics. Power in rotating systems is the product of torque (τ) and angular velocity (ω): `P = τ·ω`. The conversion factor `2π/60` transforms rpm to rad/s. Power failures occur when the system operates outside the safe operating window (3500W < P < 9000W), indicating either insufficient power delivery (underpowered operation) or excessive power demand (overload conditions), both of which violate the machine's design specifications and lead to Power Failure (PWF).

**Tool Wear × Torque (a proxy for wear under load):**
`Tool_wear_Torque` is tool wear in minutes times torque. It is a proxy for wear while the tool is loaded. It is not a measured fatigue integral, and it is not a demonstration of Miner's rule. The AI4I generator labels overstrain when this product crosses a type threshold (L=11,000, M=12,000, H=13,000 min·Nm). The model sees the product. It does not see that threshold.

**OSF Risk Score (normalized stress analysis — not used as a feature):**
The synthetic dataset applies `σ_applied / σ_endurance` thresholds to label OSF. We keep `Tool_wear_Torque` as a sensor-derived input and **do not** pass the threshold ratio into the model.

### Performance Metrics
Metrics are computed on the **held-out test set** after a grouped UDI split. They are written to `artifacts/model_metrics.json` (and into the evidence pack when that file exists). Do not cite a fixed accuracy here — the old ~99.10% figure mixed leakage (`OSF_risk`), full-data preprocessing, and train+test fairness. The headline for a rare failure is the false-negative rate by type (L/M/H), then precision and recall. Accuracy is recorded and is not the headline. The current committed snapshot is [docs/TEST_METRICS.md](docs/TEST_METRICS.md).

## 📄 Compliance Reporting

### Overview

The compliance reporting system generates comprehensive PDF reports for Responsible AI governance. These reports are designed for:
- **Stakeholders**: Business leaders and decision-makers
- **Auditors**: Regulatory compliance reviewers
- **Technical Teams**: ML engineers and data scientists

### Report Sections

The generated `compliance_report.pdf` includes:

1. **Executive Summary**
   - Model performance metrics
   - Train-versus-holdout status
   - Product-type performance
   - Explainability availability

2. **Model Performance**
   - False-negative rate by machine type, then precision and recall
   - Test set accuracy, recorded and not the headline
   - Training/test sample sizes
   - Feature importance rankings
   - Performance notes

3. **Governance Overview**
   - MLOps lifecycle compliance
   - Model type and features
   - Domain knowledge integration
   - Failure mode statistics

4. **Train versus holdout distributions**
   - Kolmogorov-Smirnov comparison of the training split with the holdout
   - Holm-adjusted p-values
   - Not live plant telemetry, and not a retrain trigger

5. **Cross-Type Performance Equity Assessment**
   - Performance metrics by machine type (L/M/H)
   - `subgroup_performance_alert`: a heuristic on product types L, M, and H, not a bias test
   - Cross-product-type predicted-positive-rate gap (L, M, and H are product types)
   - False Negative Rate (FNR) analysis
   - Root cause analysis for disparities

6. **Explainability (LIME)**
   - Feature-level explanations
   - Sample predictions with reasoning
   - Top contributing features

7. **Explainability (SHAP)**
   - Global feature importance
   - Summary plots (visualizations)
   - Individual sample explanations
   - Feature contribution analysis

8. **Human Oversight Logs**
   - Example rows, when a CSV is present
   - An empty file means no decision was recorded there

9. **Compliance Notes**
   - Implemented controls, listed separately from controls that are not in this code
   - Optional LIME and SHAP
   - No 15-year retention mechanism and no quarterly retraining scheduler

### Generating Reports

**Automatic (with pipeline):**
```bash
python run_pipeline.py
```

**Manual:**
```bash
python make_compliance_report.py
```

**Requirements:**
- Artifacts must exist in `artifacts/` directory
- At minimum: `model_metrics.json` and `fairness_report.json`

### Report Customization

To customize reports, edit `make_compliance_report.py`:

**Add Custom Sections:**
```python
story.append(Paragraph("<b>Custom Section</b>", styles["Heading3"]))
story.append(Paragraph("Your content here", styles["BodyText"]))
```

**Modify Styling:**
```python
# Change colors, fonts, etc. in TableStyle definitions
```

**Include Additional Metrics:**
```python
# Load custom JSON/CSV files
custom_data = safe_load_json(ARTIFACTS / "custom_metrics.json")
```

### Compliance Standards

The reports document **alignment themes**, not legal compliance or certification:
- **EU AI Act** — leakage controls as evidence for Art. 10 / 13 / 15 (see [EU AI Act alignment](#eu-ai-act-alignment-not-certification)); industrial PM is treated as high-risk-adjacent, not as a completed Annex III determination
- **GDPR** — documentation themes (minimization, purpose limitation); not a legal determination
- **ISO/IEC 23053** — documentation structure for AI systems
- **IEEE 7000** — ethical-design documentation themes

### Key Compliance Features

- **Transparency**: Model documentation. LIME and SHAP run only if installed, and only for sample rows
- **Product-type performance**: L, M, and H are product types. The JSON field is `cross_type_predicted_positive_rate_gap`. `subgroup_performance_alert` is a heuristic, not a bias test
- **Accountability**: There is no human-approval gate. `logs/alert_logs.csv` is an example file, not an audit trail of decisions
- **Train versus holdout**: Kolmogorov-Smirnov with a Holm adjustment. This is not production drift monitoring
- **Privacy**: No retention mechanism is implemented. A 15-year policy is not in this code
- **Saved files**: A run writes local artifacts. That is not a regulatory archive

## 📦 Output Artifacts

### Model Files
- **`rf_model.pkl`**: Trained Random Forest model (pickle format)
- **`rf_model_backup_*.pkl`**: Timestamped backups of previous models

### Metrics & Reports
- **`model_metrics.json`**: Model performance metrics (test set). Example **schema** (not a claimed score — copy numbers from the file after a leakage-safe run):
  ```json
  {
    "accuracy": "<computed on test split>",
    "train_size": "<int>",
    "test_size": "<int>",
    "evaluation_set": "test_only",
    "split_protocol": {
      "method": "GroupShuffleSplit",
      "group_column": "UDI",
      "preprocessors_fit": "train_only"
    },
    "feature_importance": {}
  }
  ```
  Do not paste a historical ~99% value; that figure was leakage.

- **`fairness_report.json`**: Fairness analysis by machine type. Example **schema** (matches the producer; not a claimed score):
  ```json
  {
    "subgroup_performance_alert": "<boolean, heuristic>",
    "alert_kind": "heuristic",
    "metrics_scope": "test_only",
    "overall_accuracy": "<computed on test split>",
    "overall_precision": "<computed on test split>",
    "overall_recall": "<computed on test split>",
    "overall_f1": "<computed on test split>",
    "cross_type_predicted_positive_rate_gap": "<max predicted-failure rate minus min, across L, M, H>",
    "by_type": {
      "L": {},
      "M": {},
      "H": {}
    }
  }
  ```
  `overall_*` is a real numeric score from the **held-out test split** (the pipeline does not emit `null`). `metrics_scope` makes that explicit.

- **`drift_report.csv`**: Kolmogorov-Smirnov comparison of the training split and the holdout, with a Holm adjustment. The filename is historical. The file is not live plant drift.
- **`lime_meta.json`**: LIME explanations for sample predictions
- **`shap_meta.json`**: SHAP global importance and sample explanations

### Visualizations
- **`shap_summary_plot.png`**: SHAP summary plot (all features)
- **`shap_summary_plot_custom.png`**: Custom SHAP plot (guaranteed all features)
- **`shap_feature_importance.png`**: Feature importance bar chart

### Human Oversight Logs
- **`logs/alert_logs.csv`**: Example rows. An empty file means nothing was recorded. It is not an approval gate and it is not a retention archive.

**Mock Log Example:**
```csv
timestamp,action,reason,model_prediction,human_decision
2024-01-15 10:30:00,OVERRIDE,High confidence false positive detected,FAILURE,NO_FAILURE
2024-01-15 11:15:23,APPROVED,Model prediction confirmed by maintenance team,FAILURE,FAILURE
2024-01-15 14:42:10,OVERRIDE,Contextual information: recent maintenance performed,FAILURE,NO_FAILURE
2024-01-16 09:20:45,APPROVED,SHAP explanation shows high Tool_wear_Torque risk,NO_FAILURE,FAILURE
2024-01-16 15:33:12,APPROVED,Standard prediction within acceptable confidence range,NO_FAILURE,NO_FAILURE
```

The rows above are an example. They are not a record of real decisions. An empty file shows that nothing was written there. It does not show that no intervention happened, and this repository does not block a prediction until a person approves it.

### Model Visualization (Graphviz)
- **`model_decision_tree.dot`**: Graphviz DOT format file for visualizing Random Forest decision trees
- **`model_decision_tree.png`**: Rendered decision tree visualization (if Graphviz is installed)

**Graphviz Integration:**
The pipeline can generate Graphviz DOT format files to visualize individual decision trees from the Random Forest ensemble. Graphviz uses the DOT language to create graph visualizations, allowing inspection of the decision paths and feature splits that the model uses for predictions. To generate visualizations:

1. **Install Graphviz**: 
   ```bash
   # Windows (using Chocolatey)
   choco install graphviz
   
   # macOS (using Homebrew)
   brew install graphviz
   
   # Linux (Ubuntu/Debian)
   sudo apt-get install graphviz
   ```

2. **Python Package**:
   ```bash
   pip install graphviz
   ```

3. **Generate Visualization**:
   The pipeline can export individual trees in DOT format, which can be rendered using:
   ```bash
   dot -Tpng model_decision_tree.dot -o model_decision_tree.png
   ```

Graphviz visualizations help explain model decisions by showing the exact feature thresholds and decision paths that lead to failure predictions, enhancing model interpretability and compliance with explainability requirements.

### Compliance Report
- **`compliance_report.pdf`**: Complete Responsible AI compliance report

## 🧪 Testing

### Running Tests

**Run all tests (same command CI uses):**
```bash
python -m pytest tests/ -q --tb=short
```

**Run leakage guards only:**
```bash
python -m pytest tests/test_no_leakage.py -v
```

**Run evidence-pack test:**
```bash
python -m pytest tests/test_export_evidence_pack.py -v
```

**Run specific test file:**
```bash
pytest tests/test_ml_pipeline.py
pytest tests/test_compliance_report.py
```

**Run with coverage:**
```bash
pytest tests/ --cov=ml_pipeline --cov=make_compliance_report --cov-report=html
```

GitHub Actions runs the same pytest suite on **Python 3.11 and 3.12** for every push and pull request to `main`. After tests pass, the `evidence-pack` job writes `artifacts/evidence-pack.json` + `evidence-pack.sha256` and uploads them as a workflow artifact (Actions → run → Artifacts). No API keys or `.env` secrets are required in CI.

### Test Structure

Tests are organized by module:
- **`test_ml_pipeline.py`**: Tests for ML pipeline functions
  - Data loading and preprocessing
  - Model training
  - Explainability generation
  - Train-versus-holdout check
  - Product-type performance on the test set
- **`test_no_leakage.py`**: Fails if leakage returns
  - Forbidden columns (UDI, Product ID, TWF/HDF/PWF/OSF/RNF, OSF_risk, OSF_threshold) stay out of X
  - Grouped split: no UDI in both train and test
  - Scaler / imputer / encoder means and classes come from train only
- **`test_export_evidence_pack.py`**: Pack writes JSON + sha256 and the digest matches the file bytes
- **`test_compliance_report.py`**: Tests for report generation
- **`test_rf_calibration.py`**: Locks the calibration-check helpers for this forest. It does not score the PAI logistic study

### Writing New Tests

Example test structure:
```python
import pytest
from ml_pipeline import load_and_preprocess_data

def test_load_data():
    X, y, df, feature_cols, groups = load_and_preprocess_data()
    assert not X.empty
    assert len(y) > 0
    assert len(feature_cols) == 9
    assert "OSF_risk" not in feature_cols
```

## Evidence pack

Local export (no network, no LLM):

```bash
python scripts/export_evidence_pack.py --out-dir artifacts
```

GitHub Actions runs the tests and then this export. It does not run `run_pipeline.py` or `ml_pipeline.py`. The pack records the repository controls, the split protocol, and the git SHA of that workflow run. It does not certify that those controls are sufficient or that a system meets a regulation. It embeds `model_metrics.json` only when that file is already on the machine. `artifacts/` is gitignored, so the pack uploaded from Actions usually has no test scores. A local pack can embed scores from a training run you already finished. Those are different claims.

This writes:
- `artifacts/evidence-pack.json` — canonical JSON (sorted keys) with model card, split protocol, leakage controls, `ai_act_alignment` (Art. 10/13/15 mapping, alignment-only), git SHA, UTC timestamp, a `run_scope` block, and `model_metrics.json` when that file is present
- `artifacts/evidence-pack.sha256` — `<digest>  evidence-pack.json` for `sha256sum -c`

Verify locally (Git Bash / Linux / macOS / CI):

```bash
cd artifacts && sha256sum -c evidence-pack.sha256
```

On Windows PowerShell you can still generate the pack; integrity is checked in GitHub Actions with `sha256sum -c`. Optional flags: `--git-sha`, `--generated-at` (ISO-8601 UTC) for a fixed timestamp.

A matching SHA-256 shows that the file bytes match the digest. It does not show who generated the file, and it does not stop someone from replacing the pack and the digest together.

## No-leakage protocol

| Control | What we do |
| -------- | ----------- |
| Grouped split | `GroupShuffleSplit` by machine `UDI` so the same unit is never in train and test. In AI4I each UDI appears once, so this split does not separate repeated rows of the same asset. It is the preventive control for a dataset that does have repeats. A temporal split of real asset histories would be the next check. |
| Train-only fit | `LabelEncoder`, median `SimpleImputer`, and `StandardScaler` are fit on **train** and applied to test |
| No future / label features | Failure-mode flags `TWF/HDF/PWF/OSF/RNF` are outcomes, not inputs |
| No identity features | `UDI` and `Product ID` are excluded |
| No OSF_risk or OSF_threshold | `OSF_risk` copied the synthetic OSF labeling thresholds (11000/12000/13000). `OSF_threshold` is forbidden with it |
| Test-only evaluation | Accuracy and fairness reports use the held-out test frame only |

`tests/test_no_leakage.py` is the regression net: if those controls are reverted, CI should fail.

## EU AI Act alignment (not certification)

This is **not legal advice**. The repo does **not** claim EU AI Act compliance, certification, or a completed conformity assessment. Industrial predictive maintenance is treated here as **high-risk-adjacent** (Annex III-style) because missed failures can affect safety and operations; whether the Act applies is an operator determination.

Leakage is the concrete failure mode these articles care about: a test set that is not independent of the label or the training distribution produces **non-representative** accuracy, which then misleads users and hides residual risk.

| Leakage failure | AI Act article | Control in this repo |
| --- | --- | --- |
| `OSF_risk` / failure-mode flags reconstruct the label; scaler fit on full data; random split by row; metrics on train+test | **Art. 10** Data and data governance | `GroupShuffleSplit` by `UDI`; train-only encoder / imputer / scaler; drop identity and failure-mode columns |
| Reporting ~99% accuracy that is a leakage artifact | **Art. 13** Transparency / instructions for use | `evaluation_set` / `metrics_scope` = `test_only`; hashed evidence pack; docs show schema, not a headline score |
| Inflated accuracy hides residual risk of missed failures | **Art. 9** Risk management | Honest test-set metrics; false-negative rate by product type; train-versus-holdout check |
| No replayable record of split, forbidden features, or git SHA | **Art. 11** + **Annex IV** technical documentation | `evidence-pack.json` + SHA-256 — a lightweight Annex IV-style artifact, **not** a full technical file |
| Leakage-inflated accuracy cited as model quality | **Art. 15** Accuracy, robustness, cybersecurity | Accuracy measured on the held-out grouped test split only |

The evidence pack's `ai_act_alignment` block lists the same article IDs and controls with `role: alignment_only` and `not_a_conformity_assessment: true`.

## 📋 Requirements

### Python Packages

Versions are pinned in `requirements.txt`. On Python 3.12 the numerical pins are NumPy 2.5.2, SciPy 1.18.1, and SHAP 0.52.0. On Python 3.11 those three are NumPy 2.4.6, SciPy 1.17.1, and SHAP 0.51.0, because the newer releases do not install there. `lime`, `graphviz`, and `pytest-cov` stay optional lower bounds.

### System Requirements
- **Python**: 3.11 or higher (GitHub Actions: 3.11 and 3.12)
- **RAM**: 4GB minimum (8GB recommended)
- **Disk Space**: 500MB for dataset and artifacts
- **OS**: Windows, Linux, or macOS

## 🔧 Troubleshooting

### Common Issues

**1. Dataset Not Found**
```
FileNotFoundError: Dataset not found at dataset/ai4i2020.csv
```
**Solution**: Ensure the dataset file exists in the `dataset/` directory.

**2. Missing Dependencies**
```
ImportError: No module named 'lime'
```
**Solution**: Install missing packages:
```bash
pip install -r requirements.txt
```

**3. LIME/SHAP Not Available**
The pipeline will continue without LIME/SHAP if not installed. To enable:
```bash
pip install lime shap
```

**4. Memory Issues**
If you encounter memory errors with large datasets:
- Reduce dataset size for testing
- Use smaller sample sizes in SHAP calculations
- Process data in batches

**5. PDF Generation Fails**
If report generation fails:
- Check that artifacts exist in `artifacts/` directory
- Verify `reportlab` is installed: `pip install reportlab`
- Check file permissions for writing PDF

**6. Model Training Fails**
If training fails:
- Verify dataset has all required columns
- Check for missing values in critical features
- Ensure minimum dataset size (20 samples)

### Getting Help

1. Check the error message and logs
2. Verify all dependencies are installed
3. Ensure dataset is in correct format
4. Review the troubleshooting section above
5. Check GitHub issues (if applicable)

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes**
4. **Add tests** for new functionality (`tests/test_no_leakage.py` if you touch the split or features)
5. **Update documentation** as needed
6. **Commit changes** with a message that explains *why*
7. **Push to branch**: `git push origin feature/amazing-feature`
8. **Open a Pull Request** — CI must pass (pytest 3.11/3.12 + evidence pack)

### Code Style
- Follow PEP 8 Python style guide
- Use meaningful variable names
- Add docstrings to functions
- Include type hints where appropriate

### Testing
- Add unit tests for new functions
- Ensure all tests pass: `pytest tests/`
- Maintain or improve test coverage

## 📚 Documentation

### Available Documentation

This project includes comprehensive documentation for Responsible AI practices in predictive maintenance:

1. **README.md** (This file)
   - Complete project overview and usage guide
   - Installation, tests, evidence pack, and no-leakage protocol
   - Model architecture and feature engineering details

2. **CONTRIBUTING.md** — PR workflow, leakage rules, CI

3. **SECURITY.md** — secrets policy and ML leakage as an integrity issue

4. **COMPLIANCE_REPORTING.md**
   - Detailed guide to compliance reporting system
   - Evidence pack export
   - Compliance standards (EU AI Act alignment for Art. 10/13/15 — not certification)

5. **DASHBOARD_GUIDE.md** / **QUICK_START_DASHBOARD.md** / **DASHBOARD_TROUBLESHOOTING.md**
   - Monitoring dashboard usage and local Streamlit ports

6. **[docs/TEST_METRICS.md](docs/TEST_METRICS.md)**
   - Test-set false-negative rates a reader can see without running code

7. **[docs/RF_CALIBRATION.md](docs/RF_CALIBRATION.md)**
   - Calibration of this forest on the 8,000 / 2,000 split. Separate from the PAI logistic study

8. **[Probability for AI (PAI)](#probability-for-ai-pai)**
   - The logistic decision, its counts, and its log-odds parameters. Those figures stay in that section

9. **Generated compliance report**
   - `compliance_report.pdf` is written after the pipeline. It is gitignored

The tracked layout is [Project Structure](#project-structure). `DASHBOARD_TROUBLESHOOTING.md` sits next to the other dashboard guides. `AGENTS.md` is the limit file for agents.

### Quick Links

- **Getting Started**: See [Installation](#-installation) and [Quick Start](#-quick-start)
- **Compliance**: See [Compliance Reporting](#-compliance-reporting) section
- **Monitoring**: See [Monitoring Dashboard](#monitoring-dashboard) section
- **Testing**: See [Testing](#-testing), [Evidence pack](#evidence-pack), [No-leakage protocol](#no-leakage-protocol)
- **Security**: See [SECURITY.md](SECURITY.md)

## AI-assisted development

`AGENTS.md` and `.cursor/rules/00-project-guardrails.mdc` tell an agent what not to change: the two experiments stay separate, leakage tests stay, and historical metrics are not recomputed for presentation.

What an evaluator can check:

- `.github/workflows/ci.yml` runs `pytest` on Python 3.11 and 3.12, then writes an evidence pack and checks its SHA-256. The workflow does not train the forest and does not use API keys.
- `tests/test_no_leakage.py` and `tests/test_export_evidence_pack.py` are the locks for split membership and the pack.
- Review of a change is the GitHub pull request. This repository does not record a percentage of AI-authored lines.

## 📝 License

Copyright © 2024–2026 **Andrés Lage** ([tshapedconsultant](https://github.com/tshapedconsultant)). Licensed under the **GNU General Public License v3.0 (GPL-3.0)** - see the [LICENSE](LICENSE) file for details. Unlike MIT, GPL-3.0 requires derivative works to be distributed under the same license with source available.

## 🙏 Acknowledgments

- **Dataset**: AI4I 2020 Predictive Maintenance Dataset (Kaggle)
- **Libraries**: scikit-learn, LIME, SHAP, ReportLab
- **Probability for AI (PAI)**: Stanford University course, [pai.stanford.edu](https://pai.stanford.edu/). Showcase page for this study: `[link pending]`. The logistic decision is summarized above. Its counts are separate from this forest
- **Inspiration**: Responsible AI practices and the questions that course asks about a probability

## 📞 Contact & Support

For questions, issues, or contributions:
- **GitHub Issues**: Open an issue on the repository
- **Email**: andreslage@tshapedconsultant.com

---

**Built with ❤️ for Responsible AI**

*Last updated: 2026*
